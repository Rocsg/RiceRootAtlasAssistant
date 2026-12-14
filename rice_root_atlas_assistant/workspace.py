"""Navigation between home, the project catalogue, populations and plant editors."""
from pathlib import Path

import napari
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QDialog, QFileDialog, QInputDialog, QLabel, QMessageBox, QPushButton,
                            QScrollArea, QStackedWidget, QVBoxLayout, QWidget)

from .population import POPULATION, create_population, read_population, relocate_tiff, source_allowed
from .population_panel import PopulationPanel, _Descriptors, cache_thumbnail
from .population_scan import plan_experiment, scan_selected, acquisition_groups, create_linked_atlas
from .import_review import ImportReview
from .project import MANIFEST, read_project
from .protocols import CATALOG
from .widget import Assistant, DEBUG_PROJECT
from . import shared_model
from .shared_panel import SharedPanel
from .disk_panel import DiskPanel
from . import admin


class Workspace(QWidget):
    def __init__(self, napari_viewer: napari.Viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.editor = self.dashboard = self.population = None
        self.driving_license = None
        layout = QVBoxLayout(self)
        self.context = QLabel()
        self.context.setTextFormat(Qt.PlainText)
        layout.addWidget(self.context)
        self.context.hide()
        self.back = QPushButton()
        self.back.clicked.connect(lambda: self.run(self.go_back))
        layout.addWidget(self.back)
        self.back.hide()
        self.home_button = QPushButton("Close plant and return to data")
        self.home_button.clicked.connect(lambda: self.run(self.leave_population))
        layout.addWidget(self.home_button)
        self.home_button.hide()
        self.calibration = QPushButton("Reference anatomy threshold…")
        self.calibration.clicked.connect(lambda: self.run(self.edit_reference))
        layout.addWidget(self.calibration)
        self.calibration.hide()
        self.shared = QPushButton("Contribute to shared model…")
        self.shared.clicked.connect(lambda: self.run(self.manage_shared))
        layout.addWidget(self.shared)
        self.shared.hide()
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        self.home = QWidget()
        home = QVBoxLayout(self.home)
        home.addWidget(QLabel("Root atlas · plant or population"))
        if admin.is_admin():
            manage = QPushButton("Administrator actions…")
            manage.clicked.connect(lambda: self.run(self.administrator_actions))
            home.addWidget(manage)
        for label, fn in [
                ("Browse shared data…", self.show_project_catalogue),
                ("3D driving license", self.open_driving_license),
                ("Shared model…", self.manage_shared),
                ("Create a plant from a TIFF…", lambda: self.start_editor(lambda e: e.open_image())),
                ("Create a population…", self.new_population),
                ("Create a population from a folder…", self.population_from_folder),
                ("Create a multi-acquisition atlas (Archi + HR)…", self.new_linked_atlas),
                ("Test project", lambda: self.open_plant(DEBUG_PROJECT))]:
            button = QPushButton(label)
            button.clicked.connect(lambda _, action=fn: self.run(action))
            home.addWidget(button)
        home.addStretch()
        self.pages.addWidget(self.home)
        self.standalone_return = self.home

        self.project_catalogue = QWidget()
        catalogue = QVBoxLayout(self.project_catalogue)
        self.disk_panel = DiskPanel(self.project_catalogue, open_project=self.open_disk_plant,
                                    open_population=self.show_population)
        catalogue.addWidget(self.disk_panel, 5)
        catalogue.addWidget(QLabel("Populations registered for shared training"))
        self.registered_populations = QScrollArea()
        self.registered_populations.setWidgetResizable(True)
        catalogue.addWidget(self.registered_populations, 1)
        browse = QPushButton("Open another project…")
        browse.clicked.connect(lambda: self.run(self.open_dialog))
        catalogue.addWidget(browse)
        self.pages.addWidget(self.project_catalogue)

    def open_driving_license(self):
        from .training import DrivingLicense
        if self.driving_license is None:
            self.driving_license = DrivingLicense(self)
            self.driving_license.finished.connect(self.clear_driving_license)
        self.driving_license.show()
        self.driving_license.raise_()
        self.driving_license.activateWindow()

    def clear_driving_license(self):
        self.driving_license = None

    def run(self, action):
        try:
            action()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Project", str(exc))

    def open_dialog(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open a plant or population", "",
                                                   f"Atlas projects ({MANIFEST} {POPULATION})")
        if filename:
            self.open_manifest(Path(filename))

    def show_project_catalogue(self, *, returning=False):
        if not returning:
            self.disk_panel.refresh()
        records = shared_model.catalogue(shared_model.library_folder())
        listing = QWidget()
        rows = QVBoxLayout(listing)
        for record in sorted(records.values(), key=lambda r: (r["name"].casefold(), r["folder"])):
            path = Path(record["folder"])
            available = (path / POPULATION).is_file()
            label = f"{record['name']} — {path}"
            button = QPushButton(label if available else f"{label} · unavailable")
            button.setEnabled(available)
            button.setToolTip(str(path))
            button.clicked.connect(lambda _, folder=path: self.run(lambda: self.show_population(folder)))
            rows.addWidget(button)
        if not records:
            rows.addWidget(QLabel("No registered populations. You can still open another project."))
        rows.addStretch()
        self.registered_populations.setWidget(listing)
        self.pages.setCurrentWidget(self.project_catalogue)
        self.back.setText("Back to home")
        self.back.show()
        self.context.hide()
        self.calibration.hide()
        self.shared.hide()
        self.home_button.hide()

    def open_manifest(self, path):
        if path.name == MANIFEST:
            self.open_plant(path.parent)
        elif path.name == POPULATION:
            self.show_population(path.parent)
        else:
            raise ValueError("This file is not a plant or population project.")

    def new_population(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose or create a population folder")
        if folder:
            create_population(Path(folder))
            self.show_population(Path(folder))

    def show_population(self, folder):
        shared_model.register(folder, shared_model.library_folder(), known_only=True)
        panel = PopulationPanel(folder, self.open_plant, self)
        self.dashboard = panel
        self.population = folder
        self.pages.addWidget(panel)
        self.pages.setCurrentWidget(panel)
        self.back.setText("Back to data")
        self.context.setText(f"Population: {folder.name}")
        self.context.show()
        self.back.show()
        self.calibration.show()
        self.shared.show()

    def manage_shared(self):
        SharedPanel(self, current=self.population).exec_()

    def administrator_actions(self):
        admin.require_admin()
        from .vocabulary_editor import VocabularyEditor
        dialog = QDialog(self)
        dialog.setWindowTitle("Administrator actions")
        layout = QVBoxLayout(dialog)
        train = QPushButton("Train shared models…")
        train.clicked.connect(lambda: self.run(self.manage_shared))
        layout.addWidget(train)
        def edit():
            window = QDialog(dialog)
            window.setWindowTitle("Edit vocabulary")
            QVBoxLayout(window).addWidget(VocabularyEditor())
            window.resize(900, 500)
            window.exec_()
        vocabulary = QPushButton("Edit vocabulary…")
        vocabulary.clicked.connect(lambda: self.run(edit))
        layout.addWidget(vocabulary)
        dialog.exec_()

    def review_import(self, folder):
        plan = plan_experiment(folder)
        excluded = []
        if plan.needs_review:
            dialog = ImportReview(plan, self)
            if dialog.exec_() != QDialog.Accepted:
                return None
            excluded = dialog.excluded()
            if "." in excluded:
                return None
        entries, issues = scan_selected(plan, excluded)
        return entries, issues, excluded

    def new_linked_atlas(self):
        name = QFileDialog.getExistingDirectory(self, "Images folder containing the plants")
        if not name:
            return
        images = Path(name).resolve()
        reviewed = self.review_import(images)
        if reviewed is None:
            return
        entries, issues, excluded = reviewed
        if issues:
            raise ValueError("Review acquisitions before importing:\n" + "\n".join(issues))
        groups = acquisition_groups(images, entries)
        if not groups:
            raise ValueError("No acquisitions found.")
        dest = self.choose_atlas_destination(images)
        if dest is None:
            return
        protocol = self.choose_folder_protocol()
        if protocol is None:
            return
        plan = "\n".join(f"{plant}  ·  {role} : {entry.source.relative_to(images)}"
                         for plant, roles in groups.items() for role, entry in roles.items())
        msg = QMessageBox(self)
        msg.setWindowTitle("Confirm atlas structure")
        msg.setTextFormat(Qt.PlainText)
        msg.setText(f"{len(groups)} plant(s), {len(entries)} acquisition(s).\n"
                    f"Read-only sources: {images}\nDestination: {dest}\n\n{plan}")
        msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        msg.setDefaultButton(QMessageBox.Cancel)
        if msg.exec_() == QMessageBox.Ok:
            create_linked_atlas(images, dest, groups, protocol=protocol, excluded_folders=excluded)
            self.show_population(dest)

    def choose_folder_protocol(self):
        later = "Not specified (set later)"
        value, ok = QInputDialog.getItem(self, "Folder protocol",
            "Protocol for all imported plants (editable later in Descriptors…):",
            [later, *CATALOG], 0, False)
        if not ok:
            return None
        return "" if value == later else value

    def choose_atlas_destination(self, images):
        name, ok = QInputDialog.getText(self, "Atlas destination",
            f"Name of the new folder to create in {images.parent}:", text="Atlas")
        if not ok:
            return None
        if not name.strip() or Path(name).name != name or name in (".", "..") or "\\" in name:
            raise ValueError("Choose a simple folder name.")
        return images.parent / name

    def population_from_folder(self):
        name = QFileDialog.getExistingDirectory(self, "Experiment folder to scan (including subfolders)")
        if not name:
            return
        folder = Path(name).resolve()
        reviewed = self.review_import(folder)
        if reviewed is None:
            return
        entries, issues, excluded = reviewed
        if issues or not entries:
            msg = QMessageBox(self)
            msg.setWindowTitle("Population scan")
            msg.setText(f"{len(entries)} proposed plant(s); {len(issues)} unreadable or incompatible item(s).")
            if issues:
                msg.setDetailedText("\n".join(issues))
            msg.exec_()
        if entries:
            dest = self.choose_atlas_destination(folder)
            if dest is None:
                return
            protocol = self.choose_folder_protocol()
            if protocol is None:
                return
            dialog = _Descriptors(self, scan=entries, folder=folder, destination=dest, protocol=protocol)
            if dialog.exec_() == dialog.Accepted:
                create_population(dest, images=folder, excluded_folders=excluded)
                self.show_population(dest)
                self.dashboard.import_records(dialog.records())

    def edit_reference(self):
        from .population import set_reference_threshold
        reference = read_population(self.population).get("reference_threshold")
        text, ok = QInputDialog.getText(self, "Population calibration",
            "Dark threshold proposed for uncalibrated plants (blank: no reference).\n"
            "No measurements or locked thresholds will be changed.", text="" if reference is None else str(reference))
        if ok:
            try:
                value = float(text.strip().replace(",", ".")) if text.strip() else None
            except ValueError as exc:
                raise ValueError("Enter a finite number or leave the reference blank.") from exc
            set_reference_threshold(self.population, value)

    def open_disk_plant(self, folder):
        self.open_plant(folder)
        if self.editor is not None and self.editor.project == folder:
            return self.editor

    def open_plant(self, folder):
        if self.editor is not None and Path(folder).resolve() == self.editor.project.resolve():
            self.show_editor()
            return
        if self.population is not None:
            state = read_project(folder)
            source = folder / state["source"]
            if not source.is_file() or not source_allowed(self.population.resolve(), read_population(self.population), source):
                name, _ = QFileDialog.getOpenFileName(
                    self, "Locate the TIFF (an external source will be copied)", str(self.population),
                    "Volume TIFF (*.tif *.tiff *.TIF *.TIFF)")
                if not name:
                    return
                relocate_tiff(self.population, folder, Path(name))
        self.start_editor(lambda editor: editor.resume(folder))

    def start_editor(self, load):
        previous = self.editor
        previous_page = self.pages.currentWidget()
        if previous is not None:
            if not previous.can_leave():
                return
            previous.save_navigation()
            self.cache_plant_thumbnail(previous)
            previous.viewer.dims.events.current_step.disconnect(previous.slice_focus)
            previous.viewer.dims.events.ndisplay.disconnect(previous.resize_validated_centers)
        editor = Assistant(self.viewer)
        editor.defer_companion = previous is not None
        self.pages.addWidget(editor)
        self.pages.setCurrentWidget(editor)
        try:
            editor.center_flow.use_library(shared_model.inference_path(shared_model.library_folder()))
            if self.population is not None:
                editor.shared_population = self.population
                threshold = read_population(self.population).get("reference_threshold")
                if threshold is not None:
                    editor.calibration_preview = threshold
            load(editor)
            if editor.project is not None:
                companion = None
                if previous is not None:
                    previous.viewer.dims.events.current_step.connect(previous.slice_focus)
                    previous.viewer.dims.events.ndisplay.connect(previous.resize_validated_centers)
                    companion = previous.companion
                    self.remove_editor(previous, keep_companion=companion is not None)
                    self.editor = None
                editor.defer_companion = False
                if companion is not None:
                    editor.companion = companion
                    masks = editor.stakes if editor.mask_enabled.isChecked() else ()
                    companion.background_noise = editor.background_noise
                    companion.set_plant(editor.volume, editor.image.contrast_limits, masks,
                                        project=editor.project, stamp=editor.volume_stamp)
                    editor.connect_companion()
                    editor.refresh_views()
                elif previous is not None:
                    editor.open_views()
                if previous is not None:
                    editor.track_window_layout(restore=True)
                if previous is not None and not editor.loaded_state.get("navigation"):
                    editor.set_focus([n // 2 for n in editor.volume.shape])
                    self.viewer.reset_view()
                try:
                    editor.restore_navigation(preserve_companion_visibility=companion is not None)
                except (KeyError, TypeError, ValueError, IndexError) as exc:
                    editor.message(f"Plant opened; saved view could not be restored: {exc}")
                label = editor.project.name
                if self.population is not None:
                    self.cache_plant_thumbnail(editor)
                    for entry in read_population(self.population)["plants"]:
                        if (self.population / entry["project"]).resolve() == editor.project.resolve():
                            label = entry["id"] + (" · Archi" if entry.get("associated") else "")
                            break
                        role = next((role for role, path in entry.get("associated", {}).items()
                                     if (self.population / path).resolve() == editor.project.resolve()), None)
                        if role:
                            label = f"{entry['id']} · {role}"
                            break
                for button in (editor.open_button, editor.debug_button, editor.resume_button):
                    button.hide()
                self.context.setText(f"{self.population.name} · {label}" if self.population else f"Plant: {label}")
                self.editor_context = self.context.text()
                self.context.show()
                if self.dashboard is None and previous is None:
                    self.standalone_return = previous_page
                self.back.setText(self.editor_back_label())
                self.back.show()
                self.calibration.hide()
                self.shared.hide()
                self.home_button.hide()
                self.editor = editor
        finally:
            if self.editor is not editor:
                self.remove_editor(editor)
                self.pages.setCurrentWidget(previous_page)
                if self.editor is previous and previous is not None:
                    previous.viewer.dims.events.current_step.connect(previous.slice_focus)
                    previous.viewer.dims.events.ndisplay.connect(previous.resize_validated_centers)

    def remove_editor(self, editor, *, keep_companion=False):
        editor.retire(keep_companion=keep_companion)
        self.pages.removeWidget(editor)
        editor.deleteLater()

    def cache_plant_thumbnail(self, editor):
        if self.population is not None and editor.project is not None:
            try:
                cache_thumbnail(editor.project, editor.volume, editor.loaded_state)
            except (ValueError, OSError) as exc:
                editor.message(f"Could not save population thumbnail: {exc}")

    def show_editor(self):
        self.pages.setCurrentWidget(self.editor)
        self.back.setText(self.editor_back_label())
        self.context.setText(self.editor_context)
        self.calibration.hide()
        self.shared.hide()
        self.home_button.hide()

    def editor_back_label(self):
        if self.dashboard is not None or self.standalone_return is self.project_catalogue:
            return "Back to data"
        return "Back to home"

    def leave_population(self):
        if self.editor is not None:
            if not self.editor.can_leave():
                return
            self.editor.save_navigation()
            self.remove_editor(self.editor)
            self.editor = None
        self.go_back()

    def go_back(self):
        if self.editor is not None and self.pages.currentWidget() is self.dashboard:
            self.show_editor()
            return
        if self.editor is not None and self.dashboard is not None:
            self.editor.save_navigation()
            self.cache_plant_thumbnail(self.editor)
            self.editor_context = self.context.text()
            self.pages.setCurrentWidget(self.dashboard)
            self.back.setText("Back to plant")
            self.context.setText(f"Population: {self.population.name}")
            self.calibration.show()
            self.shared.show()
            self.home_button.show()
            self.dashboard.refresh()
            return
        if self.editor is not None:
            editor = self.editor
            if not editor.can_leave():
                return
            editor.save_navigation()
            self.remove_editor(editor)
            self.editor = None
            if self.standalone_return is self.project_catalogue:
                self.show_project_catalogue(returning=True)
                return
        elif self.dashboard is not None:
            self.show_project_catalogue(returning=self.disk_panel.tree.topLevelItemCount() > 0)
            self.pages.removeWidget(self.dashboard)
            self.dashboard.deleteLater()
            self.dashboard = self.population = None
            return
        self.pages.setCurrentWidget(self.home)
        self.back.hide()
        self.context.hide()
        self.calibration.hide()
        self.shared.hide()
        self.home_button.hide()
