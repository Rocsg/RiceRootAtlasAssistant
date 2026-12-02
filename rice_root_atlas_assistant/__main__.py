import napari

from .workspace import Workspace
from . import diagnostics
from .window_layout import DockResizeTracker


def main():
    diagnostics.install()
    viewer = napari.Viewer(title="RiceRootAtlasAssistant")
    dock = viewer.window.add_dock_widget(Workspace(viewer), name="Assistant talles et racines")
    DockResizeTracker(viewer.window._qt_window, dock)
    napari.run()


if __name__ == "__main__":
    main()
