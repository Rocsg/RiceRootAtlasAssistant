import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QWheelEvent
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QPushButton

from rice_root_atlas_assistant.junction import JunctionHeatmap
from rice_root_atlas_assistant.junction_views import JunctionViews, heatmap_limits, heatmap_slice


class JunctionViewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_crosshair_remains_thick_and_contrasted_after_downscaling(self):
        volume = np.full((321,)*3, 255, np.uint8)
        view = JunctionViews(volume, (160,)*3, (0, 255), [], None)
        self.addCleanup(view.close)
        for plane in view.planes:
            image = plane.image.pixmap().toImage()
            x, y = image.width()//2, image.height()//2
            for thickness in (-1, 0, 1):
                self.assertEqual(image.pixelColor(x+10, y+thickness).getRgb()[:3], (0, 255, 0))
                self.assertEqual(image.pixelColor(x+thickness, y+10).getRgb()[:3], (0, 255, 0))
            self.assertEqual(image.pixelColor(x+10, y+2).getRgb()[:3], (0, 0, 0))

    def test_axes_crosshair_and_linked_navigation(self):
        volume = np.zeros((31, 31, 31), np.uint8)
        point = (7, 13, 17)
        view = JunctionViews(volume, point, (0, 255), [], None)
        self.addCleanup(view.close)
        self.assertEqual([p.slider.value() for p in view.planes], list(point))
        for plane, (row, col), label in zip(
                view.planes, [(13, 17), (7, 17), (7, 13)], ["XY · Z=7", "XZ · Y=13", "YZ · X=17"]):
            self.assertTrue(plane.label.text().startswith(label))
            image = plane.image.pixmap().toImage()
            y, x = [int((v+.5)*image.width()/31) for v in (row, col)]
            self.assertEqual(image.pixelColor(x, y).getRgb()[:3], (0, 255, 0))

        xy, xz, yz = view.planes
        xz.slider.setValue(19)
        image = xz.image.pixmap().toImage()
        y, x = [int((v+.5)*image.width()/31) for v in (7, 17)]
        self.assertEqual(image.pixelColor(x, y).getRgb()[:3], (93, 229, 255))
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.ControlModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(yz.image, event)
        self.assertEqual([p.slider.value() for p in (xy, xz, yz)], [7, 19, 18])
        self.assertTrue(all(p.cursor == (7, 19, 18) for p in view.planes))
        self.assertEqual(view.point, point)
        next(b for b in view.findChildren(QPushButton) if b.text() == "Reset slices to junction").click()
        self.assertEqual([p.slider.value() for p in view.planes], list(point))

    def test_click_updates_all_planes_and_only_edits_in_editable_mode(self):
        for editable in (True, False):
            with self.subTest(editable=editable):
                initial = (25, 30, 40)
                view = JunctionViews(np.zeros((400, 55, 81), np.uint8), initial,
                                     (0, 255), [], None, editable=editable)
                self.addCleanup(view.close)
                changed = []
                view.point_changed.connect(changed.append)
                xy, xz, yz = view.planes
                view.resize(850, 420)
                view.show()
                self.app.processEvents()
                before = xz.image.pixmap().height()
                view.resize(1150, 620)
                self.app.processEvents()
                self.assertGreater(xz.image.pixmap().height(), before)
                xz.slider.setValue(44)
                z, x = 170, 15
                rect = xz.image_rect
                click = QPoint(rect.x()+int((x+.5)*rect.width()/81),
                               rect.y()+int((z+.5)*rect.height()/321))
                QTest.mouseClick(xz.image, Qt.LeftButton, pos=click)
                self.assertEqual([p.slider.value() for p in (xy, xz, yz)], [z, 44, x])
                self.assertEqual(view.point, (z, 44, x) if editable else initial)
                self.assertEqual(changed, [(z, 44, x)] if editable else [])
                self.assertNotIn("Restore model proposal",
                                 [b.text() for b in view.findChildren(QPushButton)])

    def test_wheel_zooms_one_plane_and_preserves_native_picking(self):
        initial = (180, 51, 60)
        view = JunctionViews(np.zeros((400, 100, 120), np.uint8), initial,
                             (0, 255), [], None)
        self.addCleanup(view.close)
        changed = []
        view.point_changed.connect(changed.append)
        xy, xz, yz = view.planes

        def wheel(delta, modifier=Qt.NoModifier, pixels=0):
            event = QWheelEvent(QPointF(115, 115), QPointF(115, 115),
                                QPoint(0, pixels), QPoint(0, delta),
                                Qt.NoButton, modifier, Qt.NoScrollPhase, False)
            QApplication.sendEvent(xz.image, event)

        original_shape = xz.plane_shape
        wheel(120)
        self.assertEqual(xz.plane_shape, (227, 85))
        self.assertEqual(xy.plane_shape, (100, 120))
        self.assertEqual(yz.plane_shape, (321, 100))
        self.assertEqual([p.slider.value() for p in view.planes], list(initial))
        self.assertEqual(view.point, initial)
        self.assertEqual(changed, [])
        wheel(0, pixels=-40)
        self.assertEqual(xz.plane_shape, original_shape)

        wheel(360)
        self.assertEqual(xz.plane_shape, (113, 42))
        wheel(120, Qt.ControlModifier)
        self.assertEqual(view.cursor, (180, 52, 60))
        self.assertEqual(view.point, initial)
        self.assertEqual(xz.plane_shape, (113, 42))
        rect = xz.image_rect
        h, w = xz.plane_shape
        z, x = 170, 55
        click = QPoint(rect.x()+int((x-xz.start[2]+.5)*rect.width()/w),
                       rect.y()+int((z-xz.start[0]+.5)*rect.height()/h))
        QTest.mouseClick(xz.image, Qt.LeftButton, pos=click)
        self.assertEqual(changed, [(z, 52, x)])
        self.assertEqual([p.slider.value() for p in view.planes], [z, 52, x])
        self.assertEqual(xz.plane_shape, (113, 42))

    def test_heatmap_contrast_and_registration_on_every_axis(self):
        scores = np.full((5, 6, 8), .011, np.float32)
        scores[2, 1, 3] = .012
        # A low-range map with a physical offset and noninteger spacing.
        heat = JunctionHeatmap(scores, (10.25, 0., 0.), 4.5)
        lo, hi = heatmap_limits(scores)
        self.assertAlmostEqual(lo, .011)
        self.assertAlmostEqual(hi, .012)
        point = np.array([19, 4, 13])
        for axis in range(3):
            with self.subTest(axis=axis):
                start = np.zeros(3, int)
                size = np.array([28, 23, 31])
                start[axis], size[axis] = point[axis], 1
                rgb = heatmap_slice(heat, axis, start, size, (lo, hi))
                brightest = np.unravel_index(rgb[..., 0].argmax(), rgb.shape[:2])
                np.testing.assert_array_equal(brightest, np.delete(point, axis))
                self.assertGreater(rgb[brightest][0], 175)
                if axis:
                    self.assertFalse(rgb[0].any())  # Before the trusted Z interval.

    def test_heatmap_views_follow_scan_navigation_and_zoom_without_editing(self):
        z, y, x = np.indices((93, 93, 93))
        scores = np.exp(-((z-35)**2+(y-38)**2+(x-40)**2)/150).astype(np.float32)
        heat = JunctionHeatmap(scores, (12., 0., 0.), 4.)
        point = (152, 152, 160)
        view = JunctionViews(np.zeros((400, 400, 400), np.uint8), point, (0, 255), [], None,
                             heatmap=heat)
        self.addCleanup(view.close)
        view.show()
        self.app.processEvents()
        before = [plane.score_image.pixmap().cacheKey() for plane in view.planes]
        for plane in view.planes:
            self.assertGreater(plane.score_image.y(), plane.image.y())
            self.assertEqual(plane.score_image.pixmap().size(), plane.image.pixmap().size())
            self.assertEqual(plane.score_limits, view.planes[0].score_limits)
        xz = view.planes[1]
        xz.score_image.scrolled.emit(12)
        self.assertEqual(view.cursor, (152, 164, 160))
        self.assertEqual(view.point, point)
        self.assertTrue(all(plane.score_image.pixmap().cacheKey() != key
                            for plane, key in zip(view.planes, before)))
        xz.score_image.zoomed.emit(1)
        self.assertEqual(xz.plane_shape, (227, 227))
        QTest.mouseClick(xz.score_image, Qt.LeftButton, pos=QPoint(50, 50))
        self.assertEqual(view.point, point)
        view.pick((160, 164, 170))
        next(b for b in view.findChildren(QPushButton) if b.text() == "Restore model proposal").click()
        self.assertEqual(view.point, point)
