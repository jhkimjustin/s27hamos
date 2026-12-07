#!/usr/bin/env python3
"""
Sector 27 Perkin Elmer Detector - Chi / 2Theta Angle Mapper
Reads images from EPICS detector PV (27idPE1) or TIFF files and maps
pixel coordinates to Sector 27 Chi (x-axis) and 2Theta (y-axis) angles.
"""

import os
import sys
import numpy as np
from PIL import Image

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QLabel, QFileDialog, QGraphicsView, QGraphicsScene,
        QGroupBox, QLineEdit, QMessageBox, QSpinBox, QDoubleSpinBox,
        QCheckBox, QGraphicsLineItem
    )
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QPixmap, QImage, QPen, QColor
    QT_BACKEND = "PyQt5"
except ImportError:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QLabel, QFileDialog, QGraphicsView, QGraphicsScene,
        QGroupBox, QLineEdit, QMessageBox, QSpinBox, QDoubleSpinBox,
        QCheckBox, QGraphicsLineItem
    )
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QPixmap, QImage, QPen, QColor
    QT_BACKEND = "PySide6"

try:
    import epics
    EPICS_AVAILABLE = True
except ImportError:
    EPICS_AVAILABLE = False

DEFAULT_DETECTOR_PV = "27idPE1:image1:ArrayData"
TTH_MOUNT_OFFSET = 44.4  # deg lower than 2theta


class DiffractionImageView(QGraphicsView):
    """QGraphicsView with wheel zoom, pan (Middle/Right/Shift+Left), and left-click picking"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.setMouseTracking(True)
        self.pick_cal_mode = False
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        self.zoom_factor = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 20.0
        self._panning = False
        self._pan_start = None
        self.cal_markers = []

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        zoom = 1.15 if delta > 0 else (1 / 1.15)
        new_zoom = self.zoom_factor * zoom
        if self.min_zoom <= new_zoom <= self.max_zoom:
            self.zoom_factor = new_zoom
            self.scale(zoom, zoom)

    def reset_zoom(self):
        self.resetTransform()
        self.zoom_factor = 1.0
        if self.scene():
            self.fitInView(self.scene().sceneRect(), Qt.KeepAspectRatio)

    def draw_calibration_marker(self, x, y):
        """Draw a cyan crosshair at the calibration point"""
        self.clear_calibration_marker()
        if not self.scene():
            return
        pen = QPen(QColor(0, 220, 255), 2)
        size = 15
        h_line = QGraphicsLineItem(x - size, y, x + size, y)
        v_line = QGraphicsLineItem(x, y - size, x, y + size)
        h_line.setPen(pen)
        v_line.setPen(pen)
        self.scene().addItem(h_line)
        self.scene().addItem(v_line)
        self.cal_markers = [h_line, v_line]

    def clear_calibration_marker(self):
        for item in self.cal_markers:
            if self.scene() and item.scene() is not None:
                self.scene().removeItem(item)
        self.cal_markers.clear()

    def mousePressEvent(self, event):
        # Pan with Middle-click, Right-click, or Shift + Left-click (MacBook trackpad friendly)
        is_pan = (
            event.button() in (Qt.MiddleButton, Qt.RightButton)
            or (event.button() == Qt.LeftButton and (event.modifiers() & Qt.ShiftModifier))
        )
        if is_pan:
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.LeftButton and self.scene():
            pos = self.mapToScene(event.pos())
            rect = self.scene().sceneRect()
            if rect.contains(pos):
                x, y = int(pos.x()), int(pos.y())
                if self.pick_cal_mode:
                    self.parent_window.set_calibration_point(x, y)
                    self.pick_cal_mode = False
                    self.parent_window.pick_cal_button.setChecked(False)
                    self.parent_window.pick_cal_button.setText("Pick Calibration Point")
                    self.setCursor(Qt.ArrowCursor)
                    return
                else:
                    self.parent_window.update_coordinates(x, y)

        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._panning and event.button() in (Qt.MiddleButton, Qt.RightButton, Qt.LeftButton):
            self._panning = False
            self.setCursor(Qt.CrossCursor if self.pick_cal_mode else Qt.ArrowCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)


class Sector27AngleMapper(QMainWindow):
    """Main window for Sector 27 Chi / 2Theta angle mapping"""

    def __init__(self):
        super().__init__()
        self.image_array = None
        self._display_buffer = None
        self.pv = None
        self.image_width = None
        self.image_height = None

        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.read_pv_image)

        # Display thresholds
        self.lower_threshold = 0
        self.upper_threshold = 65535

        # Sector 27 geometry defaults
        self.cal_x = None
        self.cal_y = None
        self.tth_input = 70.0           # deg (cal point = tth_input - 44.4)
        self.detector_distance = 500.0  # mm
        self.pixel_size = 0.2           # mm

        # Last clicked pixel
        self.last_x = None
        self.last_y = None

        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("Sector 27 PE Detector - Chi / 2θ Mapper")
        self.setGeometry(100, 100, 1300, 800)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # ── Left Control Panel ──
        left_panel = QWidget()
        left_panel.setMaximumWidth(360)
        left_layout = QVBoxLayout(left_panel)

        # 1. Image Source
        source_group = QGroupBox("Image Source")
        source_layout = QVBoxLayout()

        self.file_label = QLabel("No image loaded")
        self.file_label.setWordWrap(True)
        source_layout.addWidget(self.file_label)

        open_btn = QPushButton("Open TIFF")
        open_btn.clicked.connect(self.open_image)
        source_layout.addWidget(open_btn)

        pv_row = QHBoxLayout()
        pv_row.addWidget(QLabel("Detector PV:"))
        self.pv_input = QLineEdit(DEFAULT_DETECTOR_PV)
        pv_row.addWidget(self.pv_input)
        source_layout.addLayout(pv_row)

        pv_btn_row = QHBoxLayout()
        self.read_pv_btn = QPushButton("Read from PV")
        self.read_pv_btn.clicked.connect(self.read_pv_image)
        self.read_pv_btn.setEnabled(EPICS_AVAILABLE)
        pv_btn_row.addWidget(self.read_pv_btn)

        self.auto_update_check = QCheckBox("Auto Update")
        self.auto_update_check.stateChanged.connect(self.toggle_auto_update)
        self.auto_update_check.setEnabled(EPICS_AVAILABLE)
        pv_btn_row.addWidget(self.auto_update_check)
        source_layout.addLayout(pv_btn_row)

        if not EPICS_AVAILABLE:
            warn = QLabel("⚠ PyEpics not installed")
            warn.setStyleSheet("color: #d9534f; font-weight: bold;")
            source_layout.addWidget(warn)

        source_group.setLayout(source_layout)
        left_layout.addWidget(source_group)

        # 2. Display Thresholds
        thresh_group = QGroupBox("Display Thresholds")
        thresh_layout = QVBoxLayout()

        low_row = QHBoxLayout()
        low_row.addWidget(QLabel("Lower:"))
        self.lower_spin = QSpinBox()
        self.lower_spin.setRange(0, 65535)
        self.lower_spin.setValue(0)
        self.lower_spin.valueChanged.connect(self.on_threshold_changed)
        low_row.addWidget(self.lower_spin)
        thresh_layout.addLayout(low_row)

        high_row = QHBoxLayout()
        high_row.addWidget(QLabel("Upper:"))
        self.upper_spin = QSpinBox()
        self.upper_spin.setRange(0, 65535)
        self.upper_spin.setValue(65535)
        self.upper_spin.valueChanged.connect(self.on_threshold_changed)
        high_row.addWidget(self.upper_spin)
        thresh_layout.addLayout(high_row)

        thresh_group.setLayout(thresh_layout)
        left_layout.addWidget(thresh_group)

        # 3. Calibration Point & Geometry
        cal_group = QGroupBox("Calibration Point & Geometry")
        cal_layout = QVBoxLayout()

        self.pick_cal_button = QPushButton("Pick Calibration Point")
        self.pick_cal_button.setCheckable(True)
        self.pick_cal_button.clicked.connect(self.toggle_pick_cal)
        cal_layout.addWidget(self.pick_cal_button)

        manual_row = QHBoxLayout()
        self.cal_x_input = QLineEdit()
        self.cal_x_input.setPlaceholderText("X (Chi=-90°)")
        self.cal_y_input = QLineEdit()
        self.cal_y_input.setPlaceholderText("Y (2θ-44.4°)")
        manual_row.addWidget(QLabel("Manual:"))
        manual_row.addWidget(self.cal_x_input)
        manual_row.addWidget(self.cal_y_input)
        cal_layout.addLayout(manual_row)

        set_cal_btn = QPushButton("Set Calibration Point")
        set_cal_btn.clicked.connect(self.set_calibration_manual)
        cal_layout.addWidget(set_cal_btn)

        self.cal_label = QLabel("Calibration Point: Not set")
        self.cal_label.setStyleSheet("font-weight: bold;")
        cal_layout.addWidget(self.cal_label)

        # 2theta input
        tth_row = QHBoxLayout()
        tth_row.addWidget(QLabel("2θ (°):"))
        self.tth_spin = QDoubleSpinBox()
        self.tth_spin.setRange(-180.0, 180.0)
        self.tth_spin.setValue(self.tth_input)
        self.tth_spin.setDecimals(3)
        self.tth_spin.setSingleStep(1.0)
        self.tth_spin.valueChanged.connect(self.update_geometry)
        tth_row.addWidget(self.tth_spin)
        cal_layout.addLayout(tth_row)

        self.cal_tth_info = QLabel(
            f"Cal point 2θ = {self.tth_input - TTH_MOUNT_OFFSET:.2f}° (2θ − {TTH_MOUNT_OFFSET}°)"
        )
        self.cal_tth_info.setStyleSheet("color: #555; font-size: 10pt;")
        cal_layout.addWidget(self.cal_tth_info)

        dist_row = QHBoxLayout()
        dist_row.addWidget(QLabel("Distance (mm):"))
        self.dist_spin = QDoubleSpinBox()
        self.dist_spin.setRange(1.0, 10000.0)
        self.dist_spin.setValue(500.0)
        self.dist_spin.setDecimals(2)
        self.dist_spin.valueChanged.connect(self.update_geometry)
        dist_row.addWidget(self.dist_spin)
        cal_layout.addLayout(dist_row)

        pix_row = QHBoxLayout()
        pix_row.addWidget(QLabel("Pixel Size (mm):"))
        self.pixel_spin = QDoubleSpinBox()
        self.pixel_spin.setRange(0.001, 1.0)
        self.pixel_spin.setValue(0.2)
        self.pixel_spin.setDecimals(4)
        self.pixel_spin.valueChanged.connect(self.update_geometry)
        pix_row.addWidget(self.pixel_spin)
        cal_layout.addLayout(pix_row)

        cal_group.setLayout(cal_layout)
        left_layout.addWidget(cal_group)

        # 4. Mapped Position Readout
        pos_group = QGroupBox("Angle Mapping (Click on Image)")
        pos_layout = QVBoxLayout()

        self.coord_label = QLabel("Click on image to read coordinates")
        self.coord_label.setWordWrap(True)
        pos_layout.addWidget(self.coord_label)

        angle_row = QHBoxLayout()
        angle_row.addWidget(QLabel("Chi (x):"))
        self.chi_display = QLabel("--")
        self.chi_display.setStyleSheet("font-weight: bold; font-size: 13pt; color: #0078d4;")
        angle_row.addWidget(self.chi_display)
        angle_row.addStretch()
        angle_row.addWidget(QLabel("2θ (y):"))
        self.tth_display = QLabel("--")
        self.tth_display.setStyleSheet("font-weight: bold; font-size: 13pt; color: #0078d4;")
        angle_row.addWidget(self.tth_display)
        pos_layout.addLayout(angle_row)

        pos_group.setLayout(pos_layout)
        left_layout.addWidget(pos_group)

        left_layout.addStretch()

        # ── Right Image Panel ──
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Zoom:"))
        for label, cb in [
            ("+", lambda: self.graphics_view.scale(1.2, 1.2)),
            ("-", lambda: self.graphics_view.scale(1 / 1.2, 1 / 1.2)),
            ("Fit", lambda: self.graphics_view.reset_zoom()),
            ("100%", self.reset_to_100),
        ]:
            btn = QPushButton(label)
            if label in ("+", "-"):
                btn.setMaximumWidth(40)
            btn.clicked.connect(cb)
            zoom_row.addWidget(btn)
        zoom_row.addStretch()
        right_layout.addLayout(zoom_row)

        self.graphics_view = DiffractionImageView(self)
        self.scene = QGraphicsScene()
        self.graphics_view.setScene(self.scene)
        right_layout.addWidget(self.graphics_view)

        self.image_info_label = QLabel("No image loaded")
        right_layout.addWidget(self.image_info_label)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, stretch=1)

    # ── Geometry & Calibration ──

    def reset_to_100(self):
        self.graphics_view.resetTransform()
        self.graphics_view.zoom_factor = 1.0

    def toggle_pick_cal(self):
        self.graphics_view.pick_cal_mode = self.pick_cal_button.isChecked()
        if self.graphics_view.pick_cal_mode:
            self.pick_cal_button.setText("Picking... (click on image)")
            self.graphics_view.setCursor(Qt.CrossCursor)
        else:
            self.pick_cal_button.setText("Pick Calibration Point")
            self.graphics_view.setCursor(Qt.ArrowCursor)

    def set_calibration_point(self, x, y):
        self.cal_x = x
        self.cal_y = y
        self.cal_x_input.setText(str(x))
        self.cal_y_input.setText(str(y))
        self.cal_label.setText(f"Calibration Point: ({x}, {y})")
        self.graphics_view.draw_calibration_marker(x, y)
        if self.last_x is not None and self.last_y is not None:
            self.update_coordinates(self.last_x, self.last_y)

    def set_calibration_manual(self):
        try:
            x = int(self.cal_x_input.text())
            y = int(self.cal_y_input.text())
            self.set_calibration_point(x, y)
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Enter valid integer X and Y coordinates.")

    def update_geometry(self):
        self.tth_input = self.tth_spin.value()
        self.detector_distance = self.dist_spin.value()
        self.pixel_size = self.pixel_spin.value()
        self.cal_tth_info.setText(
            f"Cal point 2θ = {self.tth_input - TTH_MOUNT_OFFSET:.2f}° (2θ − {TTH_MOUNT_OFFSET}°)"
        )
        if self.last_x is not None and self.last_y is not None:
            self.update_coordinates(self.last_x, self.last_y)

    # ── Sector 27 Angle Mapping ──

    def calc_chi_tth(self, x, y):
        """
        Sector 27 mapping:
          - y-axis -> 2theta: cal point is (2theta_input - 44.4 deg);
                              positive (y - y0) is positive 2theta
          - x-axis -> chi:    cal point is -90 deg;
                              positive (x - x0) is positive chi
        """
        if self.cal_x is None or self.cal_y is None:
            return None, None

        x_mm = (x - self.cal_x) * self.pixel_size
        y_mm = (y - self.cal_y) * self.pixel_size

        tth_cal = self.tth_input - TTH_MOUNT_OFFSET
        tth = tth_cal + float(np.degrees(np.arctan2(y_mm, self.detector_distance)))
        chi = -90.0 + float(np.degrees(np.arctan2(x_mm, self.detector_distance)))
        return chi, tth

    def update_coordinates(self, x, y):
        self.last_x = x
        self.last_y = y

        intensity_str = ""
        if (self.image_array is not None
                and 0 <= y < self.image_array.shape[0]
                and 0 <= x < self.image_array.shape[1]):
            intensity_str = f" | I={self.image_array[y, x]:.1f}"

        coord_str = f"Pixel: X={x}, Y={y}{intensity_str}"
        if self.cal_x is not None and self.cal_y is not None:
            coord_str += f" | ΔX={x - self.cal_x:+d}px, ΔY={y - self.cal_y:+d}px"
        self.coord_label.setText(coord_str)

        chi, tth = self.calc_chi_tth(x, y)
        if chi is not None and tth is not None:
            self.chi_display.setText(f"{chi:.2f}°")
            self.tth_display.setText(f"{tth:.2f}°")
        else:
            self.chi_display.setText("--")
            self.tth_display.setText("--")

    # ── Image Loading & Display ──

    def on_threshold_changed(self):
        self.lower_threshold = self.lower_spin.value()
        self.upper_threshold = self.upper_spin.value()
        if self.lower_threshold >= self.upper_threshold:
            self.upper_threshold = self.lower_threshold + 1
            self.upper_spin.blockSignals(True)
            self.upper_spin.setValue(self.upper_threshold)
            self.upper_spin.blockSignals(False)
        if self.image_array is not None:
            self.display_image()

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open TIFF Image", "", "TIFF Files (*.tif *.tiff);;All Files (*)"
        )
        if not file_name:
            return
        try:
            self.image_array = np.array(Image.open(file_name), dtype=np.float64)
            self.file_label.setText(f"File: {os.path.basename(file_name)}")

            img_min, img_max = int(self.image_array.min()), int(self.image_array.max())
            for spin, val in [(self.lower_spin, img_min), (self.upper_spin, img_max)]:
                spin.blockSignals(True)
                spin.setRange(0, max(65535, img_max))
                spin.setValue(val)
                spin.blockSignals(False)
            self.lower_threshold, self.upper_threshold = img_min, img_max

            self.display_image()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load image:\n{e}")

    def read_pv_image(self):
        if not EPICS_AVAILABLE:
            return
        pv_name = self.pv_input.text().strip()
        if not pv_name:
            return

        try:
            if self.pv is None or self.pv.pvname != pv_name:
                self.pv = epics.PV(pv_name)
                self.image_width = None
                self.image_height = None

            if self.image_width is None or self.image_height is None:
                w_pv = pv_name.replace("ArrayData", "ArraySize0_RBV")
                h_pv = pv_name.replace("ArrayData", "ArraySize1_RBV")
                self.image_width = epics.caget(w_pv, timeout=3.0)
                self.image_height = epics.caget(h_pv, timeout=3.0)
                if self.image_width is None or self.image_height is None:
                    QMessageBox.critical(
                        self, "PV Error",
                        f"Could not read dimensions from:\n{w_pv}\n{h_pv}"
                    )
                    return

            data = self.pv.get()
            if data is not None:
                self.image_array = np.array(data, dtype=np.float64).reshape(
                    int(self.image_height), int(self.image_width)
                )
                self.file_label.setText(f"PV: {pv_name}")
                self.display_image()
        except Exception as e:
            QMessageBox.critical(self, "PV Error", f"Failed to read PV:\n{e}")

    def toggle_auto_update(self, state):
        if state == Qt.Checked or state == Qt.Checked.value if hasattr(Qt.Checked, "value") else state == Qt.Checked:
            self.update_timer.start(1000)
        else:
            self.update_timer.stop()

    def display_image(self):
        if self.image_array is None:
            return

        disp = np.clip(self.image_array, self.lower_threshold, self.upper_threshold)
        dmin, dmax = disp.min(), disp.max()
        disp = ((disp - dmin) / (dmax - dmin) * 255.0) if dmax > dmin else np.zeros_like(disp)
        self._display_buffer = np.ascontiguousarray(disp, dtype=np.uint8)

        h, w = self._display_buffer.shape
        q_img = QImage(self._display_buffer.data, w, h, w, QImage.Format_Grayscale8)

        self.scene.clear()
        self.graphics_view.cal_markers.clear()
        self.scene.addPixmap(QPixmap.fromImage(q_img))
        self.scene.setSceneRect(0, 0, w, h)

        if self.cal_x is not None and self.cal_y is not None:
            self.graphics_view.draw_calibration_marker(self.cal_x, self.cal_y)

        self.image_info_label.setText(
            f"Image: {w}×{h} | Raw: {self.image_array.min():.0f}–{self.image_array.max():.0f} | "
            f"Display: {self.lower_threshold}–{self.upper_threshold}"
        )


def main():
    if QT_BACKEND == "PyQt5":
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    viewer = Sector27AngleMapper()
    viewer.show()
    exec_fn = getattr(app, "exec", app.exec_)
    sys.exit(exec_fn())


if __name__ == "__main__":
    main()
