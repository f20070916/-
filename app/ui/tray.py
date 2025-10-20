import logging
from typing import Optional

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QAction, QColor, QIcon
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFontComboBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QMenu,
        QPushButton,
        QColorDialog,
        QSpinBox,
        QSystemTrayIcon,
        QVBoxLayout,
    )
except Exception as e:  # pragma: no cover
    QApplication = object  # type: ignore
    QCheckBox = object  # type: ignore
    QComboBox = object  # type: ignore
    QDialog = object  # type: ignore
    QDialogButtonBox = object  # type: ignore
    QDoubleSpinBox = object  # type: ignore
    QFontComboBox = object  # type: ignore
    QFormLayout = object  # type: ignore
    QHBoxLayout = object  # type: ignore
    QLabel = object  # type: ignore
    QMenu = object  # type: ignore
    QPushButton = object  # type: ignore
    QColorDialog = object  # type: ignore
    QSpinBox = object  # type: ignore
    QSystemTrayIcon = object  # type: ignore
    QVBoxLayout = object  # type: ignore
    QAction = object  # type: ignore
    QColor = object  # type: ignore
    QIcon = object  # type: ignore

from .overlay import OverlayWindow
from ..core.pipeline import PipelineBridge

logger = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    def __init__(self, overlay: OverlayWindow, pipeline: PipelineBridge, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._overlay = overlay
        self._pipeline = pipeline

        layout = QVBoxLayout(self)
        form = QFormLayout()

        # Device selection
        self.device_combo = QComboBox()
        self.device_combo.addItems(["Default", "Device A", "Device B"])  # placeholder values
        form.addRow("Device", self.device_combo)

        # Model choice
        self.model_combo = QComboBox()
        self.model_combo.addItems(["Model 1", "Model 2", "Model 3"])  # placeholder values
        form.addRow("Model", self.model_combo)

        # Output toggles
        toggles_layout = QHBoxLayout()
        self.cb_original = QCheckBox("Original")
        self.cb_translation = QCheckBox("Translation")
        self.cb_translation.setChecked(True)
        toggles_layout.addWidget(self.cb_original)
        toggles_layout.addWidget(self.cb_translation)
        form.addRow("Outputs", toggles_layout)

        # Font controls
        self.font_combo = QFontComboBox()
        form.addRow("Font", self.font_combo)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(6, 120)
        self.font_size_spin.setValue(20)
        form.addRow("Font Size", self.font_size_spin)

        # Text color
        self.text_color_label = QLabel("#FFFFFF")
        self.btn_pick_text_color = QPushButton("Pick…")
        h_text_color = QHBoxLayout()
        h_text_color.addWidget(self.text_color_label)
        h_text_color.addWidget(self.btn_pick_text_color)
        form.addRow("Text Color", h_text_color)

        # Background color
        self.bg_color_label = QLabel("rgba(0,0,0,160)")
        self.btn_pick_bg_color = QPushButton("Pick…")
        h_bg_color = QHBoxLayout()
        h_bg_color.addWidget(self.bg_color_label)
        h_bg_color.addWidget(self.btn_pick_bg_color)
        form.addRow("Background", h_bg_color)

        # Scale
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.2, 5.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(1.0)
        form.addRow("Scale", self.scale_spin)

        layout.addLayout(form)

        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        layout.addWidget(buttons)

        # Connections
        buttons.accepted.connect(self._apply_and_close)
        buttons.rejected.connect(self.reject)
        self.btn_pick_text_color.clicked.connect(self._pick_text_color)
        self.btn_pick_bg_color.clicked.connect(self._pick_bg_color)

        # Internal state for colors
        self._text_color = QColor(255, 255, 255, 255)
        self._bg_color = QColor(0, 0, 0, 160)

    def _pick_text_color(self) -> None:
        color = QColorDialog.getColor(self._text_color, self, "Select Text Color", QColorDialog.ShowAlphaChannel)
        if color and color.isValid():
            self._text_color = color
            self.text_color_label.setText(self._format_rgba(color))

    def _pick_bg_color(self) -> None:
        color = QColorDialog.getColor(self._bg_color, self, "Select Background Color", QColorDialog.ShowAlphaChannel)
        if color and color.isValid():
            self._bg_color = color
            self.bg_color_label.setText(self._format_rgba(color))

    @staticmethod
    def _format_rgba(color: QColor) -> str:
        return f"rgba({color.red()},{color.green()},{color.blue()},{color.alpha()})"

    def _apply_and_close(self) -> None:
        # Apply to pipeline
        self._pipeline.set_device(self.device_combo.currentText())
        self._pipeline.set_model(self.model_combo.currentText())
        self._pipeline.set_output_toggles(self.cb_original.isChecked(), self.cb_translation.isChecked())
        # Apply to overlay
        self._overlay.set_font(self.font_combo.currentText(), self.font_size_spin.value())
        self._overlay.set_colors(
            (self._text_color.red(), self._text_color.green(), self._text_color.blue(), self._text_color.alpha()),
            (self._bg_color.red(), self._bg_color.green(), self._bg_color.blue(), self._bg_color.alpha()),
        )
        self._overlay.set_scale(self.scale_spin.value())
        self.accept()


class TrayIcon(QSystemTrayIcon):
    def __init__(self, overlay: OverlayWindow, pipeline: PipelineBridge, parent=None) -> None:
        icon = self._default_icon()
        super().__init__(icon, parent)
        self._overlay = overlay
        self._pipeline = pipeline

        # Build menu
        menu = QMenu()

        self.action_start = QAction("Start", menu)
        self.action_start.setCheckable(True)
        self.action_start.toggled.connect(self._on_start_toggled)
        menu.addAction(self.action_start)

        self.action_pause_overlay = QAction("Pause Overlay", menu)
        self.action_pause_overlay.setCheckable(True)
        self.action_pause_overlay.toggled.connect(self._on_pause_toggled)
        menu.addAction(self.action_pause_overlay)

        self.action_toggle_translation = QAction("Toggle Translation Output", menu)
        self.action_toggle_translation.triggered.connect(self._on_toggle_translation)
        menu.addAction(self.action_toggle_translation)

        self.action_copy_latest = QAction("Copy Latest Text", menu)
        self.action_copy_latest.triggered.connect(self._overlay.copy_latest_to_clipboard)
        menu.addAction(self.action_copy_latest)

        menu.addSeparator()

        self.action_settings = QAction("Settings…", menu)
        self.action_settings.triggered.connect(self._open_settings)
        menu.addAction(self.action_settings)

        menu.addSeparator()

        self.action_quit = QAction("Quit", menu)
        self.action_quit.triggered.connect(self._quit)
        menu.addAction(self.action_quit)

        self.setContextMenu(menu)
        self.setToolTip("Overlay Translator")
        try:
            self.activated.connect(self._on_activated)
        except Exception:
            pass

    def _default_icon(self) -> QIcon:
        try:
            icon = QIcon.fromTheme("applications-education")
            if not icon or icon.isNull():
                # fallback: simple colored square icon
                from PySide6.QtGui import QPixmap, QPainter, QColor

                pm = QPixmap(64, 64)
                pm.fill(Qt.transparent)
                painter = QPainter(pm)
                painter.fillRect(0, 0, 64, 64, QColor(20, 120, 220))
                painter.end()
                icon = QIcon(pm)
            return icon
        except Exception:
            return QIcon()

    # ------------- actions -------------
    def _on_start_toggled(self, checked: bool) -> None:
        if checked:
            self._pipeline.start(demo_mode=True)
        else:
            self._pipeline.stop()

    def _on_pause_toggled(self, checked: bool) -> None:
        self._overlay.pause(checked)

    def _on_toggle_translation(self) -> None:
        new_val = not self._pipeline.output_translation
        self._pipeline.set_output_toggles(self._pipeline.output_original, new_val)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self._overlay, self._pipeline)
        dlg.exec()

    def _quit(self) -> None:
        try:
            self._pipeline.stop()
        except Exception:
            pass
        QApplication.quit()

    def _on_activated(self, reason) -> None:  # type: ignore[override]
        try:
            if reason == QSystemTrayIcon.Trigger:
                # Toggle pause on single click
                new_val = not self._overlay.is_paused()
                self.action_pause_overlay.setChecked(new_val)
        except Exception:
            pass


__all__ = ["TrayIcon", "SettingsDialog"]
