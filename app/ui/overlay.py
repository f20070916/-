import logging
import queue
from typing import Optional, Tuple

try:
    from PySide6.QtCore import Qt, QTimer, QPoint
    from PySide6.QtGui import QColor, QFont, QGuiApplication
    from PySide6.QtWidgets import QLabel, QMainWindow, QApplication
except Exception as e:  # pragma: no cover - allows static analysis without PySide6 installed
    Qt = object  # type: ignore
    QTimer = object  # type: ignore
    QPoint = object  # type: ignore
    QColor = object  # type: ignore
    QFont = object  # type: ignore
    QGuiApplication = object  # type: ignore
    QLabel = object  # type: ignore
    QMainWindow = object  # type: ignore
    QApplication = object  # type: ignore
    logging.getLogger(__name__).warning("PySide6 not available: overlay UI will not be functional at runtime.")


logger = logging.getLogger(__name__)


class OverlayWindow(QMainWindow):
    """
    Always-on-top, translucent overlay window showing subtitle-like text.

    - Customizable font family, size, color and background.
    - Draggable by mouse.
    - Consumes text updates from a thread-safe queue without blocking the UI.
    - Supports manual scaling for HiDPI setups in addition to Qt's own scaling.
    """

    def __init__(
        self,
        text_queue: Optional["queue.Queue[str]"] = None,
        font_family: str = "Segoe UI",
        font_point_size: int = 20,
        text_color: Tuple[int, int, int, int] = (255, 255, 255, 255),
        background_rgba: Tuple[int, int, int, int] = (0, 0, 0, 160),
        poll_interval_ms: int = 80,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self._text_queue: "queue.Queue[str]" = text_queue or queue.Queue()
        self._poll_interval_ms = poll_interval_ms
        self._paused = False
        self._last_text = ""
        self._drag_pos: Optional[QPoint] = None
        self._manual_scale = max(scale, 0.2)

        # Window styling for overlay
        try:
            self.setWindowFlags(
                Qt.FramelessWindowHint
                | Qt.WindowStaysOnTopHint
                | Qt.Tool
                | Qt.BypassWindowManagerHint
            )
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WA_NoSystemBackground, True)
            self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        except Exception:
            pass

        # Content widget
        self._label = QLabel("", self)
        self._label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setWordWrap(True)

        # Apply initial styles
        self._font_family = font_family
        self._base_font_point_size = font_point_size
        self._font_point_size = max(1, int(self._base_font_point_size * self._manual_scale))
        self._text_color = QColor(*text_color)
        self._background_rgba = QColor(*background_rgba)
        self._apply_styles()

        # size and position
        screen = None
        try:
            screen = QGuiApplication.primaryScreen()
        except Exception:
            screen = None
        if screen is not None:
            geo = screen.availableGeometry()
            width = int(geo.width() * 0.6)
            height = int(geo.height() * 0.2)
            self.resize(width, height)
            # place near bottom center
            x = geo.x() + (geo.width() - width) // 2
            y = geo.y() + int(geo.height() * 0.75)
            self.move(x, y)
        else:
            self.resize(800, 160)

        # Timer to poll text queue
        self._timer: Optional[QTimer] = None
        try:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self._on_timer)
            self._timer.start(self._poll_interval_ms)
        except Exception:
            self._timer = None

    # ---------------------- public API ----------------------
    @property
    def text_queue(self) -> "queue.Queue[str]":
        return self._text_queue

    def set_scale(self, scale: float) -> None:
        self._manual_scale = max(scale, 0.2)
        try:
            base = getattr(self, "_base_font_point_size", self._font_point_size)
        except Exception:
            base = self._font_point_size
        self._font_point_size = max(1, int(base * self._manual_scale))
        self._apply_styles()

    def set_font(self, family: Optional[str] = None, point_size: Optional[int] = None) -> None:
        if family is not None:
            self._font_family = family
        if point_size is not None:
            self._base_font_point_size = point_size
        try:
            base = getattr(self, "_base_font_point_size", self._font_point_size)
        except Exception:
            base = self._font_point_size
        self._font_point_size = max(1, int(base * self._manual_scale))
        self._apply_styles()

    def set_colors(
        self,
        text_rgba: Optional[Tuple[int, int, int, int]] = None,
        background_rgba: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        if text_rgba is not None:
            self._text_color = QColor(*text_rgba)
        if background_rgba is not None:
            self._background_rgba = QColor(*background_rgba)
        self._apply_styles()

    def pause(self, value: bool) -> None:
        self._paused = bool(value)

    def toggle_pause(self) -> None:
        self._paused = not self._paused

    def is_paused(self) -> bool:
        return self._paused

    def set_text(self, text: str) -> None:
        self._last_text = text
        try:
            self._label.setText(text)
        except Exception:
            pass

    def append_text(self, text: str, separator: str = " ") -> None:
        if not text:
            return
        if self._last_text:
            self.set_text(self._last_text + separator + text)
        else:
            self.set_text(text)

    def copy_latest_to_clipboard(self) -> None:
        try:
            cb = QApplication.clipboard()
            cb.setText(self._last_text or "")
        except Exception:
            pass

    # ---------------------- internals ----------------------
    def _apply_styles(self) -> None:
        try:
            font = QFont(self._font_family, self._font_point_size)
            font.setStyleStrategy(QFont.PreferAntialias)
            self._label.setFont(font)
            # Avoid blending bug by setting background via stylesheet
            rgba_text = (
                self._text_color.red(),
                self._text_color.green(),
                self._text_color.blue(),
                self._text_color.alpha(),
            )
            rgba_bg = (
                self._background_rgba.red(),
                self._background_rgba.green(),
                self._background_rgba.blue(),
                self._background_rgba.alpha(),
            )
            padding = max(6, int(12 * self._manual_scale))
            radius = max(6, int(12 * self._manual_scale))
            style = (
                f"QLabel {{"
                f" color: rgba({rgba_text[0]}, {rgba_text[1]}, {rgba_text[2]}, {rgba_text[3]});"
                f" background-color: rgba({rgba_bg[0]}, {rgba_bg[1]}, {rgba_bg[2]}, {rgba_bg[3]});"
                f" padding: {padding}px;"
                f" border-radius: {radius}px;"
                f"}}"
            )
            self._label.setStyleSheet(style)
            self._label.adjustSize()
        except Exception as e:
            logger.debug("Failed to apply styles: %s", e)

    def _on_timer(self) -> None:
        if self._paused:
            return
        updated = False
        try:
            # Drain queue quickly to show latest text
            while True:
                item = self._text_queue.get_nowait()
                self._last_text = item
                updated = True
        except queue.Empty:
            pass
        if updated:
            try:
                self._label.setText(self._last_text)
            except Exception:
                pass

    # ---------------------- draggable behavior ----------------------
    def mousePressEvent(self, event):  # type: ignore[override]
        try:
            if event.button() == Qt.LeftButton:
                self._drag_pos = event.globalPosition().toPoint()
                event.accept()
        except Exception:
            pass

    def mouseMoveEvent(self, event):  # type: ignore[override]
        try:
            if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
                delta = event.globalPosition().toPoint() - self._drag_pos
                self.move(self.pos() + delta)
                self._drag_pos = event.globalPosition().toPoint()
                event.accept()
        except Exception:
            pass

    def mouseReleaseEvent(self, event):  # type: ignore[override]
        try:
            if event.button() == Qt.LeftButton:
                self._drag_pos = None
                event.accept()
        except Exception:
            pass


__all__ = ["OverlayWindow"]
