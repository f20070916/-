import logging
import sys

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication
except Exception:
    print("PySide6 is required to run this application.")
    sys.exit(0)

from app.ui.overlay import OverlayWindow
from app.ui.tray import TrayIcon
from app.core.pipeline import PipelineBridge
from app.core.hotkeys import HotkeyManager


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def main() -> int:
    setup_logging()

    # High-DPI friendly settings
    try:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
        # Prefer rounding policy that avoids blurry scaling if available
        try:
            QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
                Qt.HighDpiScaleFactorRoundingPolicy.PassThrough  # type: ignore[attr-defined]
            )
        except Exception:
            pass
    except Exception:
        pass

    app = QApplication(sys.argv)

    pipeline = PipelineBridge()
    overlay = OverlayWindow(text_queue=pipeline.queue)
    overlay.show()

    tray = TrayIcon(overlay=overlay, pipeline=pipeline)
    tray.show()

    # Hotkeys
    hk = HotkeyManager(
        toggle_translation_cb=lambda: pipeline.set_output_toggles(
            pipeline.output_original, not pipeline.output_translation
        ),
        copy_latest_cb=overlay.copy_latest_to_clipboard,
        pause_overlay_cb=overlay.toggle_pause,
    )
    hk.start()

    # Optionally start demo producer to visualize overlay
    # pipeline.start(demo_mode=True)

    ret = app.exec()

    hk.stop()
    pipeline.stop()
    return ret


if __name__ == "__main__":
    raise SystemExit(main())
