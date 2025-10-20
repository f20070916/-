import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

try:
    import keyboard  # type: ignore
except Exception:  # pragma: no cover - allows running without keyboard installed
    keyboard = None  # type: ignore
    logger.info("Global hotkeys disabled: 'keyboard' library not available.")


class HotkeyManager:
    """
    Register global hotkeys using the optional 'keyboard' library.

    If the dependency is missing or hotkey registration fails, the manager falls back to no-op
    and logs a warning, keeping the app functional.
    """

    def __init__(
        self,
        toggle_translation_cb: Callable[[], None],
        copy_latest_cb: Callable[[], None],
        pause_overlay_cb: Callable[[], None],
        hotkey_toggle: str = "alt+t",
        hotkey_copy: str = "alt+c",
        hotkey_pause: str = "alt+p",
    ) -> None:
        self._toggle_cb = toggle_translation_cb
        self._copy_cb = copy_latest_cb
        self._pause_cb = pause_overlay_cb
        self._hotkey_toggle = hotkey_toggle
        self._hotkey_copy = hotkey_copy
        self._hotkey_pause = hotkey_pause
        self._registered = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._registered:
                return
            if keyboard is None:
                logger.warning("Hotkey manager not started: keyboard library unavailable.")
                return
            try:
                keyboard.add_hotkey(self._hotkey_toggle, self._safe_call, args=(self._toggle_cb,))
                keyboard.add_hotkey(self._hotkey_copy, self._safe_call, args=(self._copy_cb,))
                keyboard.add_hotkey(self._hotkey_pause, self._safe_call, args=(self._pause_cb,))
                self._registered = True
                logger.info("Global hotkeys registered [%s, %s, %s]", self._hotkey_toggle, self._hotkey_copy, self._hotkey_pause)
            except Exception as e:
                logger.warning("Failed to register global hotkeys: %s", e)
                self._registered = False

    def stop(self) -> None:
        with self._lock:
            if not self._registered:
                return
            if keyboard is None:
                return
            try:
                keyboard.remove_hotkey(self._hotkey_toggle)
                keyboard.remove_hotkey(self._hotkey_copy)
                keyboard.remove_hotkey(self._hotkey_pause)
            except Exception:
                pass
            self._registered = False

    @staticmethod
    def _safe_call(cb: Callable[[], None]) -> None:
        try:
            cb()
        except Exception as e:
            logger.error("Hotkey callback failed: %s", e)


__all__ = ["HotkeyManager"]
