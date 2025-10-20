import logging
import queue
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class PipelineBridge:
    """
    A thin bridge that exposes a thread-safe queue for UI consumption and
    provides start/stop controls for an external pipeline.

    In a real application, this would connect to audio devices, models, etc.
    Here we provide a controllable stub with a background demo producer that can be enabled.
    """

    def __init__(self) -> None:
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.running = False
        self._producer_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.device: Optional[str] = None
        self.model: Optional[str] = None
        self.output_original = False
        self.output_translation = True
        self._demo_mode = False

    def set_device(self, device: Optional[str]) -> None:
        self.device = device
        logger.info("Device set to %s", device)

    def set_model(self, model: Optional[str]) -> None:
        self.model = model
        logger.info("Model set to %s", model)

    def set_output_toggles(self, original: bool, translation: bool) -> None:
        self.output_original = original
        self.output_translation = translation
        logger.info("Output toggles - original: %s, translation: %s", original, translation)

    def start(self, demo_mode: bool = False) -> None:
        if self.running:
            return
        self.running = True
        self._stop_event.clear()
        self._demo_mode = demo_mode
        if demo_mode:
            self._producer_thread = threading.Thread(target=self._demo_producer, daemon=True)
            self._producer_thread.start()
        logger.info("Pipeline started (demo_mode=%s)", demo_mode)

    def stop(self) -> None:
        if not self.running:
            return
        self._stop_event.set()
        self.running = False
        logger.info("Pipeline stopped")

    def push_text(self, text: str) -> None:
        self.queue.put(text)

    def _demo_producer(self) -> None:
        i = 0
        while not self._stop_event.is_set():
            i += 1
            parts = []
            if self.output_original:
                parts.append(f"Original #{i}")
            if self.output_translation:
                parts.append(f"Translation #{i}")
            if parts:
                self.queue.put("  |  ".join(parts))
            time.sleep(1.0)


__all__ = ["PipelineBridge"]
