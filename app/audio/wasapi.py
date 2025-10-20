import logging
import sys
import threading
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

from .buffer import (
    ChunkDeliverer,
    RingBuffer,
    RMSMeter,
    resample_to_mono_16k,
)

logger = logging.getLogger(__name__)


@dataclass
class DeviceInfo:
    name: str
    id: Optional[str] = None
    backend: Optional[str] = None


def is_windows() -> bool:
    return sys.platform.startswith("win32") or sys.platform.startswith("cygwin")


class LoopbackAudioCapture:
    """
    Windows WASAPI loopback capture with two backends:
    - soundcard (preferred)
    - sounddevice (fallback using WASAPI loopback)

    Captures system audio, resamples to 16 kHz mono, buffers it and delivers
    fixed-size chunks to a callback.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        backend: Optional[str] = None,
        chunk_frames: int = 1600,
        latency_budget_seconds: float = 0.5,
    ) -> None:
        self.device = device
        self.backend = backend  # 'soundcard' | 'sounddevice' | None (auto)
        self.chunk_frames = chunk_frames
        self.latency_budget_seconds = latency_budget_seconds
        self.sample_rate = 16000

        self._buffer = RingBuffer(
            sample_rate=self.sample_rate,
            chunk_frames=self.chunk_frames,
            latency_budget_seconds=self.latency_budget_seconds,
        )
        self._rms = RMSMeter(sample_rate=self.sample_rate)
        self._stop_event = threading.Event()
        self._deliverer: Optional[ChunkDeliverer] = None

        self._thread: Optional[threading.Thread] = None
        self._sd_stream = None  # type: ignore[var-annotated]
        self._sc_recorder = None  # type: ignore[var-annotated]

    # ---------- Public API ---------- #

    def list_loopback_devices(self) -> List[DeviceInfo]:
        devs: List[DeviceInfo] = []
        # soundcard speakers
        try:
            import soundcard as sc  # type: ignore

            for spk in sc.all_speakers():
                devs.append(DeviceInfo(name=spk.name, id=spk.id, backend="soundcard"))
        except Exception:
            pass
        # sounddevice WASAPI outputs
        try:
            import sounddevice as sd  # type: ignore

            hostapis = sd.query_hostapis()
            wasapi_index = None
            for i, ha in enumerate(hostapis):
                if ha.get("name", "").lower().find("wasapi") != -1:
                    wasapi_index = i
                    break
            if wasapi_index is not None:
                for dev in sd.query_devices():
                    if dev.get("hostapi") == wasapi_index and dev.get("max_output_channels", 0) > 0:
                        devs.append(DeviceInfo(name=dev.get("name", "(unknown)"), id=str(dev.get("index")), backend="sounddevice"))
        except Exception:
            pass
        return devs

    def start(self, on_audio_chunk: Callable[[List[float], int], None]) -> None:
        if not is_windows():
            raise RuntimeError("LoopbackAudioCapture is only supported on Windows (WASAPI)")
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._deliverer = ChunkDeliverer(self._buffer, on_audio_chunk, self._stop_event)
        self._deliverer.start()

        backend = self._select_backend()
        if backend == "soundcard":
            self._thread = threading.Thread(target=self._run_soundcard, name="WASAPI-soundcard", daemon=True)
        elif backend == "sounddevice":
            self._thread = threading.Thread(target=self._run_sounddevice, name="WASAPI-sounddevice", daemon=True)
        else:
            raise RuntimeError("No available backend for loopback capture. Install 'soundcard' or 'sounddevice'.")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._deliverer is not None:
            self._deliverer.join(timeout=1.0)
            self._deliverer = None
        # Close streams if any
        try:
            if self._sd_stream is not None:
                self._sd_stream.close()
        except Exception:
            pass
        self._sd_stream = None
        try:
            if self._sc_recorder is not None:
                self._sc_recorder.close()
        except Exception:
            pass
        self._sc_recorder = None

    # ---------- Internal helpers ---------- #

    def _select_backend(self) -> Optional[str]:
        if self.backend in ("soundcard", "sounddevice"):
            return self.backend
        # Prefer soundcard if available
        try:
            import soundcard  # noqa: F401

            return "soundcard"
        except Exception:
            pass
        try:
            import sounddevice  # noqa: F401

            return "sounddevice"
        except Exception:
            pass
        return None

    def _run_soundcard(self) -> None:
        try:
            import soundcard as sc  # type: ignore
        except Exception as e:
            logger.error("soundcard backend not available: %s", e)
            return
        # Choose speaker
        speaker = None
        if self.device:
            for spk in sc.all_speakers():
                if self.device.lower() in (spk.name or "").lower() or self.device == spk.id:
                    speaker = spk
                    break
        if speaker is None:
            speaker = sc.default_speaker()
        # Open loopback recorder
        try:
            mic = sc.get_microphone(id=speaker.id, include_loopback=True)
            samplerate = 48000
            blocksize = 2048
            self._sc_recorder = mic.recorder(samplerate=samplerate, blocksize=blocksize)
        except Exception as e:
            logger.error("Failed to open soundcard loopback: %s", e)
            return
        # Main loop
        self._sc_recorder.__enter__()
        try:
            while not self._stop_event.is_set():
                try:
                    data = self._sc_recorder.record(numframes=blocksize)
                except Exception:
                    break
                # data: shape (frames, channels), float32 -1..1
                mono16k = resample_to_mono_16k(data.tolist(), in_rate=samplerate)
                self._rms.update(mono16k)
                self._buffer.write(mono16k)
        finally:
            try:
                self._sc_recorder.__exit__(None, None, None)
            except Exception:
                pass

    def _run_sounddevice(self) -> None:
        try:
            import sounddevice as sd  # type: ignore
        except Exception as e:
            logger.error("sounddevice backend not available: %s", e)
            return

        # Select WASAPI hostapi and a loopback-able output device
        samplerate = 48000
        channels = 2
        wasapi = None
        try:
            wasapi = sd.WasapiSettings(loopback=True)
        except Exception:
            wasapi = None

        device_index = None
        try:
            hostapis = sd.query_hostapis()
            wasapi_index = None
            for i, ha in enumerate(hostapis):
                if ha.get("name", "").lower().find("wasapi") != -1:
                    wasapi_index = i
                    break
            devices = sd.query_devices()
            candidates: List[Tuple[int, dict]] = []
            for idx, dev in enumerate(devices):
                if (wasapi_index is None or dev.get("hostapi") == wasapi_index) and dev.get("max_output_channels", 0) > 0:
                    candidates.append((idx, dev))
            if self.device:
                low = self.device.lower()
                for idx, dev in candidates:
                    if low in dev.get("name", "").lower() or self.device == str(dev.get("index")):
                        device_index = idx
                        break
            if device_index is None and candidates:
                device_index = candidates[0][0]
        except Exception:
            pass

        def callback(indata, frames, time, status):  # type: ignore[no-redef]
            if status:
                # Non-fatal; just log and continue
                logger.debug("sounddevice status: %s", status)
            try:
                data_list = indata.tolist()
                mono16k = resample_to_mono_16k(data_list, in_rate=samplerate)
                self._rms.update(mono16k)
                self._buffer.write(mono16k)
            except Exception:
                pass

        try:
            self._sd_stream = sd.InputStream(
                samplerate=samplerate,
                channels=channels,
                dtype="float32",
                device=device_index,
                callback=callback,
                blocksize=2048,
                extra_settings=wasapi,  # type: ignore[arg-type]
            )
            self._sd_stream.start()
            while not self._stop_event.is_set():
                self._stop_event.wait(timeout=0.1)
        except Exception as e:
            logger.error("Failed to open sounddevice loopback: %s", e)
        finally:
            try:
                if self._sd_stream is not None:
                    self._sd_stream.stop()
            except Exception:
                pass


__all__ = [
    "DeviceInfo",
    "LoopbackAudioCapture",
]
