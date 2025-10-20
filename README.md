Windows WASAPI loopback audio capture module

Overview
- app/audio/wasapi.py implements a Windows loopback audio capture source using:
  - Preferred backend: soundcard (WASAPI loopback via default or selected speaker)
  - Fallback backend: sounddevice with WASAPI loopback
- app/audio/buffer.py provides a simple ring buffer, linear resampling to 16 kHz mono, and RMS metering utilities.
- scripts/windows_audio_diagnostic.py lists loopback-capable devices and captures a few seconds for basic verification.

APIs
- LoopbackAudioCapture
  - list_loopback_devices() -> List[DeviceInfo]
  - start(on_audio_chunk: Callable[[List[float], int], None]) -> None
  - stop() -> None
  - Audio is delivered as mono float32-like Python floats in fixed-size chunks (default 1600 frames = 100 ms at 16 kHz).

Notes
- On non-Windows platforms, starting capture will raise an error.
- Dependencies for capture (not required to run tests):
  - soundcard >= 0.4 (preferred), or
  - sounddevice >= 0.4 with WASAPI (fallback)
- The buffer utilities and tests are pure-Python and do not require NumPy/Scipy.

Tests
- Minimal tests cover the ring buffer behavior, RMS metering, and resampling properties.
- Run with: pytest -q
