import io
import math
import os
import wave
from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import soundfile as sf  # type: ignore
except Exception:  # pragma: no cover - optional at runtime
    sf = None  # type: ignore


def generate_sine_wave(sample_rate: int, duration_s: float, freq_hz: float = 1000.0, amplitude: float = 0.2) -> np.ndarray:
    """Generate a mono sine wave at the given frequency.

    Returns float32 in range [-1, 1].
    """
    n_samples = int(sample_rate * duration_s)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    wave = amplitude * np.sin(2.0 * math.pi * freq_hz * t)
    return wave.astype(np.float32)


def _pcm16_from_float(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


def write_wav_mono(path: str, data: np.ndarray, sample_rate: int) -> None:
    """Write mono WAV file. Prefers soundfile if available, else falls back to wave module."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if sf is not None:
        sf.write(path, data.astype(np.float32), sample_rate, subtype="PCM_16")
        return
    pcm = _pcm16_from_float(data)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def read_wav_mono(path: str, target_sample_rate: int | None = None) -> Tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 [-1, 1]. If stereo, averages channels.
    Optionally resamples using simple linear interpolation when target_sample_rate is provided.
    """
    if sf is not None:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
    else:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            x = x.reshape(-1, n_channels).mean(axis=1)
        data = x
    if target_sample_rate and target_sample_rate != sr:
        data = _resample_linear(data, sr, target_sample_rate)
        sr = target_sample_rate
    return data.astype(np.float32, copy=False), int(sr)


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if len(x) == 0:
        return x
    ratio = float(dst_sr) / float(src_sr)
    out_len = int(math.floor(len(x) * ratio))
    # positions in src
    pos = np.arange(out_len, dtype=np.float32) / ratio
    idx = np.floor(pos).astype(np.int64)
    frac = pos - idx
    idx1 = np.clip(idx + 1, 0, len(x) - 1)
    y = x[idx] * (1.0 - frac) + x[idx1] * frac
    return y.astype(np.float32)
