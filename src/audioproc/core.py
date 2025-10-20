import json
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .audio_util import read_wav_mono, write_wav_mono


@dataclass
class ProcessorConfig:
    sample_rate: int = 48000
    frame_size: int = 512
    simulate_work_ms: float = 0.0  # sleep to simulate compute load per frame


class AudioProcessor:
    def __init__(self, config: ProcessorConfig):
        self.config = config

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        # Pass-through processing. Insert your DSP here.
        if self.config.simulate_work_ms > 0:
            time.sleep(self.config.simulate_work_ms / 1000.0)
        return frame


@dataclass
class RunMetrics:
    total_ms: float
    audio_ms: float
    frame_ms: float
    mean_proc_ms: float
    p90_proc_ms: float
    e2e_latency_ms: float
    rt_factor: float
    frames: int

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "total_ms": self.total_ms,
            "audio_ms": self.audio_ms,
            "frame_ms": self.frame_ms,
            "mean_proc_ms": self.mean_proc_ms,
            "p90_proc_ms": self.p90_proc_ms,
            "e2e_latency_ms": self.e2e_latency_ms,
            "rt_factor": self.rt_factor,
            "frames": self.frames,
        }


def process_wav(input_path: str, output_path: str, *, sample_rate: int, frame_size: int, simulate_work_ms: float = 0.0) -> RunMetrics:
    config = ProcessorConfig(sample_rate=sample_rate, frame_size=frame_size, simulate_work_ms=simulate_work_ms)
    proc = AudioProcessor(config)

    x, sr = read_wav_mono(input_path, target_sample_rate=sample_rate)

    n = len(x)
    ptr = 0
    y: List[np.ndarray] = []
    frame_times: List[float] = []

    t0 = time.perf_counter()

    while ptr < n:
        frame = x[ptr : ptr + frame_size]
        if len(frame) < frame_size:
            pad = np.zeros(frame_size - len(frame), dtype=np.float32)
            frame = np.concatenate([frame, pad])
        t_frame0 = time.perf_counter()
        out = proc.process_frame(frame)
        frame_times.append((time.perf_counter() - t_frame0) * 1000.0)
        y.append(out)
        ptr += frame_size

    y_arr = np.concatenate(y, axis=0)
    y_arr = y_arr[:n]  # trim padding

    total_ms = (time.perf_counter() - t0) * 1000.0
    audio_ms = (n / float(sample_rate)) * 1000.0
    frame_ms = (frame_size / float(sample_rate)) * 1000.0

    mean_proc_ms = float(np.mean(frame_times)) if frame_times else 0.0
    p90_proc_ms = float(np.percentile(frame_times, 90)) if frame_times else 0.0

    e2e_latency_ms = frame_ms + mean_proc_ms
    rt_factor = total_ms / audio_ms if audio_ms > 0 else 0.0

    write_wav_mono(output_path, y_arr.astype(np.float32), sample_rate)

    return RunMetrics(
        total_ms=total_ms,
        audio_ms=audio_ms,
        frame_ms=frame_ms,
        mean_proc_ms=mean_proc_ms,
        p90_proc_ms=p90_proc_ms,
        e2e_latency_ms=e2e_latency_ms,
        rt_factor=rt_factor,
        frames=len(frame_times),
    )


def dump_metrics(metrics: RunMetrics, path: Optional[str]) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics.to_dict(), f, indent=2)
