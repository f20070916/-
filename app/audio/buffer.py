import math
import threading
from collections import deque
from typing import Callable, Deque, Iterable, List, Optional, Sequence, Tuple, Union

Number = Union[int, float]


# -------- Audio utilities (resampling, mono conversion, RMS) -------- #

def to_mono(samples: Union[Sequence[Number], Sequence[Sequence[Number]]]) -> List[float]:
    """
    Ensure samples are mono. If samples are a 2D sequence (frames, channels),
    average channels to mono. If already 1D, return as float list.
    """
    if not samples:
        return []
    # Detect 2D by checking first element
    first = samples[0]
    if isinstance(first, (list, tuple)):
        # Average across channels
        mono: List[float] = []
        for frame in samples:  # type: ignore[assignment]
            if isinstance(frame, (list, tuple)) and len(frame) > 0:
                mono.append(float(sum(frame) / len(frame)))
            else:
                mono.append(float(frame) if isinstance(frame, (int, float)) else 0.0)
        return mono
    # Already mono
    return [float(x) for x in samples]  # type: ignore[list-item]


def linear_resample(
    samples: Sequence[Number],
    in_rate: int,
    out_rate: int,
) -> List[float]:
    """
    Simple linear interpolation resampler. Works with Python lists and does not
    require external dependencies. Suitable for diagnostics and speech use-cases.
    """
    if in_rate <= 0 or out_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if not samples:
        return []
    if in_rate == out_rate:
        return [float(x) for x in samples]

    src = [float(x) for x in samples]
    n_src = len(src)
    if n_src == 1:
        return [src[0]] * int(round(out_rate / in_rate))

    # Map output sample indices to source positions using endpoint-inclusive mapping
    n_out = max(1, int(round((n_src - 1) * (out_rate / in_rate))) + 1)
    result: List[float] = []
    scale = (n_src - 1) / (n_out - 1) if n_out > 1 else 0.0
    for i in range(n_out):
        pos = i * scale
        idx = int(math.floor(pos))
        frac = pos - idx
        if idx >= n_src - 1:
            y = src[-1]
        else:
            y = src[idx] * (1.0 - frac) + src[idx + 1] * frac
        result.append(y)
    return result


def resample_to_mono_16k(
    frames: Union[Sequence[Number], Sequence[Sequence[Number]]],
    in_rate: int,
    target_rate: int = 16000,
) -> List[float]:
    mono = to_mono(frames)
    return linear_resample(mono, in_rate, target_rate)


def rms(samples: Sequence[Number]) -> float:
    if not samples:
        return 0.0
    s = 0.0
    for x in samples:
        fx = float(x)
        s += fx * fx
    return math.sqrt(s / len(samples))


def dbfs_from_rms(rms_value: float, floor_db: float = -100.0) -> float:
    if rms_value <= 0:
        return floor_db
    db = 20.0 * math.log10(max(rms_value, 1e-12))
    return max(db, floor_db)


# -------- Ring buffer and RMS meter -------- #


class RingBuffer:
    """
    Thread-safe ring buffer for mono float audio samples at a fixed sample rate.

    The buffer stores up to latency_budget_seconds worth of audio. When writing
    would exceed this budget, oldest samples are dropped to stay within the
    latency target.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_frames: int = 1600,
        latency_budget_seconds: float = 0.5,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive")
        if latency_budget_seconds <= 0:
            raise ValueError("latency_budget_seconds must be positive")
        self.sample_rate = sample_rate
        self.chunk_frames = chunk_frames
        self.latency_budget_seconds = latency_budget_seconds
        self._buf: Deque[float] = deque()
        self._lock = threading.Lock()
        self._budget_frames = int(round(self.latency_budget_seconds * self.sample_rate))
        # Ensure budget covers at least one chunk
        self._budget_frames = max(self._budget_frames, self.chunk_frames)

    def write(self, samples: Sequence[Number]) -> int:
        """
        Append samples. Returns the number of samples dropped to maintain the
        latency budget.
        """
        if not samples:
            return 0
        dropped = 0
        with self._lock:
            for x in samples:
                self._buf.append(float(x))
            # Drop old samples beyond budget
            excess = max(0, len(self._buf) - self._budget_frames)
            for _ in range(excess):
                self._buf.popleft()
                dropped += 1
        return dropped

    def available(self) -> int:
        with self._lock:
            return len(self._buf)

    def pop_chunk(self) -> Optional[List[float]]:
        with self._lock:
            if len(self._buf) < self.chunk_frames:
                return None
            out = [self._buf.popleft() for _ in range(self.chunk_frames)]
            return out

    def drain(self) -> List[float]:
        with self._lock:
            out = list(self._buf)
            self._buf.clear()
            return out


class RMSMeter:
    """
    Rolling RMS meter with a configurable window, updated incrementally.
    """

    def __init__(self, sample_rate: int = 16000, window_seconds: float = 0.2) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.sample_rate = sample_rate
        self.window_frames = max(1, int(round(window_seconds * sample_rate)))
        self._sq: Deque[float] = deque()
        self._sum_sq: float = 0.0

    def update(self, samples: Sequence[Number]) -> float:
        for x in samples:
            fx = float(x)
            val = fx * fx
            self._sq.append(val)
            self._sum_sq += val
            if len(self._sq) > self.window_frames:
                old = self._sq.popleft()
                self._sum_sq -= old
        return self.current_rms()

    def current_rms(self) -> float:
        n = len(self._sq)
        if n == 0:
            return 0.0
        return math.sqrt(max(self._sum_sq, 0.0) / n)

    def current_dbfs(self, floor_db: float = -100.0) -> float:
        return dbfs_from_rms(self.current_rms(), floor_db=floor_db)


# -------- High-level chunker to pull from RingBuffer and deliver -------- #


class ChunkDeliverer(threading.Thread):
    """
    Background thread that reads fixed-size chunks from a RingBuffer and delivers
    them to a callback along with the sample_rate.
    """

    def __init__(
        self,
        buffer: RingBuffer,
        on_chunk: Callable[[List[float], int], None],
        stop_event: threading.Event,
        poll_interval: float = 0.01,
    ) -> None:
        super().__init__(daemon=True)
        self.buffer = buffer
        self.on_chunk = on_chunk
        self.stop_event = stop_event
        self.poll_interval = poll_interval

    def run(self) -> None:
        import time

        while not self.stop_event.is_set():
            chunk = self.buffer.pop_chunk()
            if chunk is None:
                time.sleep(self.poll_interval)
                continue
            try:
                self.on_chunk(chunk, self.buffer.sample_rate)
            except Exception:
                # Do not crash the background thread
                pass
