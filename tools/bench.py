#!/usr/bin/env python3
"""
Audio loopback benchmarking tool.

This script measures end-to-end latency by playing a short beep on the default
(or selected) output device and recording the resulting signal from the default
(or selected) input device. On Windows, you can use WASAPI loopback mode to
capture what is being played on the output device without external cabling.

Requirements:
- Python 3.8+
- numpy
- sounddevice (recommended)

Usage examples:
  python tools/bench.py
  python tools/bench.py --repeats 5 --fs 48000 --use-wasapi-loopback
  python tools/bench.py --input-device 3 --output-device 4
  python tools/bench.py --smoke  # one-shot with pass/fail threshold

Notes:
- If WASAPI loopback is not available, you can enable a system loopback input
  (e.g., "Stereo Mix") or use a virtual audio cable to route output to input.
- For reliable results, reduce system volume normalization and disable audio
  enhancements.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

try:
    import numpy as np
except Exception as e:  # pragma: no cover - runtime dependency notice only
    print("Error: numpy is required. Install with: pip install numpy", file=sys.stderr)
    raise

try:
    import sounddevice as sd  # type: ignore
except Exception as e:  # pragma: no cover - runtime dependency notice only
    print("Error: sounddevice is required. Install with: pip install sounddevice", file=sys.stderr)
    raise


def list_devices() -> None:
    try:
        print(sd.query_devices())
    except Exception as e:
        print(f"Could not query audio devices: {e}")


@dataclass
class BenchResult:
    latencies_ms: list[float]

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else float('nan')

    @property
    def std_ms(self) -> float:
        return float(np.std(self.latencies_ms)) if self.latencies_ms else float('nan')



def generate_beep(fs: int, freq_hz: float, duration_s: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(duration_s * fs), dtype=np.float32) / fs
    wave = np.sin(2 * np.pi * freq_hz * t).astype(np.float32)
    # Apply a short fade-in/out to minimize clicks
    n = len(wave)
    fade_len = max(1, int(0.005 * fs))  # 5 ms
    window = np.ones(n, dtype=np.float32)
    window[:fade_len] = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    window[-fade_len:] = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    wave *= window
    wave *= amplitude
    return wave.reshape(-1, 1)  # mono column vector


def correlate_latency_samples(recorded: np.ndarray, template: np.ndarray) -> int:
    # Flatten and normalize
    r = recorded.astype(np.float32).flatten()
    t = template.astype(np.float32).flatten()
    t = t - np.mean(t)
    t_norm = np.max(np.abs(t))
    if t_norm > 0:
        t = t / t_norm
    r = r - np.mean(r)
    # Valid correlation to find start index
    corr = np.correlate(r, t, mode='valid')
    idx = int(np.argmax(corr))
    return idx


def measure_latency_once(
    fs: int,
    pre_roll_s: float,
    beep: np.ndarray,
    in_device: int | str | None,
    out_device: int | str | None,
    use_wasapi_loopback: bool,
) -> float:
    # Total recording length: pre-roll + beep + tail
    tail_s = 0.4
    rec_len_s = pre_roll_s + len(beep) / fs + tail_s
    rec_frames = int(rec_len_s * fs)

    # Optionally configure WASAPI loopback by opening an input stream with loopback=True
    in_stream_kwargs = {}
    if use_wasapi_loopback:
        try:
            # Using sounddevice's WASAPI loopback
            in_stream_kwargs["loopback"] = True  # type: ignore[arg-type]
            # When using loopback, the input device must be the output device index
            if out_device is not None:
                in_device = out_device
        except Exception:
            pass

    # Start recording first
    recording = sd.rec(rec_frames, samplerate=fs, channels=1, dtype='float32', device=in_device)
    # Ensure stream is open before playing
    sd.sleep(int(pre_roll_s * 1000))

    t_play_start = time.perf_counter()
    sd.play(beep, fs, device=out_device)

    # Wait for both recording and playback to complete
    sd.wait()

    # Compute correlation to find beep onset in recorded signal
    idx = correlate_latency_samples(recording[:, 0], beep[:, 0])
    pre_roll_samples = int(pre_roll_s * fs)
    latency_samples = max(0, idx - pre_roll_samples)
    latency_ms = 1000.0 * latency_samples / fs
    return float(latency_ms)


def run_bench(
    repeats: int,
    fs: int,
    freq: float,
    duration_s: float,
    pre_roll_s: float,
    in_device: int | str | None,
    out_device: int | str | None,
    use_wasapi_loopback: bool,
) -> BenchResult:
    beep = generate_beep(fs, freq, duration_s)
    latencies = []
    for i in range(repeats):
        try:
            lat = measure_latency_once(fs, pre_roll_s, beep, in_device, out_device, use_wasapi_loopback)
            print(f"[bench] Iter {i+1}/{repeats}: latency = {lat:.1f} ms")
            latencies.append(lat)
        except Exception as e:
            print(f"[bench] Iter {i+1}/{repeats} failed: {e}")
    return BenchResult(latencies_ms=latencies)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audio loopback benchmarking tool")
    parser.add_argument("--fs", type=int, default=48000, help="Sample rate")
    parser.add_argument("--freq", type=float, default=1000.0, help="Beep frequency in Hz")
    parser.add_argument("--duration", type=float, default=0.1, help="Beep duration in seconds")
    parser.add_argument("--pre-roll", type=float, default=0.3, help="Silence before beep (seconds)")
    parser.add_argument("--repeats", type=int, default=5, help="Number of iterations")
    parser.add_argument("--input-device", type=str, default=None, help="Input device index or substring to match")
    parser.add_argument("--output-device", type=str, default=None, help="Output device index or substring to match")
    parser.add_argument("--use-wasapi-loopback", action="store_true", help="Use WASAPI loopback (Windows)")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    parser.add_argument("--smoke", action="store_true", help="Run a one-shot smoke test and exit with non-zero status if latency too high")
    parser.add_argument("--threshold-ms", type=float, default=400.0, help="Latency threshold for smoke test in ms")

    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return 0

    # Resolve device IDs by index or substring match
    def resolve_device(spec: str | None, kind: str) -> int | None:
        if spec is None:
            return None
        try:
            return int(spec)
        except ValueError:
            # Match substring in device name
            devices = sd.query_devices()
            for idx, dev in enumerate(devices):
                name = str(dev.get("name", ""))
                if spec.lower() in name.lower():
                    print(f"[bench] Using {kind} device: #{idx} {name}")
                    return idx
            print(f"[bench] Warning: could not find {kind} device matching '{spec}', using default")
            return None

    in_dev = resolve_device(args.input_device, "input")
    out_dev = resolve_device(args.output_device, "output")

    repeats = 1 if args.smoke else args.repeats

    result = run_bench(
        repeats=repeats,
        fs=args.fs,
        freq=args.freq,
        duration_s=args.duration,
        pre_roll_s=args.pre_roll,
        in_device=in_dev,
        out_device=out_dev,
        use_wasapi_loopback=args.use_wasapi_loopback,
    )

    if not result.latencies_ms:
        print("[bench] No successful measurements")
        return 2

    print(f"[bench] Mean latency: {result.mean_ms:.1f} ms  (std: {result.std_ms:.1f} ms)")

    if args.smoke:
        ok = result.mean_ms <= args.threshold_ms
        print(f"[bench] Smoke test threshold: {args.threshold_ms:.1f} ms -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
