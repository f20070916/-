#!/usr/bin/env python3
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# Ensure local 'src' is on sys.path for direct invocation
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from audioproc.audio_util import generate_sine_wave, write_wav_mono
from audioproc.core import process_wav


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Benchmark end-to-end latency and realtime factor.")
    p.add_argument("--duration", type=float, default=10.0, help="Tone duration (s)")
    p.add_argument("--sample-rate", type=int, default=48000, help="Sample rate")
    p.add_argument("--frame-size", type=int, default=512, help="Frame size in samples")
    p.add_argument("--latency-threshold-ms", type=float, default=50.0, help="Latency threshold for PASS")
    p.add_argument("--rt-threshold", type=float, default=1.0, help="Real-time factor threshold for PASS")
    p.add_argument("--simulate-work-ms", type=float, default=0.0, help="Sleep per frame to simulate compute load (ms)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="bench_")
    inp = os.path.join(tmp, "input.wav")
    out = os.path.join(tmp, "output.wav")

    tone = generate_sine_wave(args.sample_rate, args.duration, freq_hz=1000.0)
    write_wav_mono(inp, tone, args.sample_rate)

    metrics = process_wav(
        inp,
        out,
        sample_rate=args.sample_rate,
        frame_size=args.frame_size,
        simulate_work_ms=args.simulate_work_ms,
    )

    result = metrics.to_dict()  # type: ignore[attr-defined]
    ok = (result["rt_factor"] <= args.rt_threshold) and (result["e2e_latency_ms"] <= args.latency_threshold_ms)

    print(json.dumps({
        "metrics": result,
        "pass": ok,
        "thresholds": {
            "rt_factor": args.rt_threshold,
            "latency_ms": args.latency_threshold_ms,
        }
    }, indent=2))

    # Return non-zero if failing so CI can catch
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main(sys.argv[1:])
