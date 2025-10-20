import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .audio_util import generate_sine_wave, write_wav_mono
from .core import dump_metrics, process_wav


def parse_args(argv):
    p = argparse.ArgumentParser(description="Audio processing CLI: processes WAV in streaming frames and reports metrics.")
    p.add_argument("--input", "-i", type=str, help="Path to input WAV. If omitted, a sample tone will be generated.")
    p.add_argument("--output", "-o", type=str, default="out.wav", help="Path to output WAV.")
    p.add_argument("--metrics", type=str, default=None, help="Optional path to write metrics JSON.")
    p.add_argument("--sample-rate", type=int, default=48000, help="Target sample rate.")
    p.add_argument("--frame-size", type=int, default=512, help="Frame size in samples.")
    p.add_argument("--duration", type=float, default=3.0, help="Duration (s) when generating a sample tone.")
    p.add_argument("--simulate-work-ms", type=float, default=0.0, help="Sleep per frame to simulate compute load (ms).")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)

    input_path = args.input
    if not input_path:
        # generate sample tone
        tone = generate_sine_wave(args.sample_rate, args.duration, freq_hz=1000.0)
        tmp_dir = tempfile.mkdtemp(prefix="audioproc_")
        input_path = os.path.join(tmp_dir, "sample.wav")
        write_wav_mono(input_path, tone, args.sample_rate)

    metrics = process_wav(
        input_path,
        args.output,
        sample_rate=args.sample_rate,
        frame_size=args.frame_size,
        simulate_work_ms=args.simulate_work_ms,
    )

    # dump metrics
    dump_metrics(metrics, args.metrics)

    print(json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
