#!/usr/bin/env python3
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    import sounddevice as sd  # type: ignore
    import soundfile as sf  # type: ignore
except Exception as e:  # pragma: no cover
    print("Required packages not available: sounddevice, soundfile", file=sys.stderr)
    raise

# Ensure local 'src' is on sys.path for direct invocation
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from audioproc.audio_util import generate_sine_wave


def record_loopback_while_playing(tone: np.ndarray, fs: int) -> np.ndarray:
    n_samples = len(tone)
    # WASAPI loopback works only on Windows
    if platform.system().lower() != "windows":
        raise RuntimeError("Loopback capture is intended for Windows (WASAPI)")
    try:
        settings = sd.WasapiSettings(loopback=True)  # type: ignore[attr-defined]
    except Exception as e:  # older sounddevice may not expose WasapiSettings
        raise RuntimeError("sounddevice.WasapiSettings not available. Ensure sounddevice supports WASAPI.") from e

    with sd.InputStream(
        samplerate=fs,
        channels=1,
        dtype="float32",
        latency="low",
        extra_settings=settings,
    ) as stream:
        sd.sleep(100)  # warmup
        sd.play(tone, fs)
        recorded, _ = stream.read(n_samples)
        sd.wait()
    return recorded.reshape(-1)


def snr_db(ref: np.ndarray, y: np.ndarray) -> float:
    # crude alignment using cross-correlation to handle device latency
    ref = ref.astype(np.float32)
    y = y.astype(np.float32)
    if len(y) < len(ref):
        # pad for correlation
        pad = np.zeros(len(ref) - len(y), dtype=y.dtype)
        y = np.concatenate([y, pad], axis=0)
    corr = np.correlate(y, ref, mode="valid")
    idx = int(np.argmax(corr))
    y_aligned = y[idx : idx + len(ref)]
    if len(y_aligned) != len(ref):
        # fallback
        m = min(len(y_aligned), len(ref))
        ref = ref[:m]
        y_aligned = y_aligned[:m]
    noise = y_aligned - ref
    p_sig = float(np.mean(ref ** 2) + 1e-12)
    p_noise = float(np.mean(noise ** 2) + 1e-12)
    return 10.0 * np.log10(p_sig / p_noise)


def run_cli_on_wav(inp: str, out: str, fs: int, frame: int, metrics_path: str) -> dict:
    repo_root = Path(__file__).resolve().parents[1]
    exe = repo_root / "dist" / "audioproc" / "audioproc.exe"
    if exe.exists():
        cmd = [str(exe), "-i", inp, "-o", out, "--sample-rate", str(fs), "--frame-size", str(frame), "--metrics", metrics_path]
    else:
        cmd = [sys.executable, "-m", "audioproc.cli", "-i", inp, "-o", out, "--sample-rate", str(fs), "--frame-size", str(frame), "--metrics", metrics_path]

    print("Running:", " ".join(cmd))
    pc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stdout = pc.stdout
    if pc.returncode != 0:
        print(stdout)
        raise RuntimeError(f"CLI failed with code {pc.returncode}")

    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    # fallback parse from stdout
    try:
        return json.loads(stdout)
    except Exception:
        print(stdout)
        raise


def main():
    fs = 48000
    duration = 3.0
    frame = 512

    if platform.system().lower() != "windows":
        print("This smoke test is intended to be run on Windows.")

    tone = generate_sine_wave(fs, duration, freq_hz=1000.0)

    # Record loopback while playing
    recorded = record_loopback_while_playing(tone, fs)

    # Save both to temp
    tmp = tempfile.mkdtemp(prefix="smoketest_")
    inp = os.path.join(tmp, "loopback.wav")
    out = os.path.join(tmp, "processed.wav")
    metrics_path = os.path.join(tmp, "metrics.json")

    sf.write(inp, recorded, fs, subtype="PCM_16")

    # Sanity check the capture
    peak = float(np.max(np.abs(recorded)))
    if peak < 1e-3:
        print("FAIL: Loopback capture is near silent (peak < 1e-3)")
        sys.exit(3)

    snr = snr_db(tone, recorded[: len(tone)])
    print(f"Loopback SNR estimate: {snr:.1f} dB")

    # Run the CLI/exe on captured audio
    metrics = run_cli_on_wav(inp, out, fs, frame, metrics_path)

    rt_ok = metrics["rt_factor"] <= 1.0
    lat_ok = metrics["e2e_latency_ms"] <= 50.0

    if rt_ok and lat_ok and snr > 5.0:
        print("PASS: smoke test")
        sys.exit(0)

    print("FAIL: smoke test")
    print(json.dumps({
        "metrics": metrics,
        "snr_db": snr,
        "checks": {
            "rt_factor<=1.0": rt_ok,
            "latency<=50ms": lat_ok,
            "snr>5dB": snr > 5.0,
        },
    }, indent=2))
    sys.exit(4)


if __name__ == "__main__":
    main()
