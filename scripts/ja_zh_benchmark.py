#!/usr/bin/env python3
"""
Simple benchmark and validation script for the MarianMT ja→zh CTranslate2 translator.

Usage:
    python scripts/ja_zh_benchmark.py --quality balanced --device cuda --total 256 --batch-sizes 1 4 8 16

This script will:
  - Initialize the translator (downloading/converting the model as needed)
  - Run a small warmup
  - Benchmark throughput across batch sizes
  - Perform a few validation translations printed to stdout
"""
from __future__ import annotations

import argparse
import time

from app.mt.ct2_marian import MarianCT2Translator


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MarianMT (ja→zh) with CTranslate2")
    parser.add_argument("--quality", default="balanced", choices=["fast", "balanced", "best"])
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", None])
    parser.add_argument("--n-best", type=int, default=1)
    parser.add_argument("--total", type=int, default=128, help="Total samples for each batch size")
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 4, 8, 16])

    args = parser.parse_args()
    t0 = time.perf_counter()
    translator = MarianCT2Translator(quality=args.quality, device=args.device, n_best=args.n_best)
    translator.warmup()
    init_dt = time.perf_counter() - t0

    print(f"Initialized in {init_dt:.2f}s | device={translator.device} quality={args.quality}")

    print("Batch size -> samples/sec")
    results = translator.benchmark(batch_sizes=args.batch_sizes, total_samples=args.total)
    for bs, sps in results:
        print(f"{bs:>3d} -> {sps:8.2f}")

    print("\nValidation samples:")
    ja_samples = [
        "今日はいい天気ですね。",
        "会議は午後3時に始まります。",
        "明日、出張です。よろしくお願いします。",
    ]
    zh = translator.translate(ja_samples, n_best=1)
    for j, z in zip(ja_samples, zh):  # type: ignore
        print(f"JA: {j}\nZH: {z}\n")


if __name__ == "__main__":
    main()
