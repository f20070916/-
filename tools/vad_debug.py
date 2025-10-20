#!/usr/bin/env python3
"""
Simple CLI tool to visualize WebRTC VAD decisions and segments.

Usage:
  python tools/vad_debug.py --wav path/to/audio.wav [options]

Notes:
- Input should be PCM WAV. If not 16-bit mono at target rate, it will be converted.
- Supported target sample rates: 8000, 16000, 32000, 48000
- Frame size is fixed at 20 ms as required by the ticket.
"""
from __future__ import annotations

import argparse
import sys
import wave
import audioop
from typing import List

try:
    from app.vad.webrtc_vad import WebRTCVadSegmenter, VadSegment, Frame
except Exception as e:
    print("Failed to import WebRTCVadSegmenter. Ensure the project is on PYTHONPATH and dependencies are installed.")
    raise


def read_wav_as_pcm16_mono(path: str, target_sr: int) -> bytes:
    with wave.open(path, 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        data = wf.readframes(n_frames)

    # Convert to 16-bit if needed
    if sampwidth != 2:
        data = audioop.lin2lin(data, sampwidth, 2)
    # Convert to mono if needed
    if n_channels != 1:
        # Average channels
        if n_channels == 2:
            data = audioop.tomono(data, 2, 0.5, 0.5)
        else:
            # Collapse N channels by averaging; audioop doesn't support >2 directly, so do a simple approach:
            # Convert to mono by averaging adjacent channel pairs iteratively
            # Note: For uncommon channel counts, a better approach would be to decode with numpy
            step = n_channels
            mono = bytearray()
            # Iterate frame by frame
            for i in range(0, len(data), 2 * step):
                # Sum all channels for this sample
                total = 0
                count = 0
                for c in range(step):
                    idx = i + 2 * c
                    if idx + 2 <= len(data):
                        sample = int.from_bytes(data[idx:idx+2], 'little', signed=True)
                        total += sample
                        count += 1
                if count:
                    avg = int(total / count)
                    mono.extend(avg.to_bytes(2, 'little', signed=True))
            data = bytes(mono)
    # Resample if needed
    if framerate != target_sr:
        data, _ = audioop.ratecv(data, 2, 1, framerate, target_sr, None)
    return data


def format_ms(ms: int) -> str:
    s = ms / 1000.0
    return f"{s:0.3f}s"


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="WebRTC VAD segmentation visualizer")
    parser.add_argument("--wav", required=True, help="Path to a WAV file")
    parser.add_argument("--sample-rate", type=int, default=16000, choices=(8000, 16000, 32000, 48000))
    parser.add_argument("--aggr", type=int, default=2, choices=(0, 1, 2, 3), help="VAD aggressiveness 0-3")
    parser.add_argument("--pre", type=int, default=200, help="Pre-speech padding in ms")
    parser.add_argument("--post", type=int, default=400, help="Post-speech padding in ms")
    parser.add_argument("--silence", type=int, default=800, help="Silence timeout in ms")
    parser.add_argument("--min-seg", type=int, default=500, help="Minimum segment duration in ms")
    parser.add_argument("--max-seg", type=int, default=10000, help="Maximum segment duration in ms (soft limit)")
    parser.add_argument("--ascii", action="store_true", help="Print ASCII timeline of VAD decisions")

    args = parser.parse_args(argv)

    pcm = read_wav_as_pcm16_mono(args.wav, args.sample_rate)

    decisions: List[Frame] = []
    segments: List[VadSegment] = []

    seg = WebRTCVadSegmenter(
        sample_rate=args.sample_rate,
        aggressiveness=args.aggr,
        frame_ms=20,
        pre_speech_pad_ms=args.pre,
        post_speech_pad_ms=args.post,
        silence_timeout_ms=args.silence,
        min_segment_ms=args.min_seg,
        max_segment_ms=args.max_seg,
        on_segment=lambda s: segments.append(s),
        on_vad_decision=lambda f: decisions.append(f),
    )

    seg.add_audio(pcm)
    seg.flush()

    print(f"Segments found: {len(segments)}")
    for i, s in enumerate(segments, 1):
        print(f"  {i:02d}: {format_ms(s.start_ms)} -> {format_ms(s.end_ms)}  (dur={format_ms(s.duration_ms)})  bytes={len(s.audio)}")

    if args.ascii and decisions:
        # Build an ASCII timeline: one char per frame
        # Break line roughly every second (50 frames at 20 ms)
        print("\nVAD timeline (█ = speech, · = silence):")
        line = []
        for i, f in enumerate(decisions, 1):
            line.append('█' if f.is_speech else '·')
            if i % 50 == 0:
                # Print second marker label
                sec = (i * 20) / 1000
                print(''.join(line) + f"  ~{sec:.1f}s")
                line = []
        if line:
            print(''.join(line))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
