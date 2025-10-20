import sys
import time
from app.audio.wasapi import LoopbackAudioCapture


def main():
    if not (sys.platform.startswith("win32") or sys.platform.startswith("cygwin")):
        print("This diagnostic is intended for Windows only.")
        return

    cap = LoopbackAudioCapture()
    devices = cap.list_loopback_devices()
    print("Discovered loopback-capable devices:")
    for d in devices:
        print(f" - [{d.backend}] {d.name} (id={d.id})")

    levels = []

    def on_chunk(chunk, sr):
        # Compute simple peak for diagnostics
        if not chunk:
            return
        peak = max(abs(x) for x in chunk)
        levels.append(peak)
        print(f"Chunk received: {len(chunk)} frames @ {sr} Hz, peak={peak:.3f}")

    print("Starting capture for ~3 seconds. Play some audio...")
    cap.start(on_chunk)
    time.sleep(3.0)
    cap.stop()

    if levels:
        print(f"Received {len(levels)} chunks. Avg peak: {sum(levels)/len(levels):.3f}")
    else:
        print("No chunks received.")


if __name__ == "__main__":
    main()
