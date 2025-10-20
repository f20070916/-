Project assets: Packaging, benchmarking, and QA

This repository provides the packaging assets, benchmarking utilities, and QA smoke tests to build and validate a Windows executable bundle for a Python audio processing CLI.

Overview
- Packaging: PyInstaller spec and build script to produce a Windows executable bundle, including data files and optional GPU runtime dependencies (if present on the build machine).
- Benchmark: tools/bench.py generates sample audio and measures end-to-end latency and real-time performance of the processing pipeline.
- QA Smoke Test: tools/smoke_test_win.py plays a sample tone and records the Windows WASAPI loopback to validate basic audio I/O and runs the packaged app against the captured audio.

Repository layout
- src/audioproc: Minimal audio processing code and CLI entry point.
- build/pyinstaller.spec: PyInstaller spec used to build the Windows bundle.
- build/build_win.ps1, build/build_win.bat: Convenience scripts to build on Windows.
- tools/bench.py: Benchmark utility.
- tools/smoke_test_win.py: Automated smoke-test for Windows with loopback capture.
- requirements.txt: Python dependencies for development and testing.

Prerequisites
- Windows 10/11 with Python 3.9+ (64-bit recommended)
- Optional: NVIDIA CUDA runtime installed (for bundling GPU DLLs if your app uses CUDA/Torch). The build script/spec will attempt to include CUDA DLLs if detected via CUDA_PATH or CUDA_PATH_V* environment variables.

Install dependencies
# in a PowerShell terminal
python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

Build the Windows executable
Option A: Using the PowerShell script
- .\build\build_win.ps1

Option B: Manual PyInstaller command
- pip install pyinstaller
- pyinstaller --clean -y build/pyinstaller.spec

Artifacts will be placed under dist/audioproc/audioproc.exe.

GPU runtime dependencies
If the build machine has CUDA installed, the PyInstaller spec will attempt to collect common CUDA DLLs from:
- %CUDA_PATH%/bin
- %CUDA_PATH_Vxx_x%/bin

Collected binaries include patterns like: cudart64_*.dll, cublas64_*.dll, cublasLt64_*.dll, cudnn*.dll, nvrtc64_*.dll, nvcupti64*.dll.
If these DLLs are not present, they will simply be skipped. The resulting bundle will still build, but GPU functionality will depend on the runtime environment.

Benchmarking
The benchmark tool synthesizes a tone and runs it through the processing pipeline in streaming frames, measuring:
- Mean and p90 per-frame processing time
- Estimated end-to-end latency (frame duration + processing time)
- Real-time factor (total processing time / audio duration)

Run:
- python tools/bench.py --duration 10 --sample-rate 48000 --frame-size 512

Acceptance (default settings):
- Real-time factor <= 1.0
- Estimated end-to-end latency <= 50 ms

Smoke test on Windows
The smoke test validates packaged app execution and basic audio I/O via WASAPI loopback.
It will:
1) Generate a short tone
2) Play it to the default output device while recording WASAPI loopback
3) Run the packaged app (dist/audioproc/audioproc.exe) on the recorded audio
4) Check that the recording contains the expected signal and the app reports acceptable performance

Run:
- python tools/smoke_test_win.py

By default, the script will look for the packaged exe at dist/audioproc/audioproc.exe. If not found, it will fallback to invoking the module with Python: python -m audioproc.cli

CLI usage
The CLI processes a WAV file in streaming frames and emits per-run metrics:
- python -m audioproc.cli -i input.wav -o output.wav --sample-rate 48000 --frame-size 512 --metrics metrics.json

It prints a JSON metrics summary to stdout and optionally writes it to the path given via --metrics.

Acceptance checklist
- [ ] Build succeeds on a clean Windows machine using build/pyinstaller.spec
- [ ] dist/audioproc/audioproc.exe runs and prints metrics for a simple input WAV
- [ ] tools/bench.py passes with rt_factor <= 1.0 and latency <= 50 ms using defaults (48 kHz, frame size 512)
- [ ] tools/smoke_test_win.py completes without errors on a Windows VM and reports PASS
- [ ] GPU runtime DLLs are included when CUDA is present (verify DLLs exist under dist/audioproc/)

Notes
- This repository ships only the packaging and test assets plus a minimal reference audio-processing CLI. Integrate your own processing logic in src/audioproc/core.py as needed.
