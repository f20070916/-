Project packaging, benchmarking, and QA assets

This repository provides assets to package a Windows executable with PyInstaller, measure audio end-to-end latency using a sample beep, and validate a packaged build with an automated smoke test.

Contents
- build/pyinstaller.spec: Generic PyInstaller spec that bundles data files and common GPU runtime dependencies (CUDA/cuDNN) when available.
- build/build_win.py: Cross-platform Python script that invokes PyInstaller on Windows to produce a bundle.
- build/build_win.ps1: PowerShell convenience wrapper around PyInstaller.
- tools/bench.py: Audio loopback benchmarking tool using a generated sample beep to measure end-to-end latency.
- tools/win/smoke-test.ps1: Smoke-test script for use on a Windows VM to validate the packaged app and optionally run the audio bench.

Prerequisites
- Windows 10/11 for building Windows bundles
- Python 3.8+ (3.10+ recommended)
- pip install pyinstaller
- For audio benchmarking: pip install numpy sounddevice
- Optional GPU packaging: If you use frameworks like PyTorch with CUDA, ensure the framework is installed with CUDA support and CUDA_PATH is set. The spec attempts to collect torch DLLs and CUDA runtime DLLs automatically.

Directory structure
- assets/ (optional): Place any non-code resources here. The spec will include this directory if it exists.
- src/ (your application code): The default entry script is src/main.py, but this can be overridden in the build command.

Build instructions (Windows)
1) Prepare environment
   - Install Python and pip
   - Optional: Install your app dependencies into the environment you will build with
   - Install PyInstaller if not already present: pip install pyinstaller

2) Build using the provided script
   - Minimal example:
     python build/build_win.py --entry src/main.py --name MyApp

   - With icon and hidden imports:
     python build/build_win.py --entry src/main.py --name MyApp --icon app.ico --hidden-imports numpy,scipy

   - Direct PyInstaller invocation:
     $env:APP_NAME = "MyApp"
     $env:ENTRY_SCRIPT = "src/main.py"
     pyinstaller --noconfirm --clean --dist build/dist --workpath build/work --specpath build build/pyinstaller.spec

3) Output
   - The Windows bundle will be placed under build/dist/<AppName>

Bundling data files
- If an assets/ directory exists at the project root, it will be included under assets/ in the built bundle.
- You can also bundle data files from installed packages by setting EXTRA_DATA_PACKAGES as a comma-separated list of package names:
  Example: set EXTRA_DATA_PACKAGES=somepkg,anotherpkg

Bundling GPU runtime dependencies
- The spec attempts to include GPU runtime DLLs via two mechanisms:
  - collect_dynamic_libs("torch") if torch is installed (pulls in related CUDA/cuDNN DLLs in many cases)
  - Explicitly globs for common CUDA DLLs in %CUDA_PATH%\bin (or CUDA_PATH_Vxx_x)
- Ensure CUDA_PATH is set (e.g., C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x) when building.

Audio benchmarking
- tools/bench.py plays a generated sample beep and records the loopback to measure end-to-end latency.
- Requirements: pip install numpy sounddevice
- Examples:
  - python tools/bench.py
  - python tools/bench.py --repeats 5 --fs 48000 --use-wasapi-loopback
  - python tools/bench.py --list-devices
- On Windows, you can use WASAPI loopback with --use-wasapi-loopback to capture system audio without external cabling. Otherwise, enable a loopback recording device (e.g., "Stereo Mix") or use a virtual audio cable.

Automated smoke test (Windows VM)
- The smoke test script validates that a packaged app launches successfully and (optionally) that audio loopback latency stays within a threshold using the bench tool.
- Usage:
  - Basic run (will try to locate an .exe under build/dist):
    powershell -ExecutionPolicy Bypass -File tools/win/smoke-test.ps1

  - Specify the executable and run bench with a threshold:
    powershell -ExecutionPolicy Bypass -File tools/win/smoke-test.ps1 -ExecutablePath build/dist/MyApp/MyApp.exe -RunBench -BenchThresholdMs 400

Acceptance checklist
- Packaging
  - PyInstaller build completes without errors on a Windows machine
  - Dist folder contains a runnable .exe bundle
  - Any required data files (assets/) are present in the final bundle
  - If using GPU-accelerated frameworks, CUDA/cuDNN DLLs are present in the bundle
- Benchmarking
  - tools/bench.py runs and reports an average latency
  - On a standard Windows VM with WASAPI loopback, smoke mode passes with threshold <= 400 ms
- QA/Smoke test
  - tools/win/smoke-test.ps1 successfully launches the packaged app
  - Optional: smoke test runs bench and passes the latency threshold

Notes
- This repository does not include the application code to be packaged. Point ENTRY_SCRIPT to your app's entry point (e.g., src/main.py) when building.
- Avoid checking build artifacts into version control; a .gitignore is provided to exclude common outputs.
