#!/usr/bin/env python3
"""
Download required models (Whisper + Marian CT2), verify, and store them under
%LOCALAPPDATA%/ja-translator/models on Windows, or platform data dir on other OSes.

This script is intended for first-run setup and maintenance. It can:
- Download all required models
- Verify model checksums
- Re-download (force) specific models
- Respect offline mode configuration

Examples:
  python tools/download_models.py --all
  python tools/download_models.py --whisper-size small
  python tools/download_models.py --verify-only
  python tools/download_models.py --list
"""
import argparse
import os
import sys
from pathlib import Path

# Ensure we can import app.* when running from repo
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.utils.models import (
    ensure_required_models_available,
    get_models_dir,
    is_offline_mode,
    list_installed_models,
    load_config,
    save_config,
    verify_model,
    required_models,
    verify_or_download,
    ModelError,
    OfflineError,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ja-translator model manager")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--all", action="store_true", help="Download/verify all required models")
    g.add_argument("--list", action="store_true", help="List installed models and exit")
    p.add_argument("--verify-only", action="store_true", help="Only verify existing models")
    p.add_argument("--force", action="store_true", help="Force re-download of models")
    p.add_argument("--whisper-size", choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"], help="Preferred Whisper model size")
    p.add_argument("--offline", action="store_true", help="Run in offline mode (overrides config for this run)")
    p.add_argument("--non-interactive", action="store_true", help="Do not prompt, fail if models missing and offline")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.whisper_size:
        cfg = load_config()
        cfg["preferred_whisper_size"] = args.whisper_size
        save_config(cfg)

    if args.list:
        print("Models directory:", get_models_dir())
        inst = list_installed_models()
        if not inst:
            print("No models installed.")
        else:
            for mid, meta in inst.items():
                print(f"- {mid} v{meta.get('version')} -> {meta.get('path')}")
        return 0

    if args.offline:
        os.environ["JA_TRANSLATOR_OFFLINE"] = "1"

    if args.verify_only:
        ok_all = True
        for spec in required_models():
            ok = verify_model(spec.id)
            print(f"{spec.id}: {'OK' if ok else 'MISSING/CORRUPT'}")
            ok_all = ok_all and ok
        return 0 if ok_all else 2

    try:
        if args.all:
            # Download/verify all required models
            if is_offline_mode():
                print("Offline mode is enabled.")
            results = {}
            for spec in required_models():
                if is_offline_mode() and not args.force:
                    if verify_model(spec.id):
                        print(f"{spec.id}: present (offline mode)")
                        continue
                    else:
                        print(f"{spec.id}: missing and offline; cannot download")
                        return 3
                path = verify_or_download(spec, force=args.force, verify=True)
                results[spec.id] = path
                print(f"{spec.id}: installed at {path}")
            return 0
        else:
            # Default behavior: ensure availability
            ensure_required_models_available(non_interactive=args.non_interactive)
            print("All required models are present.")
            return 0
    except OfflineError as e:
        print("Error:", e)
        return 3
    except ModelError as e:
        print("Error:", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
