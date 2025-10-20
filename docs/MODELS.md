ja-translator model storage, downloads, and disk-space handling

Overview
- Required models: Whisper (CTranslate2 format via faster-whisper) for speech recognition and Marian MT (CTranslate2) for en<->ja translation.
- Models are stored under a per-user data directory:
  - Windows: %LOCALAPPDATA%/ja-translator/models
  - Linux: ~/.local/share/ja-translator/models (or $XDG_DATA_HOME/ja-translator/models)
  - macOS: ~/Library/Application Support/ja-translator/models
- Each model is stored in its own directory: models/<model_id>/<version>/
- Configuration is saved at: <base_dir>/config.json

First-run workflow
- On first launch, the application can import app.utils.models and call first_run_workflow.
- If models are missing and offline mode is disabled, a UI/system tray prompt should ask to download the required models.
- The prompt callback should return True to proceed with downloads or False to cancel.
- The CLI tool tools/download_models.py provides a non-UI flow for first-run and maintenance.

Offline mode
- Offline mode can be enabled via config.json (offline_mode=true) or environment variable JA_TRANSLATOR_OFFLINE=1.
- When offline, the application will not download models and will error if required models are missing.
- Pre-install models using the download script on a machine with internet access.

Auto updates and manifest
- When auto_update=true, the utility can check a remote manifest (DEFAULT_REMOTE_MANIFEST_URL) to determine if newer model versions are available.
- When newer versions are found, the application can prompt the user to update.

Checksum verification
- When available, per-file or archive SHA-256 hashes are verified after download.
- If hashes are not available from the source (e.g., Hugging Face snapshot download), presence checks are performed.

Handling limited disk space
- Before download, the utility estimates total model size and verifies there is enough free space plus a safety buffer (~200MB).
- If there is insufficient space:
  - The user is notified to free disk space or switch to a smaller Whisper model size (e.g., tiny/base/small).
  - Old model versions can be removed using purge_old_model_versions().

Changing Whisper size
- Use the CLI: python tools/download_models.py --whisper-size small
- Or edit config.json: preferred_whisper_size: tiny|base|small|medium|large-v2|large-v3

CLI reference
- List installed: python tools/download_models.py --list
- Verify only:    python tools/download_models.py --verify-only
- Download all:   python tools/download_models.py --all
- Force re-dl:    python tools/download_models.py --all --force
- Offline run:    python tools/download_models.py --offline --verify-only

Programmatic API (app.utils.models)
- get_models_dir() -> Path
- is_offline_mode() -> bool
- ensure_required_models_available(prompt_callback=None, non_interactive=False)
- first_run_workflow(prompt=None)
- list_installed_models() -> Dict[str, Dict]
- verify_model(model_id) -> bool
- check_for_model_updates(manifest_url=None)
- purge_old_model_versions(model_id=None, keep_latest=True)
- download_model(ModelSpec)

Notes
- The provided Hugging Face repository IDs are examples. Adjust to your chosen models/providers or a private mirror.
- For enterprise environments, set JA_TRANSLATOR_MODELS_DIR to redirect model storage to a controlled location.
