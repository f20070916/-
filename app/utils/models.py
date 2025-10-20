import os
import sys
import json
import time
import hashlib
import shutil
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

# Public API of this module:
# - get_models_dir() -> Path
# - is_offline_mode() -> bool
# - load_config() / save_config(cfg)
# - ensure_required_models_available(...)
# - first_run_workflow(...)
# - list_installed_models() -> Dict[str, Dict]
# - verify_model(model_id: str) -> bool
# - check_for_model_updates(...)
# - purge_old_model_versions(...)
# - download_model(...)
#
# Storage layout (documented here and in docs/models.md):
#   base_dir = <LOCALAPPDATA or platform data dir>/ja-translator
#   models_dir = base_dir / "models"
#   per model: models/<model_id>/<version>/* (model files)
#   config: base_dir / "config.json"
#   manifest cache: base_dir / "manifest.json"
#
# Offline mode is toggled by config["offline_mode"] or env JA_TRANSLATOR_OFFLINE=1
# Auto update toggled by config["auto_update"]

APP_NAME = "ja-translator"
ENV_MODELS_DIR = "JA_TRANSLATOR_MODELS_DIR"
ENV_BASE_DIR = "JA_TRANSLATOR_BASE_DIR"
ENV_OFFLINE = "JA_TRANSLATOR_OFFLINE"
DEFAULT_REMOTE_MANIFEST_URL = (
    "https://raw.githubusercontent.com/your-org/ja-translator-models/main/manifest.json"
)


@dataclass
class ModelSource:
    kind: str  # "huggingface" | "archive"
    # For kind == "huggingface"
    repo_id: Optional[str] = None
    revision: Optional[str] = None
    subfolder: Optional[str] = None
    allow_patterns: Optional[List[str]] = None

    # For kind == "archive"
    url: Optional[str] = None
    sha256: Optional[str] = None


@dataclass
class ModelSpec:
    id: str
    display_name: str
    family: str  # "whisper" | "marian"
    version: str
    # Expected total size in bytes (used for preflight disk-space check)
    size_bytes: Optional[int] = None
    sources: List[ModelSource] = field(default_factory=list)
    # Optional map of relative file path -> sha256 for verification
    file_hashes: Optional[Dict[str, str]] = None


class ModelError(Exception):
    pass


class OfflineError(ModelError):
    pass


def _is_windows() -> bool:
    return os.name == "nt"


def _get_windows_local_appdata() -> Path:
    local = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA")
    if local:
        return Path(local)
    # Fallback best-effort
    return Path.home() / "AppData" / "Local"


def get_base_dir() -> Path:
    # Allow explicit override first
    base_override = os.getenv(ENV_BASE_DIR)
    if base_override:
        return Path(base_override).expanduser()

    if _is_windows():
        return _get_windows_local_appdata() / APP_NAME

    # Non-Windows: follow XDG if set; otherwise ~/.local/share
    xdg = os.getenv("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / APP_NAME
    return Path.home() / ".local" / "share" / APP_NAME


def get_models_dir() -> Path:
    # Allow explicit override for models dir
    override = os.getenv(ENV_MODELS_DIR)
    if override:
        return Path(override).expanduser()
    return get_base_dir() / "models"


def get_config_path() -> Path:
    return get_base_dir() / "config.json"


def _ensure_dirs() -> None:
    get_models_dir().mkdir(parents=True, exist_ok=True)
    get_config_path().parent.mkdir(parents=True, exist_ok=True)


def load_config() -> Dict:
    _ensure_dirs()
    cfg_path = get_config_path()
    if not cfg_path.exists():
        cfg = {
            "version": 1,
            "offline_mode": False,
            "auto_update": True,
            "preferred_whisper_size": "small",  # tiny|base|small|medium|large-v2|large-v3
            "installed_models": {},
            "last_manifest_check": 0,
            "remote_manifest_url": DEFAULT_REMOTE_MANIFEST_URL,
        }
        save_config(cfg)
        return cfg
    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        # If config is corrupted, back it up and regenerate
        backup = cfg_path.with_name("config.json.broken")
        try:
            cfg_path.replace(backup)
        except Exception:
            pass
        return load_config()


def save_config(cfg: Dict) -> None:
    _ensure_dirs()
    cfg_path = get_config_path()
    tmp = cfg_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    tmp.replace(cfg_path)


def is_offline_mode() -> bool:
    cfg = load_config()
    if str(os.getenv(ENV_OFFLINE, "")).strip() in {"1", "true", "True"}:
        return True
    return bool(cfg.get("offline_mode", False))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_dir(file_hashes: Dict[str, str], root: Path) -> bool:
    for rel, expected in file_hashes.items():
        p = root / rel
        if not p.exists() or not p.is_file():
            return False
        if expected and len(expected) == 64:
            if _sha256_file(p) != expected:
                return False
    return True


def _has_internet(timeout: float = 2.0) -> bool:
    try:
        socket.setdefaulttimeout(timeout)
        # A DNS query to a common host is enough to confirm connectivity
        socket.gethostbyname("huggingface.co")
        return True
    except Exception:
        return False


def _model_root(model_id: str, version: str) -> Path:
    return get_models_dir() / model_id / version


def list_installed_models() -> Dict[str, Dict]:
    cfg = load_config()
    return cfg.get("installed_models", {})


def is_model_installed(model_id: str, version: Optional[str] = None) -> bool:
    cfg = load_config()
    meta = cfg.get("installed_models", {}).get(model_id)
    if not meta:
        return False
    if version and meta.get("version") != version:
        return False
    path = meta.get("path")
    return path and Path(path).exists()


def register_installed(model: ModelSpec, path: Path) -> None:
    cfg = load_config()
    cfg.setdefault("installed_models", {})[model.id] = {
        "id": model.id,
        "version": model.version,
        "path": str(path),
        "installed_at": int(time.time()),
        "display_name": model.display_name,
        "family": model.family,
    }
    save_config(cfg)


def verify_model(model_id: str) -> bool:
    cfg = load_config()
    meta = cfg.get("installed_models", {}).get(model_id)
    if not meta:
        return False
    path = Path(meta.get("path", ""))
    if not path.exists():
        return False
    # In absence of stored hashes we only check for presence
    # If a manifest with hashes exists under the model root, use it
    manifest = path / "hashes.json"
    if manifest.exists():
        try:
            with manifest.open("r", encoding="utf-8") as f:
                hashes = json.load(f)
            return _verify_dir(hashes, path)
        except Exception:
            return False
    return True


def _preflight_disk_space(needed_bytes: Optional[int], where: Path) -> None:
    if not needed_bytes:
        return
    try:
        usage = shutil.disk_usage(where)
        # Require at least needed + 200MB buffer
        buffer = 200 * 1024 * 1024
        if usage.free < needed_bytes + buffer:
            raise ModelError(
                f"Insufficient disk space: need ~{(needed_bytes + buffer) // (1024*1024)} MB, "
                f"but only {(usage.free) // (1024*1024)} MB available at {where}"
            )
    except FileNotFoundError:
        # Parent dir might not exist yet; ensure and re-check
        where.mkdir(parents=True, exist_ok=True)
        _preflight_disk_space(needed_bytes, where)


def _download_with_urllib(url: str, dest: Path, report: Optional[Callable[[int, Optional[int]], None]] = None) -> None:
    import urllib.request

    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        total = r.length if hasattr(r, "length") else None
        downloaded = 0
        block = 1024 * 1024
        while True:
            chunk = r.read(block)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if report:
                report(downloaded, total)
    tmp.replace(dest)


def _snapshot_download_hf(repo_id: str, revision: Optional[str], local_dir: Path, allow_patterns: Optional[List[str]] = None, subfolder: Optional[str] = None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        raise ModelError(
            "huggingface_hub is required to download from Hugging Face. "
            "Install it with: pip install huggingface_hub"
        ) from e

    # huggingface_hub will create the directory
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        local_dir_use_symlinks=False,
        repo_type="model",
        ignore_patterns=None,
        token=None,
        subfolder=subfolder,
    )


def download_model(model: ModelSpec, force: bool = False, verify: bool = True, progress: Optional[Callable[[str, int, Optional[int]], None]] = None) -> Path:
    if is_offline_mode():
        raise OfflineError("Offline mode is enabled; cannot download models.")

    root = _model_root(model.id, model.version)
    if root.exists() and root.is_dir() and not force:
        if not verify or verify_model(model.id):
            return root

    _preflight_disk_space(model.size_bytes, get_models_dir())

    # Clean and recreate
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    # Try available sources in order
    last_err: Optional[Exception] = None
    for src in model.sources:
        try:
            if src.kind == "huggingface":
                _snapshot_download_hf(
                    repo_id=src.repo_id or "",
                    revision=src.revision,
                    local_dir=root,
                    allow_patterns=src.allow_patterns,
                    subfolder=src.subfolder,
                )
            elif src.kind == "archive":
                if not src.url:
                    raise ModelError("Archive source missing url")
                # Derive archive file name
                archive_path = root / "archive.tmp"
                def _rep(done: int, total: Optional[int]) -> None:
                    if progress:
                        progress("downloading", done, total)
                _download_with_urllib(src.url, archive_path, _rep)
                if src.sha256:
                    got = _sha256_file(archive_path)
                    if got != src.sha256:
                        raise ModelError(
                            f"Checksum mismatch for {archive_path.name}: expected {src.sha256}, got {got}"
                        )
                # Extract
                shutil.unpack_archive(str(archive_path), str(root))
                archive_path.unlink(missing_ok=True)
            else:
                raise ModelError(f"Unknown source kind: {src.kind}")
            # If we got here, download succeeded; optionally verify
            if verify and model.file_hashes:
                if not _verify_dir(model.file_hashes, root):
                    raise ModelError("Downloaded files failed checksum verification")
            register_installed(model, root)
            return root
        except Exception as e:
            last_err = e
            continue

    if last_err:
        raise last_err
    raise ModelError("Failed to download model: unknown error")


def verify_or_download(model: ModelSpec, force: bool = False, verify: bool = True) -> Path:
    if is_model_installed(model.id, model.version):
        if verify:
            ok = verify_model(model.id)
            if ok:
                return _model_root(model.id, model.version)
        else:
            return _model_root(model.id, model.version)
    return download_model(model, force=force, verify=verify)


def _default_model_specs(preferred_whisper_size: str) -> List[ModelSpec]:
    # Note: The actual repositories are provided as examples. Adjust as needed.
    whisper_repo = f"guillaumekln/faster-whisper-{preferred_whisper_size}"
    whisper = ModelSpec(
        id=f"whisper-{preferred_whisper_size}-ct2",
        display_name=f"Faster-Whisper {preferred_whisper_size} (CT2)",
        family="whisper",
        version="1.0",
        size_bytes={
            "tiny": 76 * 1024 * 1024,
            "base": 142 * 1024 * 1024,
            "small": 466 * 1024 * 1024,
            "medium": 1460 * 1024 * 1024,
            "large-v2": 2900 * 1024 * 1024,
            "large-v3": 3200 * 1024 * 1024,
        }.get(preferred_whisper_size, 466 * 1024 * 1024),
        sources=[
            ModelSource(
                kind="huggingface",
                repo_id=whisper_repo,
                revision=None,
                subfolder=None,
                allow_patterns=None,
            )
        ],
    )

    # Marian MT (CTranslate2) repositories are indicative; adjust as needed.
    en_ja = ModelSpec(
        id="marian-en-ja-ct2",
        display_name="Marian MT en->ja (CT2)",
        family="marian",
        version="1.0",
        size_bytes=320 * 1024 * 1024,
        sources=[
            ModelSource(kind="huggingface", repo_id="Helsinki-NLP/opus-mt-en-ja-ct2"),
        ],
    )
    ja_en = ModelSpec(
        id="marian-ja-en-ct2",
        display_name="Marian MT ja->en (CT2)",
        family="marian",
        version="1.0",
        size_bytes=320 * 1024 * 1024,
        sources=[
            ModelSource(kind="huggingface", repo_id="Helsinki-NLP/opus-mt-ja-en-ct2"),
        ],
    )
    return [whisper, en_ja, ja_en]


def required_models() -> List[ModelSpec]:
    cfg = load_config()
    size = cfg.get("preferred_whisper_size", "small")
    return _default_model_specs(size)


def ensure_required_models_available(
    *,
    force: bool = False,
    verify: bool = True,
    prompt_callback: Optional[Callable[[List[ModelSpec]], bool]] = None,
    non_interactive: bool = False,
) -> Dict[str, Path]:
    models = required_models()
    missing = [m for m in models if not is_model_installed(m.id, m.version)]
    if not missing:
        return {m.id: _model_root(m.id, m.version) for m in models}

    if is_offline_mode():
        raise OfflineError(
            "Required models are missing and offline mode is enabled. Disable offline mode or preinstall models."
        )

    if prompt_callback and not non_interactive:
        proceed = prompt_callback(missing)
        if not proceed:
            raise ModelError("User declined model download.")

    if not _has_internet():
        raise ModelError("No internet connectivity detected to download models.")

    results: Dict[str, Path] = {}
    for m in models:
        p = verify_or_download(m, force=force, verify=verify)
        results[m.id] = p
    return results


def check_for_model_updates(manifest_url: Optional[str] = None, timeout: float = 3.0) -> Tuple[List[ModelSpec], Dict[str, Dict]]:
    cfg = load_config()
    if not cfg.get("auto_update", True):
        return ([], list_installed_models())
    if is_offline_mode():
        return ([], list_installed_models())

    url = manifest_url or cfg.get("remote_manifest_url") or DEFAULT_REMOTE_MANIFEST_URL
    try:
        import urllib.request

        with urllib.request.urlopen(url, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception:
        return ([], list_installed_models())

    # Manifest format (example): [{id, family, version, sources, size_bytes}]
    specs: List[ModelSpec] = []
    for item in data:
        sources = []
        for s in item.get("sources", []):
            sources.append(
                ModelSource(
                    kind=s.get("kind"),
                    repo_id=s.get("repo_id"),
                    revision=s.get("revision"),
                    subfolder=s.get("subfolder"),
                    allow_patterns=s.get("allow_patterns"),
                    url=s.get("url"),
                    sha256=s.get("sha256"),
                )
            )
        specs.append(
            ModelSpec(
                id=item["id"],
                display_name=item.get("display_name", item["id"]),
                family=item.get("family", "unknown"),
                version=item.get("version", "1.0"),
                size_bytes=item.get("size_bytes"),
                sources=sources,
                file_hashes=item.get("file_hashes"),
            )
        )

    installed = list_installed_models()
    updates: List[ModelSpec] = []
    for spec in specs:
        meta = installed.get(spec.id)
        if not meta or meta.get("version") != spec.version:
            updates.append(spec)

    cfg["last_manifest_check"] = int(time.time())
    save_config(cfg)
    return (updates, installed)


def purge_old_model_versions(model_id: Optional[str] = None, keep_latest: bool = True) -> List[Path]:
    models_dir = get_models_dir()
    removed: List[Path] = []
    if not models_dir.exists():
        return removed

    def _versions(p: Path) -> List[Tuple[str, Path]]:
        items = []
        if not p.exists():
            return items
        for child in p.iterdir():
            if child.is_dir():
                items.append((child.name, child))
        # Sort semantic-ish (string fallback)
        items.sort(key=lambda x: x[0])
        return items

    if model_id:
        base = models_dir / model_id
        vers = _versions(base)
        if keep_latest and vers:
            vers = vers[:-1]
        for _, vp in vers:
            shutil.rmtree(vp, ignore_errors=True)
            removed.append(vp)
    else:
        for mid in models_dir.iterdir() if models_dir.exists() else []:
            if not mid.is_dir():
                continue
            vers = _versions(mid)
            if keep_latest and vers:
                vers = vers[:-1]
            for _, vp in vers:
                shutil.rmtree(vp, ignore_errors=True)
                removed.append(vp)
    return removed


def first_run_workflow(
    prompt: Optional[Callable[[List[ModelSpec]], bool]] = None,
    *,
    non_interactive: bool = False,
) -> Dict[str, Path]:
    """
    First-run workflow to ensure models are present.

    If models are missing, this function will:
      - If offline: raise OfflineError with guidance.
      - If a prompt callback is provided and not non_interactive: call it with the missing
        ModelSpec list and proceed only if it returns True (user accepted via UI/system tray).
      - Otherwise, proceed to download automatically if online.

    The prompt callback is intended for UI integration (e.g., a system tray balloon or dialog).
    It should return True if the user accepted the download, False otherwise.
    """
    try:
        return ensure_required_models_available(
            prompt_callback=prompt,
            non_interactive=non_interactive,
        )
    except OfflineError as e:
        raise
    except Exception as e:
        raise
