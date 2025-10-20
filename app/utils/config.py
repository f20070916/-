from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

LOGGER = logging.getLogger(__name__)

APP_NAME = "RealtimeJPZH"


# ----------------------------
# Path helpers
# ----------------------------

def _win_local_app_data() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base)
    # Fallback if env var is missing
    return Path.home() / "AppData" / "Local"


def _mac_cache_root() -> Path:
    return Path.home() / "Library" / "Caches"


def _mac_config_root() -> Path:
    return Path.home() / "Library" / "Application Support"


def _linux_cache_root() -> Path:
    # Respect XDG if set, else fallback to ~/.cache
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))


def _linux_config_root() -> Path:
    # Respect XDG if set, else fallback to ~/.config
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))


def get_cache_dir(app_name: str = APP_NAME) -> Path:
    if sys.platform.startswith("win"):
        return _win_local_app_data() / app_name / "cache"
    if sys.platform == "darwin":
        return _mac_cache_root() / app_name
    # Linux and others
    return _linux_cache_root() / app_name


def get_models_dir(app_name: str = APP_NAME) -> Path:
    # Keep models under cache tree as well to simplify cleanup
    return get_cache_dir(app_name) / "models"


def get_logs_dir(app_name: str = APP_NAME) -> Path:
    return get_cache_dir(app_name) / "logs"


def get_user_config_path(app_name: str = APP_NAME) -> Path:
    if sys.platform.startswith("win"):
        return _win_local_app_data() / app_name / "settings.json"
    if sys.platform == "darwin":
        return _mac_config_root() / app_name / "settings.json"
    # Use a hyphenated directory name on Linux to match documentation
    return _linux_config_root() / "realtime-jp-zh" / "settings.json"


# ----------------------------
# Environment detection
# ----------------------------

def gpu_available() -> bool:
    # Try PyTorch if available
    try:
        import torch  # type: ignore

        if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            return True
    except Exception:
        pass

    # Try CTranslate2 if available
    try:
        import ctranslate2  # type: ignore

        # Newer versions expose get_device_count
        get_count = getattr(ctranslate2, "get_device_count", None)
        if callable(get_count):
            for dev in ("cuda", "gpu"):
                try:
                    count = int(get_count(dev))
                except Exception:
                    count = 0
                if count > 0:
                    return True
    except Exception:
        pass

    # Heuristic environment checks
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_env and cuda_env not in ("", "-1"):
        return True

    if sys.platform.startswith("linux"):
        if Path("/proc/driver/nvidia/version").exists() or Path("/dev/nvidia0").exists():
            return True

    return False


# ----------------------------
# Dataclasses for settings
# ----------------------------


@dataclass
class ASRConfig:
    provider: str = "faster-whisper"
    model: str = "auto"  # resolved during load
    device: str = "auto"  # "cuda" | "cpu"
    compute_type: str = "auto"  # e.g. "float16" or "int8"
    language: str = "ja"
    beam_size: int = 5


@dataclass
class MTConfig:
    provider: str = "ctranslate2"
    model: str = "auto"  # resolved during load
    device: str = "auto"
    beam_size: int = 4


@dataclass
class VADConfig:
    provider: str = "webrtcvad"
    aggressiveness: int = 2  # 0..3


@dataclass
class AudioConfig:
    input_device: str = "default"
    output_device: str = "default"
    sample_rate: int = 16000
    block_size: int = 2048


@dataclass
class UIConfig:
    theme: str = "auto"  # "light" | "dark" | "auto"
    language: str = "zh"


@dataclass
class PathsConfig:
    cache_dir: Path | str = "auto"
    models_dir: Path | str = "auto"
    logs_dir: Path | str = "auto"


@dataclass
class AppConfig:
    asr: ASRConfig = field(default_factory=ASRConfig)
    mt: MTConfig = field(default_factory=MTConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @staticmethod
    def _default_asr_model(device: str) -> str:
        # Favor better model on GPU; keep smaller on CPU for latency
        return "medium" if device == "cuda" else "small"

    @staticmethod
    def _default_asr_compute_type(device: str) -> str:
        # Common recommendations for CTranslate2
        return "float16" if device == "cuda" else "int8"

    @staticmethod
    def _default_mt_model(_: str) -> str:
        # A widely available JP->ZH model (Hugging Face identifier)
        return "Helsinki-NLP/opus-mt-ja-zh"

    @classmethod
    def load(
        cls,
        user_config_path: Optional[Path] = None,
        ensure_sample_if_missing: bool = True,
    ) -> "AppConfig":
        device = "cuda" if gpu_available() else "cpu"

        defaults = cls()
        defaults.asr.device = device
        defaults.asr.model = cls._default_asr_model(device)
        defaults.asr.compute_type = cls._default_asr_compute_type(device)
        defaults.mt.device = device
        defaults.mt.model = cls._default_mt_model(device)

        # Default directories
        cache_dir = get_cache_dir(APP_NAME)
        models_dir = get_models_dir(APP_NAME)
        logs_dir = get_logs_dir(APP_NAME)

        defaults.paths.cache_dir = cache_dir
        defaults.paths.models_dir = models_dir
        defaults.paths.logs_dir = logs_dir

        # Load user overrides
        path = user_config_path or get_user_config_path(APP_NAME)
        data: Dict[str, Any] = {}

        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                LOGGER.warning("Failed to read settings from %s: %s", path, e)
        else:
            if ensure_sample_if_missing:
                # Provide a copyable sample path in logs for convenience
                sample_repo_path = Path(__file__).resolve().parents[2] / "config" / "settings.sample.json"
                LOGGER.info(
                    "User settings not found. You can create one at %s. Sample available at %s",
                    str(path),
                    str(sample_repo_path),
                )

        # Merge dict into defaults
        cfg = defaults
        if data:
            cls._apply_overrides(cfg, data)

        # Resolve any "auto" paths
        cfg.paths.cache_dir = Path(cfg.paths.cache_dir) if cfg.paths.cache_dir != "auto" else cache_dir
        cfg.paths.models_dir = Path(cfg.paths.models_dir) if cfg.paths.models_dir != "auto" else models_dir
        cfg.paths.logs_dir = Path(cfg.paths.logs_dir) if cfg.paths.logs_dir != "auto" else logs_dir

        # Ensure directories exist
        for d in (cfg.paths.cache_dir, cfg.paths.models_dir, cfg.paths.logs_dir):
            try:
                Path(d).mkdir(parents=True, exist_ok=True)
            except Exception as e:
                LOGGER.warning("Failed to create directory %s: %s", d, e)

        return cfg

    @staticmethod
    def _apply_overrides(cfg: "AppConfig", data: Dict[str, Any]) -> None:
        def update_dataclass(dc_obj: Any, values: Dict[str, Any]):
            for k, v in values.items():
                if not hasattr(dc_obj, k):
                    continue
                cur = getattr(dc_obj, k)
                if isinstance(cur, (ASRConfig, MTConfig, VADConfig, AudioConfig, UIConfig, PathsConfig)) and isinstance(v, dict):
                    update_dataclass(cur, v)
                else:
                    setattr(dc_obj, k, v)

        update_dataclass(cfg, data)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Normalize Path -> str for JSON friendliness
        paths = d.get("paths", {})
        for k in ("cache_dir", "models_dir", "logs_dir"):
            if isinstance(paths.get(k), Path):
                paths[k] = str(paths[k])
        d["paths"] = paths
        return d


__all__ = [
    "APP_NAME",
    "AppConfig",
    "ASRConfig",
    "MTConfig",
    "VADConfig",
    "AudioConfig",
    "UIConfig",
    "PathsConfig",
    "gpu_available",
    "get_user_config_path",
    "get_cache_dir",
    "get_models_dir",
    "get_logs_dir",
]
