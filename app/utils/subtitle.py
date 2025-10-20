import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import IO, Any, Dict, Optional


# Utility functions

def _to_srt_timestamp(ts_seconds: float) -> str:
    if ts_seconds < 0:
        ts_seconds = 0
    hours = int(ts_seconds // 3600)
    minutes = int((ts_seconds % 3600) // 60)
    seconds = int(ts_seconds % 60)
    millis = int(round((ts_seconds - int(ts_seconds)) * 1000))
    # Clamp rounding that yields 1000 ms
    if millis == 1000:
        millis = 0
        seconds += 1
        if seconds == 60:
            seconds = 0
            minutes += 1
            if minutes == 60:
                minutes = 0
                hours += 1
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


@dataclass
class ExportSettings:
    enable_srt: bool = True
    enable_jsonl: bool = False
    output_dir: str = "./exports"
    base_filename: Optional[str] = None
    rotate_max_segments: int = 1000
    srt_mode: str = "both"  # one of: "original", "translated", "both"
    low_latency_flush: bool = True
    timestamped_filenames: bool = True

    @staticmethod
    def from_env() -> "ExportSettings":
        def _get_bool(name: str, default: bool) -> bool:
            v = os.getenv(name)
            if v is None:
                return default
            return v.strip().lower() in {"1", "true", "yes", "y", "on"}

        def _get_int(name: str, default: int) -> int:
            v = os.getenv(name)
            if not v:
                return default
            try:
                return int(v)
            except Exception:
                return default

        def _get_str(name: str, default: Optional[str]) -> Optional[str]:
            v = os.getenv(name)
            if v is None or v.strip() == "":
                return default
            return v

        return ExportSettings(
            enable_srt=_get_bool("EXPORT_SUBTITLES", True),
            enable_jsonl=_get_bool("EXPORT_JSONL_LOGS", False),
            output_dir=_get_str("EXPORT_OUTPUT_DIR", "./exports") or "./exports",
            base_filename=_get_str("EXPORT_FILE_BASENAME", None),
            rotate_max_segments=_get_int("EXPORT_ROTATE_MAX_SEGMENTS", 1000),
            srt_mode=_get_str("EXPORT_SRT_MODE", "both") or "both",
            low_latency_flush=_get_bool("EXPORT_LOW_LATENCY_FLUSH", True),
            timestamped_filenames=_get_bool("EXPORT_ENABLE_TIMESTAMP_IN_FILENAMES", True),
        )


@dataclass
class SubtitleExporter:
    settings: ExportSettings = field(default_factory=ExportSettings)
    _srt_file: Optional[IO[str]] = field(init=False, default=None)
    _jsonl_file: Optional[IO[str]] = field(init=False, default=None)
    _segment_count_in_file: int = field(init=False, default=0)
    _file_index: int = field(init=False, default=1)
    _srt_index: int = field(init=False, default=0)
    _base_path: str = field(init=False, default="")

    def __post_init__(self) -> None:
        os.makedirs(self.settings.output_dir, exist_ok=True)
        ts_suffix = datetime.utcnow().strftime("%Y%m%d-%H%M%S") if self.settings.timestamped_filenames else ""
        base_name = self.settings.base_filename or "session"
        if ts_suffix:
            base_name = f"{base_name}_{ts_suffix}"
        self._base_path = os.path.join(self.settings.output_dir, base_name)
        self._open_new_files()

    # Public API
    def add_segment(self, segment: Dict[str, Any]) -> None:
        if not (self.settings.enable_srt or self.settings.enable_jsonl):
            return
        self._maybe_rotate()
        # Write SRT
        if self.settings.enable_srt and self._srt_file is not None:
            self._srt_index += 1
            start = _to_srt_timestamp(float(segment.get("start", 0.0)))
            end = _to_srt_timestamp(float(segment.get("end", 0.0)))
            text_original = str(segment.get("text", "")).strip()
            text_translated = str(segment.get("translation", "")).strip()

            if self.settings.srt_mode == "translated" and text_translated:
                content = text_translated
            elif self.settings.srt_mode == "original" or (self.settings.srt_mode == "translated" and not text_translated):
                content = text_original
            else:  # both
                if text_translated and text_original and text_translated != text_original:
                    content = f"{text_original}\n{text_translated}"
                elif text_translated:
                    content = text_translated
                else:
                    content = text_original

            block = f"{self._srt_index}\n{start} --> {end}\n{content}\n\n"
            self._srt_file.write(block)
            if self.settings.low_latency_flush:
                self._flush_file(self._srt_file)

        # Write JSONL
        if self.settings.enable_jsonl and self._jsonl_file is not None:
            payload = {
                "segment_index": self._srt_index if self.settings.enable_srt else (self._segment_count_in_file + 1),
                "file_index": self._file_index,
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
                "text": str(segment.get("text", "")),
                "translation": segment.get("translation"),
                "language": segment.get("language"),
                "speaker": segment.get("speaker"),
                "metadata": segment.get("metadata"),
                "written_at": time.time(),
            }
            self._jsonl_file.write(json.dumps(payload, ensure_ascii=False) + "\n")
            if self.settings.low_latency_flush:
                self._flush_file(self._jsonl_file)

        self._segment_count_in_file += 1

    def close(self) -> None:
        if self._srt_file:
            try:
                self._srt_file.flush()
            finally:
                self._srt_file.close()
            self._srt_file = None
        if self._jsonl_file:
            try:
                self._jsonl_file.flush()
            finally:
                self._jsonl_file.close()
            self._jsonl_file = None

    # Context manager support
    def __enter__(self) -> "SubtitleExporter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # Internal helpers
    def _flush_file(self, f: IO[str]) -> None:
        try:
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            # Fallback silently on systems where fsync is not applicable
            pass

    def _srt_path_for_index(self, idx: int) -> str:
        if idx == 1:
            return f"{self._base_path}.srt"
        return f"{self._base_path}.part{idx}.srt"

    def _jsonl_path_for_index(self, idx: int) -> str:
        if idx == 1:
            return f"{self._base_path}.jsonl"
        return f"{self._base_path}.part{idx}.jsonl"

    def _open_new_files(self) -> None:
        self.close()
        srt_path = self._srt_path_for_index(self._file_index)
        jsonl_path = self._jsonl_path_for_index(self._file_index)
        if self.settings.enable_srt:
            self._srt_file = open(srt_path, "a", encoding="utf-8")
            self._srt_index = 0
        if self.settings.enable_jsonl:
            self._jsonl_file = open(jsonl_path, "a", encoding="utf-8")
        self._segment_count_in_file = 0

    def _maybe_rotate(self) -> None:
        if self.settings.rotate_max_segments and self._segment_count_in_file >= self.settings.rotate_max_segments:
            self._file_index += 1
            self._open_new_files()


# Minimal pipeline integration surface
class RealTimePipeline:
    def __init__(self, exporter: Optional[SubtitleExporter] = None) -> None:
        self.exporter = exporter or SubtitleExporter(ExportSettings.from_env())

    def handle_segment(self, segment: Dict[str, Any]) -> None:
        self.exporter.add_segment(segment)

    def close(self) -> None:
        self.exporter.close()
