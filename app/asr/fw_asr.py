from __future__ import annotations

import threading
from dataclasses import dataclass, field
from queue import Queue, Empty
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - fallback typing stub
    np = None  # type: ignore

# Try to import faster_whisper lazily to avoid hard dependency at import time
try:  # pragma: no cover - environment dependent
    from faster_whisper import WhisperModel  # type: ignore
except Exception:  # pragma: no cover - if not installed, we will raise at runtime on use
    WhisperModel = None  # type: ignore

# Detect GPU availability via ctranslate2 if present
try:  # pragma: no cover - environment dependent
    import ctranslate2  # type: ignore

    def _has_cuda() -> bool:
        try:
            return getattr(ctranslate2, "get_cuda_device_count", lambda: 0)() > 0
        except Exception:
            return False
except Exception:  # pragma: no cover - fallback when ctranslate2 is not present

    def _has_cuda() -> bool:
        return False


SUPPORTED_MODELS = {"medium", "large-v2", "large-v3"}


@dataclass
class FWASRConfig:
    # Model selection
    model: str = "large-v3"  # one of SUPPORTED_MODELS or a local path

    # Execution settings
    device: Optional[str] = None  # auto: "cuda" if GPU else "cpu"
    compute_type: Optional[str] = None  # auto: "float16" on GPU else "int8"
    cpu_threads: int = 4
    num_workers: int = 1

    # Inference options
    batch_size: int = 16
    beam_size: int = 5
    best_of: Optional[int] = None
    patience: Optional[float] = None
    temperature: float = 0.0
    temperature_increment_on_fallback: float = 0.2
    length_penalty: Optional[float] = None
    repetition_penalty: Optional[float] = None
    no_speech_threshold: Optional[float] = None
    log_prob_threshold: Optional[float] = None
    compression_ratio_threshold: Optional[float] = None
    condition_on_previous_text: bool = True
    initial_prompt: Optional[str] = None
    prompt_reset_on_temperature: float = 0.5

    # Task / output control
    language: Optional[str] = None
    task: str = "transcribe"  # or "translate"
    suppress_translation: bool = False  # if True and task==translate -> force transcribe

    # Timestamp granularity
    word_timestamps: bool = False
    without_timestamps: bool = False

    # External VAD assumed; allow optional VAD filter usage if desired
    vad_filter: bool = False
    vad_parameters: Optional[Dict[str, Any]] = None

    # Token suppression
    suppress_tokens: Union[str, List[int], None] = "-1"


@dataclass
class AudioSegment:
    audio: "np.ndarray"  # dtype float32, 16 kHz mono
    start: float  # absolute start time (seconds)
    end: float  # absolute end time (seconds)
    segment_id: Optional[Union[str, int]] = None


@dataclass
class WordDatum:
    word: str
    start: Optional[float]
    end: Optional[float]


@dataclass
class SegmentDatum:
    id: int
    start: float
    end: float
    text: str
    words: Optional[List[WordDatum]] = None


@dataclass
class TranscriptionResult:
    segment_id: Optional[Union[str, int]]
    start: float
    end: float
    text: str
    language: Optional[str]
    segments: List[SegmentDatum] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)


class FasterWhisperASR:
    def __init__(self, config: Optional[FWASRConfig] = None) -> None:
        self.config = config or FWASRConfig()

        if np is None:
            raise RuntimeError("NumPy is required for FasterWhisperASR but is not available.")

        self._device, self._compute_type = self._select_device_and_compute_type(
            self.config.device, self.config.compute_type
        )

        self._validate_model(self.config.model)

        if WhisperModel is None:  # pragma: no cover - dependent on environment
            raise RuntimeError(
                "faster-whisper is not installed. Install with `pip install faster-whisper`."
            )

        self._model = WhisperModel(
            self.config.model,
            device=self._device,
            compute_type=self._compute_type,
            cpu_threads=self.config.cpu_threads,
            num_workers=self.config.num_workers,
        )

        self._in_q: "Queue[Optional[AudioSegment]]" = Queue()
        self._out_q: "Queue[Optional[TranscriptionResult]]" = Queue()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    @staticmethod
    def _validate_model(model: str) -> None:
        # Allow arbitrary path; if not a path, check supported set
        if "/" in model or "\\" in model:
            return
        if model not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{model}'. Supported: {sorted(SUPPORTED_MODELS)} or provide a local path."
            )

    @staticmethod
    def _select_device_and_compute_type(
        device: Optional[str], compute_type: Optional[str]
    ) -> Tuple[str, str]:
        if device is None:
            device = "cuda" if _has_cuda() else "cpu"
        if compute_type is None:
            compute_type = "float16" if device == "cuda" else "int8"
        return device, compute_type

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_loop, name="fw-asr-worker", daemon=True)
        self._worker.start()

    def stop(self, wait: bool = True) -> None:
        self._stop_event.set()
        # Use sentinel to wake the worker
        self._in_q.put(None)
        if self._worker and wait:
            self._worker.join(timeout=5.0)
        # Optionally mark the end of output
        self._out_q.put(None)

    def put_segment(
        self,
        audio: "np.ndarray",
        start: float,
        end: float,
        segment_id: Optional[Union[str, int]] = None,
    ) -> None:
        if not isinstance(audio, np.ndarray):
            raise TypeError("audio must be a numpy.ndarray of float32 mono at 16 kHz")
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32, copy=False)
        seg = AudioSegment(audio=audio, start=float(start), end=float(end), segment_id=segment_id)
        self._in_q.put(seg)

    def get_result(
        self, timeout: Optional[float] = None
    ) -> Optional[TranscriptionResult]:
        try:
            item = self._out_q.get(timeout=timeout)
            return item
        except Empty:
            return None

    # Internal worker loop
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._in_q.get(timeout=0.1)
            except Empty:
                continue
            if item is None:
                break
            try:
                result = self._transcribe_segment(item)
                self._out_q.put(result)
            except Exception as e:  # capture exceptions per-segment
                self._out_q.put(
                    TranscriptionResult(
                        segment_id=item.segment_id,
                        start=item.start,
                        end=item.end,
                        text="",
                        language=None,
                        segments=[],
                        info={"error": str(e)},
                    )
                )

    def _effective_task(self) -> str:
        task = (self.config.task or "transcribe").lower()
        if self.config.suppress_translation and task == "translate":
            return "transcribe"
        if task not in ("transcribe", "translate"):
            return "transcribe"
        return task

    def _transcribe_segment(self, seg: AudioSegment) -> TranscriptionResult:
        task = self._effective_task()

        # Execute transcription for the provided audio segment
        segments_gen, info = self._model.transcribe(
            seg.audio,
            language=self.config.language,
            task=task,
            word_timestamps=self.config.word_timestamps,
            batch_size=self.config.batch_size,
            beam_size=self.config.beam_size,
            best_of=self.config.best_of,
            patience=self.config.patience,
            temperature=self.config.temperature,
            temperature_increment_on_fallback=self.config.temperature_increment_on_fallback,
            no_speech_threshold=self.config.no_speech_threshold,
            log_prob_threshold=self.config.log_prob_threshold,
            compression_ratio_threshold=self.config.compression_ratio_threshold,
            condition_on_previous_text=self.config.condition_on_previous_text,
            initial_prompt=self.config.initial_prompt,
            prompt_reset_on_temperature=self.config.prompt_reset_on_temperature,
            without_timestamps=self.config.without_timestamps,
            suppress_tokens=self.config.suppress_tokens,
            vad_filter=self.config.vad_filter,
            vad_parameters=self.config.vad_parameters,
            length_penalty=self.config.length_penalty,
            repetition_penalty=self.config.repetition_penalty,
        )

        # Aggregate segments
        out_segments: List[SegmentDatum] = []
        full_text_parts: List[str] = []
        idx = 0
        for s in segments_gen:
            s_start = (s.start or 0.0) + seg.start
            s_end = (s.end or 0.0) + seg.start
            words: Optional[List[WordDatum]] = None
            if self.config.word_timestamps:
                words = []
                if getattr(s, "words", None):
                    for w in s.words:
                        ws = (w.start or None)
                        we = (w.end or None)
                        if ws is not None:
                            ws += seg.start
                        if we is not None:
                            we += seg.start
                        words.append(WordDatum(word=w.word, start=ws, end=we))
            out_segments.append(
                SegmentDatum(id=idx, start=s_start, end=s_end, text=s.text, words=words)
            )
            full_text_parts.append(s.text)
            idx += 1

        full_text = (" ".join(full_text_parts)).strip()

        # Prepare info dictionary with language and other metadata
        info_dict: Dict[str, Any] = {}
        lang = getattr(info, "language", None)
        if lang:
            info_dict["language_probability"] = getattr(info, "language_probability", None)
        info_dict["duration"] = getattr(info, "duration", None)

        return TranscriptionResult(
            segment_id=seg.segment_id,
            start=seg.start,
            end=seg.end,
            text=full_text,
            language=lang,
            segments=out_segments,
            info=info_dict,
        )


__all__ = [
    "FWASRConfig",
    "AudioSegment",
    "TranscriptionResult",
    "FasterWhisperASR",
]
