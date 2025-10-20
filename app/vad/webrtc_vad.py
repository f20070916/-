"""
WebRTC VAD-based segmentation layer.

This module implements a streaming VAD segmenter that:
- Accepts raw PCM 16-bit mono bytes via add_audio
- Applies WebRTC VAD on fixed 20 ms frames
- Emits voiced segments with configurable pre/post padding
- Supports minimum/maximum segment duration and silence timeout
- Exposes callbacks to integrate with downstream streaming ASR

Notes:
- Supported sample rates by WebRTC VAD are 8000, 16000, 32000, 48000
- Frame sizes must be 10, 20 or 30 ms. This implementation uses 20 ms.
- PCM format must be signed 16-bit little-endian mono.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Callable, Deque, Iterable, List, Optional
import logging


logger = logging.getLogger(__name__)


@dataclass
class Frame:
    data: bytes
    timestamp_ms: int
    duration_ms: int
    is_speech: Optional[bool] = None


@dataclass
class VadSegment:
    audio: bytes
    start_ms: int
    end_ms: int
    sample_rate: int
    frame_ms: int

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class WebRTCVadSegmenter:
    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        aggressiveness: int = 2,
        frame_ms: int = 20,
        pre_speech_pad_ms: int = 200,
        post_speech_pad_ms: int = 400,
        silence_timeout_ms: int = 800,
        min_segment_ms: int = 500,
        max_segment_ms: int = 10000,
        on_segment: Optional[Callable[[VadSegment], None]] = None,
        on_segment_start: Optional[Callable[[int, int], None]] = None,
        on_speech_frame: Optional[Callable[[bytes], None]] = None,
        on_segment_end: Optional[Callable[[VadSegment], None]] = None,
        on_vad_decision: Optional[Callable[[Frame], None]] = None,
    ) -> None:
        try:
            import webrtcvad  # type: ignore
        except Exception as e:  # pragma: no cover - optional runtime dependency
            raise ImportError(
                "webrtcvad is required for WebRTCVadSegmenter. Install with `pip install webrtcvad`."
            ) from e

        if frame_ms not in (10, 20, 30):
            raise ValueError("frame_ms must be one of 10, 20, or 30")
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("sample_rate must be one of 8000, 16000, 32000, or 48000")
        if not (0 <= aggressiveness <= 3):
            raise ValueError("aggressiveness must be 0..3")

        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_bytes = int(sample_rate * (frame_ms / 1000.0) * 2)  # 16-bit mono

        self._vad = webrtcvad.Vad(aggressiveness)

        # Padding and timing config
        self.pre_pad_frames = max(0, pre_speech_pad_ms // frame_ms)
        self.post_pad_frames = max(0, post_speech_pad_ms // frame_ms)
        self.silence_timeout_frames = max(1, silence_timeout_ms // frame_ms)
        self.min_segment_frames = max(1, max(1, min_segment_ms // frame_ms))
        self.max_segment_frames = max(5, max_segment_ms // frame_ms)  # avoid too-small hard limit

        # Callbacks
        self.on_segment = on_segment
        self.on_segment_start = on_segment_start
        self.on_speech_frame = on_speech_frame
        self.on_segment_end = on_segment_end
        self.on_vad_decision = on_vad_decision

        # Streaming state
        self._buf = bytearray()
        self._time_ms = 0
        self._segment_index = 0

        self._pre_buffer: Deque[Frame] = deque(maxlen=self.pre_pad_frames)
        self._cur_frames: List[Frame] = []
        self._trailing_silence: Deque[Frame] = deque(maxlen=self.post_pad_frames)

        self._in_speech = False
        self._consecutive_silence = 0
        self._force_end_pending = False

        # Holds frames for a previous segment that was shorter than min duration
        self._pending_short: List[Frame] = []

    def add_audio(self, pcm16: bytes) -> None:
        """
        Feed raw PCM16 mono audio bytes into the segmenter.
        This can be called with arbitrary chunk sizes; the segmenter will
        internally split into 20 ms frames and process incrementally.
        """
        if not pcm16:
            return
        self._buf.extend(pcm16)
        while len(self._buf) >= self.frame_bytes:
            chunk = bytes(self._buf[: self.frame_bytes])
            del self._buf[: self.frame_bytes]
            frame = Frame(data=chunk, timestamp_ms=self._time_ms, duration_ms=self.frame_ms)
            self._time_ms += self.frame_ms
            self._process_frame(frame)

    def flush(self) -> None:
        """Flush any buffered audio and finalize any in-progress segment."""
        # Discard incomplete trailing frame bytes
        self._buf.clear()

        if self._in_speech:
            # Finalize with whatever we have, respecting post padding from available silence
            self._finalize_segment(force=True)
        elif self._pending_short:
            # If stream ends, emit the pending short segment anyway
            frames = list(self._pending_short)
            self._pending_short = []
            if frames:
                seg = self._frames_to_segment(frames)
                self._emit_segment(seg)

    # Internal processing

    def _process_frame(self, frame: Frame) -> None:
        is_speech = self._vad.is_speech(frame.data, self.sample_rate)
        frame.is_speech = is_speech
        if self.on_vad_decision:
            try:
                self.on_vad_decision(frame)
            except Exception:  # pragma: no cover
                logger.exception("on_vad_decision callback raised an exception")

        if not self._in_speech:
            # Accumulate into pre-buffer. Keep most recent N frames.
            self._pre_buffer.append(frame)

            if is_speech:
                # Start of a new speech segment. Include pre-buffer and any pending short segment.
                self._in_speech = True
                self._consecutive_silence = 0
                self._trailing_silence.clear()
                self._force_end_pending = False

                self._cur_frames = []
                if self._pending_short:
                    self._cur_frames.extend(self._pending_short)
                    self._pending_short = []
                # Include pre-pad frames (may be silence)
                self._cur_frames.extend(list(self._pre_buffer))
                self._pre_buffer.clear()

                # Now include current speech frame
                self._cur_frames.append(frame)

                if self.on_segment_start:
                    try:
                        self.on_segment_start(self._segment_index, self._cur_frames[0].timestamp_ms)
                    except Exception:  # pragma: no cover
                        logger.exception("on_segment_start callback raised an exception")

                if self.on_speech_frame:
                    try:
                        self.on_speech_frame(frame.data)
                    except Exception:  # pragma: no cover
                        logger.exception("on_speech_frame callback raised an exception")
        else:
            # Already inside a speech segment
            self._cur_frames.append(frame)

            if is_speech:
                self._consecutive_silence = 0
                self._trailing_silence.clear()

                if self.on_speech_frame:
                    try:
                        self.on_speech_frame(frame.data)
                    except Exception:  # pragma: no cover
                        logger.exception("on_speech_frame callback raised an exception")

                # Check for soft max segment duration. If exceeded, mark to end at next silence.
                cur_duration_frames = len(self._cur_frames)
                if cur_duration_frames >= self.max_segment_frames:
                    self._force_end_pending = True
            else:
                # Silence while in speech
                self._consecutive_silence += 1
                self._trailing_silence.append(frame)

                should_end = False
                # Natural end on sustained silence
                if self._consecutive_silence >= self.silence_timeout_frames:
                    should_end = True
                # End as soon as we have some silence after exceeding max duration
                if self._force_end_pending and len(self._trailing_silence) > 0:
                    should_end = True

                if should_end:
                    self._finalize_segment(force=self._force_end_pending)

    def _finalize_segment(self, *, force: bool) -> None:
        # Determine last voiced frame index
        last_voiced_idx = -1
        for idx in range(len(self._cur_frames) - 1, -1, -1):
            if self._cur_frames[idx].is_speech:
                last_voiced_idx = idx
                break
        if last_voiced_idx == -1:
            # Edge case: started due to pending short but no speech in cur frames
            frames_kept = list(self._cur_frames)
        else:
            # Include post pad frames after last voiced, limited by available frames and configured post pad
            end_idx_inclusive = min(len(self._cur_frames) - 1, last_voiced_idx + self.post_pad_frames)
            frames_kept = self._cur_frames[: end_idx_inclusive + 1]

        # Reset state for next segment regardless of what we emit
        self._in_speech = False
        self._consecutive_silence = 0
        self._trailing_silence.clear()

        # Enforce min duration: if too short and not a forced end, keep as pending to merge with next start
        if not force and len(frames_kept) < self.min_segment_frames:
            self._pending_short = frames_kept
            self._cur_frames = []
            return

        seg = self._frames_to_segment(frames_kept)
        self._cur_frames = []
        self._emit_segment(seg)

    def _frames_to_segment(self, frames: Iterable[Frame]) -> VadSegment:
        frames_list = list(frames)
        if not frames_list:
            # Should not happen, but guard anyway
            start_ms = self._time_ms
            return VadSegment(audio=b"", start_ms=start_ms, end_ms=start_ms, sample_rate=self.sample_rate, frame_ms=self.frame_ms)
        audio = b"".join(f.data for f in frames_list)
        start_ms = frames_list[0].timestamp_ms
        end_ms = frames_list[-1].timestamp_ms + frames_list[-1].duration_ms
        return VadSegment(audio=audio, start_ms=start_ms, end_ms=end_ms, sample_rate=self.sample_rate, frame_ms=self.frame_ms)

    def _emit_segment(self, seg: VadSegment) -> None:
        if self.on_segment:
            try:
                self.on_segment(seg)
            except Exception:  # pragma: no cover
                logger.exception("on_segment callback raised an exception")
        if self.on_segment_end:
            try:
                self.on_segment_end(seg)
            except Exception:  # pragma: no cover
                logger.exception("on_segment_end callback raised an exception")
        self._segment_index += 1


__all__ = ["WebRTCVadSegmenter", "VadSegment", "Frame"]
