import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Union
from array import array


# Logger for the realtime pipeline
logger = logging.getLogger("app.pipeline.realtime")
logger.addHandler(logging.NullHandler())


# -----------------------------
# Configuration and Data Models
# -----------------------------


@dataclass
class PipelineConfig:
    # Audio
    sample_rate: int = 16000
    channels: int = 1
    frame_ms: int = 20  # 20ms frames ~ 320 samples @ 16kHz

    # Latency and buffering
    latency_target_s: float = 1.5  # 1–2s target
    max_audio_buffer_s: float = 2.0
    backpressure: str = "drop_oldest"  # 'block' | 'drop_oldest'

    # VAD segmentation
    vad_silence_threshold: float = 0.015  # Normalized RMS 0..1
    vad_min_active_ms: int = 200
    vad_min_silence_ms: int = 250
    vad_max_segment_ms: int = 12000

    # Concurrency
    max_segments_in_flight: int = 2

    # Engines and fallbacks
    prefer_gpu: bool = True
    cpu_fallback: bool = True

    # Diagnostics and metrics
    diagnostics: bool = True
    asr_timeout_s: float = 8.0
    mt_timeout_s: float = 6.0

    # Delivery hooks (optional)
    on_transcript: Optional[Callable[["Transcript"], None]] = None
    on_translation: Optional[Callable[["Translation"], None]] = None
    on_metrics: Optional[Callable[["MetricsEvent"], None]] = None

    # Behavior when paused
    drop_audio_when_paused: bool = True

    def frame_samples(self) -> int:
        return int(self.sample_rate * (self.frame_ms / 1000.0))

    def audio_queue_maxsize(self) -> int:
        # Number of frames to represent max_audio_buffer_s
        frames_per_s = 1000.0 / self.frame_ms
        return max(1, int(self.max_audio_buffer_s * frames_per_s))

    def component_info(self) -> str:
        return (
            f"sr={self.sample_rate}Hz ch={self.channels} frame={self.frame_ms}ms, "
            f"latency_target={self.latency_target_s}s, buffer={self.max_audio_buffer_s}s, "
            f"bp={self.backpressure}, inflight={self.max_segments_in_flight}"
        )


@dataclass
class MetricsEvent:
    event_type: str
    segment_id: int
    timestamps: Dict[str, float] = field(default_factory=dict)
    durations: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, Union[str, float, int]] = field(default_factory=dict)


@dataclass
class AudioFrame:
    pcm: bytes
    timestamp: float
    duration_s: float
    rms: float


@dataclass
class Segment:
    id: int
    frames: List[AudioFrame]
    start_ts: float
    end_ts: float

    @property
    def duration_s(self) -> float:
        return self.end_ts - self.start_ts if self.end_ts >= self.start_ts else 0.0

    @property
    def pcm(self) -> bytes:
        return b"".join(f.pcm for f in self.frames)


@dataclass
class Transcript:
    segment_id: int
    text: str
    start_ts: float
    end_ts: float
    latency_s: float


@dataclass
class Translation:
    segment_id: int
    source_text: str
    translated_text: str
    start_ts: float
    end_ts: float
    latency_s: float


# ------------------
# Utility functions
# ------------------


def _compute_rms_pcm16(pcm: bytes, channels: int = 1) -> float:
    if not pcm:
        return 0.0
    try:
        arr = array("h")
        arr.frombytes(pcm)
        if channels > 1:
            # mixdown to mono by averaging absolute values per frame
            # Note: this is a simplified approach without numpy
            total = 0
            count = 0
            for i in range(0, len(arr), channels):
                s = 0
                for c in range(channels):
                    s += abs(arr[i + c])
                total += s // channels
                count += 1
            mean_abs = (total / max(1, count)) / 32768.0
            return float(mean_abs)
        else:
            # RMS approximated by mean absolute value to avoid sqrt
            mean_abs = sum(abs(x) for x in arr) / max(1, len(arr))
            return float(mean_abs / 32768.0)
    except Exception:
        return 0.0


# ------------------
# Component Interfaces
# ------------------


class AudioSource:
    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def read_frames(self, frame_ms: int, sample_rate: int, channels: int):
        raise NotImplementedError


class QueueAudioSource(AudioSource):
    """An AudioSource that consumes frames from an external asyncio.Queue.

    Each item is one of:
    - bytes PCM16LE mono or stereo matching the configured sample_rate/channels
    - Tuple[bytes, float] where float is precomputed RMS (0..1)
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue = asyncio.Queue()
        self._closed = asyncio.Event()

    def input_queue(self) -> asyncio.Queue:
        return self._queue

    async def start(self) -> None:
        self._closed.clear()

    async def stop(self) -> None:
        self._closed.set()

    async def read_frames(self, frame_ms: int, sample_rate: int, channels: int):
        frame_duration_s = frame_ms / 1000.0
        while not self._closed.is_set():
            item = await self._queue.get()
            if item is None:
                # signal to stop
                break
            if isinstance(item, tuple):
                pcm, rms = item
            else:
                pcm, rms = item, _compute_rms_pcm16(item, channels)
            now = time.time()
            yield AudioFrame(pcm=pcm, timestamp=now, duration_s=frame_duration_s, rms=float(rms))


class VADSegmenter:
    def reset(self) -> None:
        pass

    def feed(self, frame: AudioFrame) -> List[Segment]:
        raise NotImplementedError


class SimpleEnergyVAD(VADSegmenter):
    """Naive energy-based VAD for segmentation without external deps.

    - Starts a segment when energy exceeds a threshold continuously for min_active_ms
    - Ends a segment when silence persists for min_silence_ms or max_segment_ms exceeded
    """

    def __init__(
        self,
        silence_threshold: float,
        min_active_ms: int,
        min_silence_ms: int,
        max_segment_ms: int,
    ) -> None:
        self.silence_threshold = silence_threshold
        self.min_active_ms = min_active_ms
        self.min_silence_ms = min_silence_ms
        self.max_segment_ms = max_segment_ms
        self._frames: List[AudioFrame] = []
        self._active_ms = 0.0
        self._silence_ms = 0.0
        self._in_segment = False
        self._next_id = 1

    def reset(self) -> None:
        self._frames.clear()
        self._active_ms = 0.0
        self._silence_ms = 0.0
        self._in_segment = False

    def feed(self, frame: AudioFrame) -> List[Segment]:
        out: List[Segment] = []
        is_active = frame.rms >= self.silence_threshold
        ms = frame.duration_s * 1000.0

        if is_active:
            self._active_ms += ms
            self._silence_ms = 0.0
        else:
            if self._in_segment:
                self._silence_ms += ms
            else:
                # not in segment yet, reset active accumulation
                self._active_ms = 0.0

        if not self._in_segment:
            if is_active and self._active_ms >= self.min_active_ms:
                # start new segment
                self._in_segment = True
                self._frames = []
                self._frames.append(frame)
            else:
                # still waiting to start
                return out
        else:
            # within segment, accumulate
            self._frames.append(frame)
            duration_ms = sum(f.duration_s for f in self._frames) * 1000.0
            should_end = False
            if self._silence_ms >= self.min_silence_ms:
                should_end = True
            if duration_ms >= self.max_segment_ms:
                should_end = True

            if should_end:
                seg_id = self._next_id
                self._next_id += 1
                segment = Segment(
                    id=seg_id,
                    frames=self._frames.copy(),
                    start_ts=self._frames[0].timestamp,
                    end_ts=self._frames[-1].timestamp + self._frames[-1].duration_s,
                )
                out.append(segment)
                # reset state
                self._in_segment = False
                self._frames.clear()
                self._active_ms = 0.0
                self._silence_ms = 0.0
        return out


class ASREngine:
    def __init__(self, prefer_gpu: bool = True, cpu_fallback: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self.cpu_fallback = cpu_fallback
        self.device = "cuda" if prefer_gpu else "cpu"

    async def transcribe(self, segment: Segment, sample_rate: int) -> str:
        raise NotImplementedError

    async def ensure_device(self) -> None:
        # In real impl, check availability; here just fallback if requested
        if self.device == "cuda" and not self.prefer_gpu and self.cpu_fallback:
            self.device = "cpu"

    def set_device(self, device: str) -> None:
        self.device = device


class StubASREngine(ASREngine):
    async def transcribe(self, segment: Segment, sample_rate: int) -> str:
        # Simulate compute time proportional to audio length but capped to help latency
        simulated = min(0.3 + segment.duration_s * 0.2, 1.2)
        await asyncio.sleep(simulated)
        # Produce a dummy transcript based on length
        n_sec = max(1, int(round(segment.duration_s)))
        return f"transcript({segment.id}) ~{n_sec}s of speech"


class MTEngine:
    def __init__(self, prefer_gpu: bool = True, cpu_fallback: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self.cpu_fallback = cpu_fallback
        self.device = "cuda" if prefer_gpu else "cpu"

    async def translate(self, text: str, src_lang: Optional[str], tgt_lang: str) -> str:
        raise NotImplementedError

    def set_device(self, device: str) -> None:
        self.device = device


class StubMTEngine(MTEngine):
    async def translate(self, text: str, src_lang: Optional[str], tgt_lang: str) -> str:
        await asyncio.sleep(min(0.15 + 0.01 * len(text), 0.6))
        return f"[{tgt_lang}] {text}"


# ------------------
# Realtime Pipeline
# ------------------


class RealtimePipeline:
    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        audio_source: Optional[AudioSource] = None,
        vad: Optional[VADSegmenter] = None,
        asr: Optional[ASREngine] = None,
        mt: Optional[MTEngine] = None,
        *,
        src_lang: Optional[str] = None,
        tgt_lang: Optional[str] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        # Components
        self.audio_source: AudioSource = audio_source or QueueAudioSource()
        self.vad: VADSegmenter = vad or SimpleEnergyVAD(
            silence_threshold=self.config.vad_silence_threshold,
            min_active_ms=self.config.vad_min_active_ms,
            min_silence_ms=self.config.vad_min_silence_ms,
            max_segment_ms=self.config.vad_max_segment_ms,
        )
        self.asr: ASREngine = asr or StubASREngine(
            prefer_gpu=self.config.prefer_gpu, cpu_fallback=self.config.cpu_fallback
        )
        self.mt: MTEngine = mt or StubMTEngine(
            prefer_gpu=self.config.prefer_gpu, cpu_fallback=self.config.cpu_fallback
        )

        # Queues
        self.audio_q: asyncio.Queue[AudioFrame] = asyncio.Queue(
            maxsize=self.config.audio_queue_maxsize()
        )
        # Bounded queues provide backpressure between stages
        self.segment_q: asyncio.Queue[Segment] = asyncio.Queue(
            maxsize=max(1, self.config.max_segments_in_flight)
        )
        self.transcript_q: asyncio.Queue[Transcript] = asyncio.Queue(
            maxsize=max(1, self.config.max_segments_in_flight)
        )

        # State
        self._tasks: List[asyncio.Task] = []
        self._stop_event = asyncio.Event()
        self._paused = asyncio.Event()
        self._paused.clear()
        self._ioloop: Optional[asyncio.AbstractEventLoop] = None

        # Diagnostics
        self._segment_times: Dict[int, Dict[str, float]] = {}

    # -------------
    # Public API
    # -------------

    async def start(self) -> None:
        if self._tasks:
            return
        self._ioloop = asyncio.get_running_loop()
        if self.config.diagnostics:
            logger.info("Starting realtime pipeline: %s", self.config.component_info())
        await self.audio_source.start()
        self._stop_event.clear()
        # Launch tasks
        self._tasks = [
            asyncio.create_task(self._audio_loop(), name="audio_loop"),
            asyncio.create_task(self._vad_loop(), name="vad_loop"),
            *[
                asyncio.create_task(self._asr_loop(worker_id=i), name=f"asr_loop_{i}")
                for i in range(self.config.max_segments_in_flight)
            ],
            asyncio.create_task(self._mt_loop(), name="mt_loop"),
            asyncio.create_task(self._monitor_loop(), name="monitor_loop"),
        ]

    async def stop(self) -> None:
        self._stop_event.set()
        self._paused.clear()
        if self.config.diagnostics:
            logger.info("Stopping realtime pipeline")
        # Cancel tasks cooperatively
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        # Drain queues
        self._drain_queue(self.audio_q)
        self._drain_queue(self.segment_q)
        self._drain_queue(self.transcript_q)
        await self.audio_source.stop()

    async def pause(self) -> None:
        if self.config.diagnostics:
            logger.info("Pausing realtime pipeline")
        self._paused.set()

    async def resume(self) -> None:
        if self.config.diagnostics:
            logger.info("Resuming realtime pipeline")
        self._paused.clear()

    async def change_audio_source(self, new_source: AudioSource) -> None:
        if self.config.diagnostics:
            logger.info("Changing audio source")
        # Stop current source
        await self.audio_source.stop()
        self.audio_source = new_source
        await self.audio_source.start()

    def update_config(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)
        if self.config.diagnostics:
            logger.info("Updated pipeline config: %s", kwargs)

    def audio_input_queue(self) -> Optional[asyncio.Queue]:
        if isinstance(self.audio_source, QueueAudioSource):
            return self.audio_source.input_queue()
        return None

    # -------------
    # Internal loops
    # -------------

    async def _audio_loop(self) -> None:
        frame_ms = self.config.frame_ms
        try:
            async for frame in self.audio_source.read_frames(
                frame_ms=frame_ms, sample_rate=self.config.sample_rate, channels=self.config.channels
            ):
                if self._stop_event.is_set():
                    break
                if self._paused.is_set():
                    if self.config.drop_audio_when_paused:
                        continue
                    else:
                        await self._wait_until_resumed()
                await self._q_put(self.audio_q, frame, stage="audio")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.exception("Audio loop error: %s", e)
            # Attempt recovery by restarting source once
            try:
                await asyncio.sleep(0.5)
                await self.audio_source.stop()
                await self.audio_source.start()
            except Exception:
                logger.error("Failed to restart audio source after error")

    async def _vad_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    frame: AudioFrame = await self.audio_q.get()
                except asyncio.CancelledError:
                    break
                if self._paused.is_set():
                    # Skip processing but consume from queue to avoid buildup
                    if self.config.drop_audio_when_paused:
                        continue
                    else:
                        await self._wait_until_resumed()
                segments = self.vad.feed(frame)
                for seg in segments:
                    # Mark segment boundaries and VAD completion
                    self._mark_segment_time(seg.id, "first_frame", seg.start_ts)
                    self._mark_segment_time(seg.id, "last_frame", seg.end_ts)
                    self._mark_segment_time(seg.id, "vad_done", time.time())
                    await self._q_put(self.segment_q, seg, stage="vad->asr")
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("VAD loop error")

    async def _asr_loop(self, worker_id: int) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    seg: Segment = await asyncio.wait_for(self.segment_q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    break
                start = time.time()
                self._mark_segment_time(seg.id, "asr_start", start)
                try:
                    text = await asyncio.wait_for(
                        self.asr.transcribe(seg, self.config.sample_rate),
                        timeout=self.config.asr_timeout_s,
                    )
                except asyncio.TimeoutError:
                    logger.warning("ASR timeout on segment %s", seg.id)
                    text = ""
                except Exception as e:
                    logger.exception("ASR error on segment %s: %s", seg.id, e)
                    if self.config.cpu_fallback and getattr(self.asr, "device", "cpu") != "cpu":
                        logger.info("Falling back to CPU for ASR after error")
                        self.asr.set_device("cpu")
                    text = ""
                end = time.time()
                self._mark_segment_time(seg.id, "asr_end", end)
                tr = Transcript(
                    segment_id=seg.id,
                    text=text,
                    start_ts=seg.start_ts,
                    end_ts=seg.end_ts,
                    latency_s=end - seg.end_ts,
                )
                await self._q_put(self.transcript_q, tr, stage="asr->mt")
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("ASR loop error")

    async def _mt_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    tr: Transcript = await self.transcript_q.get()
                except asyncio.CancelledError:
                    break
                start = time.time()
                self._mark_segment_time(tr.segment_id, "mt_start", start)
                if self.tgt_lang:
                    try:
                        translated = await asyncio.wait_for(
                            self.mt.translate(tr.text, self.src_lang, self.tgt_lang),
                            timeout=self.config.mt_timeout_s,
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "MT timeout on segment %s", tr.segment_id
                        )
                        translated = tr.text
                    except Exception as e:
                        logger.exception("MT error on segment %s: %s", tr.segment_id, e)
                        if self.config.cpu_fallback and getattr(self.mt, "device", "cpu") != "cpu":
                            logger.info("Falling back to CPU for MT after error")
                            self.mt.set_device("cpu")
                        translated = tr.text
                    end = time.time()
                    self._mark_segment_time(tr.segment_id, "mt_end", end)
                    out = Translation(
                        segment_id=tr.segment_id,
                        source_text=tr.text,
                        translated_text=translated,
                        start_ts=tr.start_ts,
                        end_ts=tr.end_ts,
                        latency_s=end - tr.end_ts,
                    )
                    if self.config.on_translation:
                        try:
                            self.config.on_translation(out)
                        except Exception:
                            logger.exception("on_translation callback error")
                    # Emit metrics
                    self._emit_metrics(tr.segment_id)
                else:
                    # No MT requested, deliver transcript directly
                    if self.config.on_transcript:
                        try:
                            self.config.on_transcript(tr)
                        except Exception:
                            logger.exception("on_transcript callback error")
                    self._emit_metrics(tr.segment_id)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("MT loop error")

    async def _monitor_loop(self) -> None:
        # Periodically check queue sizes and warn about latency risks
        try:
            while not self._stop_event.is_set():
                await asyncio.sleep(0.5)
                if not self.config.diagnostics:
                    continue
                aq = self.audio_q.qsize()
                sq = self.segment_q.qsize()
                tq = self.transcript_q.qsize()
                # Rough latency estimate: audio queue duration
                queue_frames = aq
                queue_duration_s = queue_frames * (self.config.frame_ms / 1000.0)
                if queue_duration_s > self.config.latency_target_s:
                    logger.warning(
                        "Audio queue backed up: ~%.2fs buffered (target %.2fs)",
                        queue_duration_s,
                        self.config.latency_target_s,
                    )
                logger.debug(
                    "Q sizes - audio:%d segment:%d transcript:%d", aq, sq, tq
                )
        except asyncio.CancelledError:
            pass

    # -------------
    # Helpers
    # -------------

    async def _q_put(self, q: asyncio.Queue, item, *, stage: str) -> None:
        if self.config.backpressure == "block":
            await q.put(item)
            return
        # drop_oldest strategy
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            try:
                _ = q.get_nowait()
            except asyncio.QueueEmpty:
                pass
            await q.put(item)
            if self.config.diagnostics:
                logger.debug("Backpressure: dropped oldest in %s queue", stage)

    async def _wait_until_resumed(self) -> None:
        while self._paused.is_set() and not self._stop_event.is_set():
            await asyncio.sleep(0.05)

    def _drain_queue(self, q: asyncio.Queue) -> None:
        try:
            while True:
                q.get_nowait()
        except asyncio.QueueEmpty:
            return

    def _mark_segment_time(self, seg_id: int, key: str, ts: float) -> None:
        d = self._segment_times.setdefault(seg_id, {})
        d[key] = ts

    def _emit_metrics(self, seg_id: int) -> None:
        times = self._segment_times.pop(seg_id, {})
        if not times:
            return
        ev = MetricsEvent(
            event_type="segment_completed",
            segment_id=seg_id,
            timestamps=times,
            durations={},
        )
        # Derive durations if we have expected keys
        start = times.get("first_frame")
        vad_done = times.get("vad_done")
        asr_start = times.get("asr_start")
        asr_end = times.get("asr_end")
        mt_end = times.get("mt_end") or asr_end
        last_frame = times.get("last_frame")
        if start and last_frame:
            ev.durations["capture_window"] = last_frame - start
        if start and vad_done and vad_done >= start:
            ev.durations["total_to_vad_done"] = vad_done - start
        if vad_done and asr_start and asr_start >= vad_done:
            ev.durations["queue_to_asr_start"] = asr_start - vad_done
        if last_frame and asr_end:
            ev.durations["total_to_asr"] = asr_end - last_frame
        if asr_start and asr_end:
            ev.durations["asr"] = asr_end - asr_start
        if asr_end and mt_end and mt_end >= asr_end:
            ev.durations["mt"] = mt_end - asr_end
        if self.config.on_metrics:
            try:
                self.config.on_metrics(ev)
            except Exception:
                logger.exception("on_metrics callback error")


# -------------
# Convenience factory
# -------------


def build_default_pipeline(
    *,
    src_lang: Optional[str] = None,
    tgt_lang: Optional[str] = None,
    config: Optional[PipelineConfig] = None,
) -> RealtimePipeline:
    return RealtimePipeline(config=config, src_lang=src_lang, tgt_lang=tgt_lang)


# -------------
# Example usage (for reference only)
# -------------

if __name__ == "__main__":
    async def main():
        logging.basicConfig(level=logging.INFO)
        cfg = PipelineConfig(diagnostics=True)
        pipeline = build_default_pipeline(tgt_lang="es", config=cfg)

        # Feed synthetic audio via QueueAudioSource
        q = pipeline.audio_input_queue()
        assert q is not None

        async def feeder():
            # Generate 3 seconds of "speech" followed by silence to trigger segmentation
            frame_bytes = cfg.frame_samples() * 2 * cfg.channels  # 16-bit PCM
            speech_frame = (b"\xff\x7f" * (frame_bytes // 2))  # high amplitude
            silence_frame = (b"\x00\x00" * (frame_bytes // 2))

            # 1s of buildup
            for _ in range(int(1000 / cfg.frame_ms)):
                await q.put(silence_frame)
            # 1.5s of speech
            for _ in range(int(1500 / cfg.frame_ms)):
                await q.put(speech_frame)
            # 400ms of silence -> should end segment
            for _ in range(int(400 / cfg.frame_ms)):
                await q.put(silence_frame)
            # Signal stop
            await asyncio.sleep(1.0)
            await q.put(None)

        await pipeline.start()
        feeder_task = asyncio.create_task(feeder())
        await feeder_task
        await asyncio.sleep(3)
        await pipeline.stop()

    asyncio.run(main())
