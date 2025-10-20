import os
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union


LOGGER = logging.getLogger(__name__)


MODEL_ID = "Helsinki-NLP/opus-mt-ja-zh"
MODEL_SLUG = MODEL_ID.replace("/", "--")


@dataclass
class ModelPaths:
    hf_dir: Path
    ct2_dir: Path


@dataclass
class TranslationHypothesis:
    text: str
    score: Optional[float] = None


class MarianCT2Translator:
    """
    Synchronous Japanese→Chinese translator using a CTranslate2-converted MarianMT model.

    This class lazily downloads the Hugging Face model (Helsinki-NLP/opus-mt-ja-zh),
    converts it to CTranslate2 format if not available, and performs fast inference
    on CPU or GPU depending on availability.

    Example:
        translator = MarianCT2Translator(quality="balanced")
        zh_texts = translator.translate(["今日はいい天気ですね。", "明日、出張です。"])  # type: ignore
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        cache_dir: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        quality: str = "balanced",
        beam_size: Optional[int] = None,
        n_best: int = 1,
        compute_type: Optional[str] = None,
        max_batch_size: int = 16,
    ) -> None:
        """Create a translator.

        Args:
            model_id: HF model id to use (default Helsinki-NLP/opus-mt-ja-zh).
            cache_dir: Base cache directory for HF and CT2 models.
            device: 'cpu' or 'cuda'. Auto-detected if not provided.
            quality: One of {'fast', 'balanced', 'best'}; affects beam search settings.
            beam_size: Overrides beam size if provided.
            n_best: Number of best hypotheses to return.
            compute_type: CTranslate2 compute type. Auto-selected when None.
            max_batch_size: Max batch size for translate_batch.
        """
        self.model_id = model_id
        self.cache_base = Path(cache_dir) if cache_dir else self._default_cache_dir()
        self.cache_base.mkdir(parents=True, exist_ok=True)

        self.device = device or self._auto_device()
        self.quality = quality
        self.n_best = max(1, int(n_best))
        self.max_batch_size = max(1, int(max_batch_size))

        # Quality presets
        preset_beam, preset_compute = self._quality_presets(quality)
        self.beam_size = int(beam_size) if beam_size else preset_beam
        self.compute_type = compute_type or preset_compute

        # Prepare model and tokenizer; defer heavy imports until needed.
        self._translator = None  # type: ignore
        self._tokenizer = None  # type: ignore
        self._paths = None  # type: ignore

    # -------------------- Public API --------------------
    def translate(
        self,
        texts: Sequence[str],
        n_best: Optional[int] = None,
        quality: Optional[str] = None,
        return_scores: bool = False,
    ) -> Union[List[str], List[List[str]], List[List[TranslationHypothesis]]]:
        """Translate a batch of Japanese texts to Chinese synchronously.

        Args:
            texts: Input texts (already segmented sentences or chunks).
            n_best: Number of best hypotheses to return (overrides constructor value).
            quality: Overrides quality preset for this call.
            return_scores: When True and n_best>1, return list of TranslationHypothesis with scores.

        Returns:
            - If n_best == 1 and return_scores is False: List[str] of best translations.
            - If n_best > 1 and return_scores is False: List[List[str]] of top-n translations.
            - If n_best > 1 and return_scores is True: List[List[TranslationHypothesis]]
        """
        if not texts:
            return []  # type: ignore

        _n_best = max(1, int(n_best)) if n_best is not None else self.n_best
        _beam_size, _compute_type = self._resolve_quality(quality)

        translator = self._ensure_translator(compute_type=_compute_type)
        tokenizer = self._ensure_tokenizer()

        # Tokenize with special tokens
        inputs = tokenizer(
            list(texts),
            add_special_tokens=True,
            return_attention_mask=False,
            return_token_type_ids=False,
            padding=False,
            truncation=False,
        )
        # Convert input IDs to tokens (including special tokens)
        input_tokens: List[List[str]] = [
            tokenizer.convert_ids_to_tokens(ids) for ids in inputs["input_ids"]
        ]

        results = translator.translate_batch(
            input_tokens,
            beam_size=_beam_size,
            num_hypotheses=_n_best,
            return_scores=True,
            max_batch_size=self.max_batch_size,
        )

        outputs: List[Union[List[str], List[TranslationHypothesis]]] = []
        for result in results:
            hypos: List[TranslationHypothesis] = []
            for tokens, score in zip(result.hypotheses, result.scores):
                ids = tokenizer.convert_tokens_to_ids(tokens)
                text = tokenizer.decode(ids, skip_special_tokens=True)
                hypos.append(TranslationHypothesis(text=text, score=score))
            # Sort by score descending (higher is better)
            hypos.sort(key=lambda h: h.score if h.score is not None else float("-inf"), reverse=True)
            if _n_best == 1 and not return_scores:
                outputs.append(hypos[0].text)
            elif return_scores:
                outputs.append(hypos)  # type: ignore
            else:
                outputs.append([h.text for h in hypos])  # type: ignore

        return outputs  # type: ignore

    # -------------------- Utilities --------------------
    def warmup(self) -> None:
        """Run a quick warmup pass to initialize kernels and caches."""
        try:
            self.translate(["これはテストです。"], n_best=1)
        except Exception as exc:  # pragma: no cover - best effort warmup
            LOGGER.debug("Warmup failed: %s", exc)

    def benchmark(
        self,
        batch_sizes: Sequence[int] = (1, 4, 8, 16),
        total_samples: int = 64,
    ) -> List[Tuple[int, float]]:
        """Benchmark throughput (samples/sec) for different batch sizes.

        Returns list of (batch_size, samples_per_sec) tuples.
        """
        sample = "今日はとても忙しい一日でした。明日も頑張りましょう。"
        results: List[Tuple[int, float]] = []
        for bs in batch_sizes:
            iters = max(1, total_samples // bs)
            # Construct batches
            data = [sample for _ in range(bs)]
            # Warmup
            self.translate(data, n_best=1)
            t0 = time.perf_counter()
            for _ in range(iters):
                self.translate(data, n_best=1)
            dt = time.perf_counter() - t0
            sps = (iters * bs) / dt if dt > 0 else 0.0
            results.append((bs, sps))
        return results

    # -------------------- Internal helpers --------------------
    def _quality_presets(self, quality: str) -> Tuple[int, str]:
        q = (quality or "balanced").lower()
        if q == "fast":
            # Greedy decoding
            return 1, ("int8_float16" if self.device == "cuda" else "int8")
        if q == "best":
            return 6, ("float16" if self.device == "cuda" else "int8")
        # balanced
        return 4, ("int8_float16" if self.device == "cuda" else "int8")

    def _resolve_quality(self, quality: Optional[str]) -> Tuple[int, str]:
        if quality is None:
            return self.beam_size, self.compute_type
        beam, compute = self._quality_presets(quality)
        return beam, compute

    def _auto_device(self) -> str:
        # Prefer torch to detect GPU if available, but remain optional.
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "cuda"
        except Exception:  # pragma: no cover - optional dependency
            pass
        # Fallback heuristic using env var
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "-1"):
            return "cuda"
        return "cpu"

    def _default_cache_dir(self) -> Path:
        # Reuse OS cache dir. Allow override via CT2_CACHE_DIR environment variable.
        base = os.environ.get("CT2_CACHE_DIR")
        if base:
            return Path(base)
        xdg = os.environ.get("XDG_CACHE_HOME")
        if xdg:
            return Path(xdg) / "ct2_models"
        return Path.home() / ".cache" / "ct2_models"

    def _ensure_translator(self, compute_type: Optional[str] = None):
        if self._translator is not None:
            return self._translator

        ct2_dir = self._ensure_model().ct2_dir
        ctype = compute_type or self.compute_type

        import ctranslate2  # type: ignore

        self._translator = ctranslate2.Translator(
            str(ct2_dir),
            device=self.device,
            compute_type=ctype,
        )
        return self._translator

    def _ensure_tokenizer(self):
        if self._tokenizer is not None:
            return self._tokenizer
        paths = self._ensure_model()
        from transformers import AutoTokenizer  # type: ignore

        self._tokenizer = AutoTokenizer.from_pretrained(str(paths.hf_dir))
        return self._tokenizer

    def _ensure_model(self) -> ModelPaths:
        if self._paths is not None:
            return self._paths

        # Layout: <cache_base>/<model-slug>/{hf,ct2}/
        model_root = self.cache_base / MODEL_SLUG
        hf_dir = model_root / "hf"
        ct2_dir = model_root / "ct2"
        hf_dir.mkdir(parents=True, exist_ok=True)
        ct2_dir.mkdir(parents=True, exist_ok=True)

        # 1) Ensure HF snapshot is present
        if not self._is_hf_model_present(hf_dir):
            self._download_hf_model(hf_dir)

        # 2) Ensure CT2 conversion exists
        if not self._is_ct2_model_present(ct2_dir):
            self._convert_to_ct2(hf_dir, ct2_dir)

        self._paths = ModelPaths(hf_dir=hf_dir, ct2_dir=ct2_dir)
        return self._paths

    def _is_hf_model_present(self, hf_dir: Path) -> bool:
        # A minimal check for tokenizer and model weights
        required_files = [
            hf_dir / "config.json",
            hf_dir / "pytorch_model.bin",
            hf_dir / "tokenizer.json",
        ]
        # Some Marian models may not have tokenizer.json but have source/target spm files
        spm_alternatives = [(hf_dir / "source.spm"), (hf_dir / "target.spm")]
        if all(p.exists() for p in required_files):
            return True
        # Accept if config + spm files are present
        if (hf_dir / "config.json").exists() and all(p.exists() for p in spm_alternatives):
            return True
        return False

    def _download_hf_model(self, hf_dir: Path) -> None:
        LOGGER.info("Downloading HF model %s to %s", self.model_id, hf_dir)
        from huggingface_hub import snapshot_download  # type: ignore

        snapshot_download(self.model_id, local_dir=str(hf_dir), local_dir_use_symlinks=False)

    def _is_ct2_model_present(self, ct2_dir: Path) -> bool:
        # Check for CT2 files: model.bin or shards + config.json
        config = ct2_dir / "config.json"
        model_bin = ct2_dir / "model.bin"
        if config.exists() and model_bin.exists():
            return True
        # Sharded models have model.bin.index.json + multiple model.bin.* files
        index = ct2_dir / "model.bin.index.json"
        if config.exists() and index.exists():
            return True
        return False

    def _convert_to_ct2(self, hf_dir: Path, ct2_dir: Path) -> None:
        LOGGER.info("Converting model to CTranslate2 format at %s", ct2_dir)
        import ctranslate2  # type: ignore

        quantization = self.compute_type or ("int8_float16" if self.device == "cuda" else "int8")
        # Use the TransformersConverter which supports MarianMT
        converter = ctranslate2.converters.TransformersConverter(str(hf_dir))
        converter.convert(
            output_dir=str(ct2_dir),
            quantization=quantization,
            force=True,
        )


def benchmark_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark MarianMT (ja→zh) with CTranslate2")
    parser.add_argument("--quality", default="balanced", choices=["fast", "balanced", "best"])
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", None])
    parser.add_argument("--n-best", type=int, default=1)
    parser.add_argument("--total", type=int, default=128, help="Total samples for each batch size")
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 4, 8, 16])

    args = parser.parse_args()
    translator = MarianCT2Translator(quality=args.quality, device=args.device, n_best=args.n_best)
    translator.warmup()
    results = translator.benchmark(batch_sizes=args.batch_sizes, total_samples=args.total)

    print("Device:", translator.device)
    print("Quality:", args.quality)
    print("Batch size -> samples/sec")
    for bs, sps in results:
        print(f"{bs:>3d} -> {sps:8.2f}")


if __name__ == "__main__":  # pragma: no cover
    benchmark_cli()
