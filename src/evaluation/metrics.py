"""Additional Q1 GEC metrics: GLEU, Clean-Text FPR, Inference Latency (ms), VRAM & Param stats."""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Sequence, Tuple

from src.utils.devanagari_utils import nepali_word_tokenize, normalize_nfc


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def compute_gleu(
    sources: Sequence[str],
    predictions: Sequence[str],
    references: Sequence[str],
    max_n: int = 4,
    weight_penalty: float = 1.0,
) -> float:
    """Compute corpus-level GLEU (Napoles et al., 2015) for Grammatical Error Correction.

    Rewards n-grams in the hypothesis matching the reference while penalizing n-grams
    copied erroneously from the source that do not appear in the reference.
    """
    if not (len(sources) == len(predictions) == len(references)):
        raise ValueError("sources, predictions, and references must have equal length.")
    if not sources:
        return 0.0

    log_prec_sum = 0.0
    total_hyp_len = 0
    total_ref_len = 0

    for src, hyp, ref in zip(sources, predictions, references):
        total_hyp_len += len(nepali_word_tokenize(normalize_nfc(hyp)))
        total_ref_len += len(nepali_word_tokenize(normalize_nfc(ref)))

    for n in range(1, max_n + 1):
        numerator = 0.0
        denominator = 0.0
        for src, hyp, ref in zip(sources, predictions, references):
            s_toks = nepali_word_tokenize(normalize_nfc(src))
            h_toks = nepali_word_tokenize(normalize_nfc(hyp))
            r_toks = nepali_word_tokenize(normalize_nfc(ref))

            s_ng = _ngrams(s_toks, n)
            h_ng = _ngrams(h_toks, n)
            r_ng = _ngrams(r_toks, n)

            # Standard GLEU modified precision: matches(H, R) - weight * matches(H, S \ R)
            h_and_r = sum((h_ng & r_ng).values())
            s_not_r = s_ng - r_ng
            h_and_s_not_r = sum((h_ng & s_not_r).values())

            numerator += max(0.0, h_and_r - weight_penalty * h_and_s_not_r)
            denominator += max(0, sum(h_ng.values()))

        # Smooth with epsilon to avoid log(0)
        prec_n = (numerator + 1e-6) / (denominator + 1e-6) if denominator > 0 else 1.0
        log_prec_sum += math.log(max(prec_n, 1e-12)) / max_n

    bp = 1.0 if total_hyp_len >= total_ref_len else math.exp(1.0 - total_ref_len / max(1, total_hyp_len))
    return round(bp * math.exp(log_prec_sum), 6)


def compute_clean_text_fpr(
    sources: Sequence[str],
    predictions: Sequence[str],
    references: Sequence[str],
) -> Dict[str, Any]:
    """Compute False Positive Rate on clean control sentences (where source == reference).

    Target threshold for our DPO/GED-gated system: FPR < 2.0% (0.02).
    """
    clean_total = 0
    overcorrected = 0
    for src, pred, ref in zip(sources, predictions, references):
        s = normalize_nfc(src)
        p = normalize_nfc(pred)
        r = normalize_nfc(ref)
        if s == r:
            clean_total += 1
            if p != s:
                overcorrected += 1

    fpr = (overcorrected / clean_total) if clean_total > 0 else 0.0
    return {
        "clean_total": clean_total,
        "overcorrected": overcorrected,
        "clean_text_fpr": round(fpr, 6),
        "clean_text_fpr_pct": round(fpr * 100.0, 2),
        "passes_2pct_target": fpr < 0.02,
    }


def compute_sentence_exact_match(
    predictions: Sequence[str], references: Sequence[str]
) -> float:
    """Compute exact NFC-normalized sentence match accuracy."""
    if not predictions:
        return 0.0
    hits = sum(
        1 for p, r in zip(predictions, references) if normalize_nfc(p) == normalize_nfc(r)
    )
    return round(hits / len(predictions), 6)


def measure_inference_latency_ms(
    predict_fn: Callable[[str], str],
    sample_sentences: Sequence[str],
    warmup: int = 2,
) -> Dict[str, float]:
    """Measure per-sentence inference latency (mean and p95 in milliseconds)."""
    if not sample_sentences:
        return {"mean_ms": 0.0, "p95_ms": 0.0}

    for s in sample_sentences[: min(warmup, len(sample_sentences))]:
        predict_fn(s)

    latencies: List[float] = []
    for s in sample_sentences:
        t0 = time.perf_counter()
        predict_fn(s)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    latencies.sort()
    mean_ms = sum(latencies) / len(latencies)
    p95_idx = min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)
    return {
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(latencies[p95_idx], 3),
    }


def collect_efficiency_stats(model: Any) -> Dict[str, Any]:
    """Collect trainable parameter count, percentage, and peak CUDA VRAM (MB) if available."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0

    peak_vram_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except ImportError:
        pass

    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
        "peak_vram_mb": peak_vram_mb,
    }
