"""Statistical significance testing (Paired Bootstrap & McNemar's test, p < 0.01) & Q1 LaTeX tables."""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Sequence

from src.utils.devanagari_utils import normalize_nfc


def paired_bootstrap_resampling(
    sources: Sequence[str],
    preds_a: Sequence[str],
    preds_b: Sequence[str],
    references: Sequence[str],
    score_fn: Callable[[Sequence[str], Sequence[str], Sequence[str]], float],
    n_resamples: int = 1000,
    alpha: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-sided Paired Bootstrap Resampling test comparing System B vs. System A.

    Tests H0: score(B) == score(A) with significance threshold alpha (default 0.01).
    """
    n = len(sources)
    if not (n == len(preds_a) == len(preds_b) == len(references)):
        raise ValueError("All input sequences must have identical length.")
    if n == 0:
        raise ValueError("Cannot run paired bootstrap on empty sequences.")

    score_a = float(score_fn(sources, preds_a, references))
    score_b = float(score_fn(sources, preds_b, references))
    observed_delta = score_b - score_a

    rng = random.Random(seed)
    deltas: List[float] = []
    wins_b = 0
    wins_a = 0

    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        s_sub = [sources[i] for i in idxs]
        a_sub = [preds_a[i] for i in idxs]
        b_sub = [preds_b[i] for i in idxs]
        r_sub = [references[i] for i in idxs]

        sa = float(score_fn(s_sub, a_sub, r_sub))
        sb = float(score_fn(s_sub, b_sub, r_sub))
        diff = sb - sa
        deltas.append(diff)
        if diff > 0:
            wins_b += 1
        elif diff < 0:
            wins_a += 1

    deltas.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)

    # Two-sided bootstrap p-value
    if observed_delta >= 0:
        p_one_sided = (sum(1 for d in deltas if d <= 0) + 1) / (n_resamples + 1)
    else:
        p_one_sided = (sum(1 for d in deltas if d >= 0) + 1) / (n_resamples + 1)
    p_value = min(1.0, 2.0 * p_one_sided)

    return {
        "score_a": round(score_a, 6),
        "score_b": round(score_b, 6),
        "delta_b_minus_a": round(observed_delta, 6),
        "ci_low": round(deltas[lo_idx], 6),
        "ci_high": round(deltas[hi_idx], 6),
        "p_value": round(p_value, 6),
        "alpha": alpha,
        "significant": p_value < alpha,
        "n_resamples": n_resamples,
        "b_win_rate": round(wins_b / n_resamples, 4),
    }


def _exact_binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for p=0.5 (used in exact McNemar's test)."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mcnemar_test(
    preds_a: Sequence[str],
    preds_b: Sequence[str],
    references: Sequence[str],
    alpha: float = 0.01,
) -> Dict[str, Any]:
    """McNemar's test on sentence-level exact match outcomes between System A and System B.

    Uses exact binomial test when discordant pairs (b + c) < 25, else continuity-corrected chi2.
    """
    if not (len(preds_a) == len(preds_b) == len(references)):
        raise ValueError("preds_a, preds_b, and references must have equal length.")

    a_only = 0  # b: A correct, B incorrect
    b_only = 0  # c: A incorrect, B correct
    both_correct = 0
    both_wrong = 0

    for pa, pb, ref in zip(preds_a, preds_b, references):
        r = normalize_nfc(ref)
        ok_a = normalize_nfc(pa) == r
        ok_b = normalize_nfc(pb) == r
        if ok_a and ok_b:
            both_correct += 1
        elif ok_a and not ok_b:
            a_only += 1
        elif not ok_a and ok_b:
            b_only += 1
        else:
            both_wrong += 1

    discordant = a_only + b_only
    if discordant == 0:
        return {
            "a_only_correct": a_only,
            "b_only_correct": b_only,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_binomial",
            "alpha": alpha,
            "significant": False,
        }

    if discordant < 25:
        p_val = _exact_binomial_two_sided_p(min(a_only, b_only), discordant)
        stat = float(min(a_only, b_only))
        method = "exact_binomial"
    else:
        # Edwards continuity-corrected McNemar chi-square (df=1)
        stat = ((abs(a_only - b_only) - 1.0) ** 2) / discordant
        # For chi2 with df=1, survival function SF(x) = erfc(sqrt(x / 2))
        p_val = math.erfc(math.sqrt(max(0.0, stat) / 2.0))
        method = "chi2_continuity_corrected"

    return {
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "statistic": round(stat, 6),
        "p_value": round(p_val, 6),
        "method": method,
        "alpha": alpha,
        "significant": p_val < alpha,
    }


def format_results_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    """Format Q1 benchmark results into a clean Markdown table."""
    headers = [
        "Model",
        "Regime",
        "P",
        "R",
        "F0.5",
        "GLEU",
        "Clean FPR (%)",
        "Trainable (%)",
        "Latency (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['regime']} | {r['precision']:.3f} | {r['recall']:.3f} "
            f"| {r['f0_5']:.3f} | {r['gleu']:.3f} | {r['clean_fpr_pct']:.2f} "
            f"| {r['trainable_pct']:.2f} | {r['latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def format_results_latex(
    rows: Sequence[Dict[str, Any]],
    caption: str = "Evaluation of Fine-Tuning Regimes on NepSampradana-Gold.",
    label: str = "tab:nepsampradana_main",
) -> str:
    """Export publication-ready Q1 LaTeX booktabs table."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Regime} & \textbf{P} & \textbf{R} & \textbf{$\text{F}_{0.5}$} & \textbf{GLEU} & \textbf{FPR (\%)} & \textbf{Params (\%)} & \textbf{ms/sent} \\",
        r"\midrule",
    ]
    for r in rows:
        model_esc = str(r["model"]).replace("_", r"\_")
        regime_esc = str(r["regime"]).replace("_", r"\_")
        lines.append(
            f"{model_esc} & {regime_esc} & {r['precision']:.3f} & {r['recall']:.3f} & "
            f"\\textbf{{{r['f0_5']:.3f}}} & {r['gleu']:.3f} & {r['clean_fpr_pct']:.2f} & "
            f"{r['trainable_pct']:.2f} & {r['latency_ms']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)
