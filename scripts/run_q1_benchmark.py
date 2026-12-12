#!/usr/bin/env python3
"""Q1 Benchmark Runner: Evaluates predictions on NepSampradana-Gold & exports LaTeX + Markdown tables.

Evaluates:
- Span-level Precision, Recall, and F0.5 overall and across all 4 Sampradana Karaka subtypes.
- Corpus GLEU and Clean-Text False Positive Rate (FPR, target < 2%).
- Paired Bootstrap Resampling (1,000 resamples) & McNemar's test (p < 0.01).
- Publication-ready Markdown and LaTeX (booktabs) tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.karaka_errant import KarakaErrantScorer
from src.evaluation.metrics import (
    compute_clean_text_fpr,
    compute_gleu,
    measure_inference_latency_ms,
)
from src.evaluation.statistical_tests import (
    format_results_latex,
    format_results_markdown,
    mcnemar_test,
    paired_bootstrap_resampling,
)
from src.models.dative_morph_postprocessor import DativeMorphPostprocessor
from src.utils.colab_env import mount_drive_or_local


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Q1 benchmark on NepSampradana-Gold.")
    parser.add_argument("--base-config", type=str, default="configs/base_config.yaml")
    parser.add_argument(
        "--predictions-dir",
        type=str,
        default=None,
        help="Optional directory of *.predictions.jsonl files produced by trained checkpoints.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.base_config)
    workspace = mount_drive_or_local(
        colab_root=cfg["paths"]["colab_drive_root"],
        local_root=cfg["paths"]["local_root"],
    )
    data_dir = workspace / cfg["paths"]["data_subdir"]
    results_dir = workspace / cfg["paths"]["results_subdir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    gold_path = data_dir / cfg["dataset"]["gold_benchmark"]["filename_jsonl"]
    if not gold_path.exists():
        raise FileNotFoundError(
            f"Gold benchmark not found at {gold_path}. Run scripts/prepare_data.py first."
        )

    gold_rows = load_jsonl(gold_path)
    sources = [r["source"] for r in gold_rows]
    references = [r["target"] for r in gold_rows]

    scorer = KarakaErrantScorer(lexicon_dir=cfg["paths"]["lexicons_dir"])
    postprocessor = DativeMorphPostprocessor(lexicon_dir=cfg["paths"]["lexicons_dir"])

    # Always benchmark (1) Identity / No-Edit Baseline and (2) Deterministic Morph Postprocessor
    systems: Dict[str, Dict[str, Any]] = {}
    identity_preds = list(sources)
    morph_latency = measure_inference_latency_ms(postprocessor, sources[: min(100, len(sources))])
    morph_preds = [postprocessor(s) for s in sources]

    systems["Identity_NoEdit"] = {
        "model": "Identity",
        "regime": "no_edit",
        "predictions": identity_preds,
        "trainable_pct": 0.0,
        "latency_ms": 0.0,
    }
    systems["Deterministic_Morph"] = {
        "model": "MorphRule",
        "regime": "deterministic",
        "predictions": morph_preds,
        "trainable_pct": 0.0,
        "latency_ms": morph_latency["mean_ms"],
    }

    if args.predictions_dir:
        pred_dir = Path(args.predictions_dir)
        for pfile in sorted(pred_dir.glob("*.predictions.jsonl")):
            rows = load_jsonl(pfile)
            if len(rows) == len(sources):
                meta_name = pfile.stem.replace(".predictions", "")
                systems[meta_name] = {
                    "model": rows[0].get("model", meta_name),
                    "regime": rows[0].get("regime", "custom"),
                    "predictions": [r["prediction"] for r in rows],
                    "trainable_pct": float(rows[0].get("trainable_pct", 0.0)),
                    "latency_ms": float(rows[0].get("latency_ms", 0.0)),
                }

    summary_rows: List[Dict[str, Any]] = []
    detailed_report: Dict[str, Any] = {"systems": {}, "significance_tests": {}}

    for sys_name, entry in systems.items():
        preds = entry["predictions"]
        errant = scorer.evaluate(sources, preds, references, beta=float(cfg["evaluation"]["f_beta"]))
        gleu = compute_gleu(sources, preds, references)
        fpr = compute_clean_text_fpr(sources, preds, references)

        detailed_report["systems"][sys_name] = {
            "errant": errant,
            "gleu": gleu,
            "clean_fpr": fpr,
            "trainable_pct": entry["trainable_pct"],
            "latency_ms": entry["latency_ms"],
        }
        summary_rows.append(
            {
                "model": entry["model"],
                "regime": entry["regime"],
                "precision": errant["overall"]["precision"],
                "recall": errant["overall"]["recall"],
                "f0_5": errant["overall"]["f0_5"],
                "gleu": gleu,
                "clean_fpr_pct": fpr["clean_text_fpr_pct"],
                "trainable_pct": entry["trainable_pct"],
                "latency_ms": entry["latency_ms"],
            }
        )

    # Paired significance tests against Identity_NoEdit baseline
    f05_fn = lambda s, p, r: scorer.evaluate(s, p, r, beta=0.5)["overall"]["f0_5"]
    for sys_name, entry in systems.items():
        if sys_name == "Identity_NoEdit":
            continue
        boot = paired_bootstrap_resampling(
            sources,
            identity_preds,
            entry["predictions"],
            references,
            score_fn=f05_fn,
            n_resamples=int(cfg["evaluation"]["bootstrap_resamples"]),
            alpha=float(cfg["evaluation"]["significance_alpha"]),
            seed=int(cfg["reproducibility"]["seed"]),
        )
        mcn = mcnemar_test(
            identity_preds,
            entry["predictions"],
            references,
            alpha=float(cfg["evaluation"]["significance_alpha"]),
        )
        detailed_report["significance_tests"][f"{sys_name}_vs_Identity"] = {
            "paired_bootstrap": boot,
            "mcnemar": mcn,
        }

    md_table = format_results_markdown(summary_rows)
    latex_table = format_results_latex(summary_rows)

    (results_dir / "q1_benchmark_report.json").write_text(
        json.dumps(detailed_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (results_dir / "q1_benchmark_table.md").write_text(md_table + "\n", encoding="utf-8")
    (results_dir / "q1_benchmark_table.tex").write_text(latex_table + "\n", encoding="utf-8")

    print("\n" + md_table + "\n")
    print(f"[run_q1_benchmark] Wrote reports to {results_dir}")


if __name__ == "__main__":
    main()
