#!/usr/bin/env python3
"""CLI entry point for streaming Nepali Sampradana Karaka data mining and synthetic generation.

Usage:
  Colab / Full Streaming:
    python3 scripts/prepare_data.py --config configs/base_config.yaml
  Offline Local Sanity Demo:
    python3 scripts/prepare_data.py --config configs/base_config.yaml --local-demo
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

from src.data.dative_corruptor import DativeCorruptor
from src.data.dataset import build_dpo_preference_records
from src.data.sampradana_miner import (
    SampradanaMiner,
    build_stratified_splits,
    export_splits,
)
from src.utils.colab_env import mount_drive_or_local

LOCAL_DEMO_SENTENCES: List[str] = [
    "मलाई आज धेरै भोक लाग्यो।",
    "उहाँलाई हिजो राति ज्वरो आयो।",
    "बहिनीलाई नेपाली संगीत धेरै मन पर्छ।",
    "तिमीलाई यो कुरा राम्ररी थाहा छ।",
    "रामले उसलाई एउटा नयाँ किताब दियो।",
    "शिक्षकले विद्यार्थीहरूका लागि नयाँ प्रश्नपत्र बनाउनुभयो।",
    "उहाँका लागि मैले तातो चिया पकाएँ।",
    "हामीलाई देशका लागि इमानदार भएर काम गर्नुपर्छ।",
    "ऊ पढ्नका लागि काठमाडौं गयो।",
    "आमाबुबाले हामीलाई सधैँ असल बाटो देखाउनुहुन्छ।",
    "रामले भाइलाई बजारबाट बोलायो।",
    "सीताले यसलाई राम्ररी बुझिन्।",
    "मैले त्यसलाई हिजो पत्र पठाएँ।",
    "तपाईंले कसलाई यो उपहार दिनुभयो?",
    "जसलाई सहयोग चाहिन्छ, हामी मद्दत गर्छौं।",
    "मेरो लागि यो किताब धेरै उपयोगी छ।",
    "रामको लागि नयाँ कलम किनिदिएँ।",
    "गरिबहरूका लागि सरकारले विशेष राहत कार्यक्रम ल्यायो।",
    "बच्चाहरूलाई दूध खुवाउनु आवश्यक छ।",
    "गुरुले शिष्यहरूलाई नैतिक शिक्षा सिकाउनुभयो।",
]


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Nepali Sampradana Karaka GEC datasets.")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--max-clean", type=int, default=None)
    parser.add_argument("--max-diagnostic", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--local-demo",
        action="store_true",
        help="Run offline demo with built-in Nepali Sampradana sentences instead of HF streaming.",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = args.seed if args.seed is not None else int(cfg["reproducibility"]["seed"])
    workspace = mount_drive_or_local(
        colab_root=cfg["paths"]["colab_drive_root"],
        local_root=cfg["paths"]["local_root"],
    )
    data_dir = workspace / cfg["paths"]["data_subdir"]
    data_dir.mkdir(parents=True, exist_ok=True)

    miner = SampradanaMiner(lexicon_dir=cfg["paths"]["lexicons_dir"])
    if args.local_demo:
        demo_rows = [{"text": s, "label": 0} for s in LOCAL_DEMO_SENTENCES]
        clean_mined, diagnostic_errors = miner.mine_from_iterable(
            demo_rows, max_clean=100, max_diagnostic_errors=20
        )
    else:
        ds_cfg = cfg["dataset"]
        max_clean = args.max_clean or int(ds_cfg["max_clean_mined"])
        max_diag = args.max_diagnostic or int(ds_cfg["max_diagnostic_errors"])
        clean_mined, diagnostic_errors = miner.stream_huggingface_dataset(
            dataset_name=ds_cfg["hf_dataset_name"],
            split="train",
            max_clean=max_clean,
            max_diagnostic_errors=max_diag,
            min_tokens=int(ds_cfg["min_tokens"]),
            max_tokens=int(ds_cfg["max_tokens"]),
        )

    print(
        f"[prepare_data] Mined {len(clean_mined)} clean Sampradana sentences "
        f"and {len(diagnostic_errors)} diagnostic label=1 rows."
    )

    # Save diagnostic baseline error subset
    diag_path = data_dir / "diagnostic_label1_errors.jsonl"
    with diag_path.open("w", encoding="utf-8") as fh:
        for item in diagnostic_errors:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    corruptor = DativeCorruptor(lexicon_dir=cfg["paths"]["lexicons_dir"], seed=seed)
    clean_texts = [m.text for m in clean_mined]
    samples = corruptor.generate_balanced_dataset(
        clean_texts,
        clean_control_ratio=float(cfg["dataset"]["clean_control_ratio"]),
    )

    gold_cfg = cfg["dataset"]["gold_benchmark"]
    if args.local_demo:
        per_subtype, clean_gold = 2, 2
    else:
        per_subtype = int(gold_cfg["per_subtype_size"])
        clean_gold = int(gold_cfg["clean_control_size"])

    splits = build_stratified_splits(
        samples,
        gold_per_subtype=per_subtype,
        gold_clean_count=clean_gold,
        train_ratio=float(cfg["dataset"]["splits"]["train_ratio"]),
        seed=seed,
    )
    written = export_splits(
        splits,
        output_dir=data_dir,
        gold_jsonl_name=gold_cfg["filename_jsonl"],
        gold_csv_name=gold_cfg["filename_csv"],
    )

    # Export DPO preference triples for Stage-2 alignment
    dpo_train = build_dpo_preference_records(splits["train"])
    dpo_path = data_dir / "dpo_train.jsonl"
    with dpo_path.open("w", encoding="utf-8") as fh:
        for row in dpo_train:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    written["dpo_train_jsonl"] = str(dpo_path)

    print("[prepare_data] Export summary:")
    for key, val in written.items():
        print(f"  - {key}: {val}")
    print(
        f"[prepare_data] Split sizes -> train: {len(splits['train'])}, "
        f"val: {len(splits['validation'])}, gold: {len(splits['gold'])}, dpo: {len(dpo_train)}"
    )


if __name__ == "__main__":
    main()
