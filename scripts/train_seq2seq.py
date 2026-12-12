#!/usr/bin/env python3
"""CLI training script for Encoder-Decoder Seq2Seq (IndicBART / mT5) + PEFT + Stage-2 DPO/ORPO."""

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

from src.data.dataset import Seq2SeqGECDataset
from src.models.finetuning_factory import (
    apply_finetuning_regime,
    build_preference_trainer,
    summarize_trainable_parameters,
)
from src.utils.colab_env import (
    ExperimentLogger,
    find_latest_checkpoint,
    mount_drive_or_local,
    profile_gpu,
)
from src.utils.devanagari_utils import assert_tokenizer_devanagari_safe


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Seq2Seq (IndicBART / mT5) + PEFT + DPO.")
    parser.add_argument("--base-config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--exp-config", type=str, default="configs/experiments/multitask_dpo.yaml")
    parser.add_argument(
        "--backbone",
        type=str,
        default="indicbart",
        choices=["indicbart", "mt5_base"],
    )
    parser.add_argument("--run-dpo", action="store_true", help="Run Stage-2 DPO/ORPO preference alignment.")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    from datasets import Dataset as HFDataset  # type: ignore
    from transformers import (  # type: ignore
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    base_cfg = load_yaml(args.base_config)
    exp_cfg = load_yaml(args.exp_config)

    seed = args.seed if args.seed is not None else int(base_cfg["reproducibility"]["seed"])
    workspace = mount_drive_or_local(
        colab_root=base_cfg["paths"]["colab_drive_root"],
        local_root=base_cfg["paths"]["local_root"],
    )
    gpu_profile = profile_gpu(seq2seq=True)
    print(f"[train_seq2seq] GPU Profile: {gpu_profile.to_dict()}")

    model_id = base_cfg["backbones"]["seq2seq"][args.backbone]
    regime = exp_cfg["regime"]
    run_name = f"seq2seq_{args.backbone}_{regime}_seed{seed}"
    ckpt_dir = workspace / base_cfg["paths"]["checkpoints_subdir"] / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = ExperimentLogger(
        log_dir=workspace / base_cfg["paths"]["logs_subdir"],
        experiment_name=run_name,
        csv_filename=base_cfg["logging"]["csv_log_filename"],
        use_wandb=bool(base_cfg["logging"]["use_wandb"]),
        wandb_project=base_cfg["logging"]["wandb_project"],
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, do_lower_case=False, strip_accents=False, use_fast=True
    )
    assert_tokenizer_devanagari_safe(tokenizer)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    if gpu_profile.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model = apply_finetuning_regime(
        model, regime=regime, paradigm="seq2seq", peft_cfg=exp_cfg.get("peft", {})
    )
    param_stats = summarize_trainable_parameters(model)
    print(f"[train_seq2seq] Parameter Stats: {param_stats}")

    data_dir = workspace / base_cfg["paths"]["data_subdir"]
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "validation.jsonl")

    max_len = int(base_cfg["dataset"]["max_seq_length"])
    train_ds = Seq2SeqGECDataset(train_rows, tokenizer, max_source_length=max_len, max_target_length=max_len)
    val_ds = Seq2SeqGECDataset(val_rows, tokenizer, max_source_length=max_len, max_target_length=max_len)

    sft_cfg = exp_cfg.get("training", exp_cfg.get("stage1_sft", {}))
    sft_out_dir = str(ckpt_dir / "stage1_sft")
    training_args = Seq2SeqTrainingArguments(
        output_dir=sft_out_dir,
        num_train_epochs=float(sft_cfg.get("num_train_epochs", 5)),
        learning_rate=float(sft_cfg.get("learning_rate", 1.5e-4)),
        per_device_train_batch_size=gpu_profile.per_device_train_batch_size,
        per_device_eval_batch_size=gpu_profile.per_device_eval_batch_size,
        gradient_accumulation_steps=gpu_profile.gradient_accumulation_steps,
        fp16=gpu_profile.fp16,
        bf16=gpu_profile.bf16,
        gradient_checkpointing=gpu_profile.gradient_checkpointing,
        save_steps=int(base_cfg["training_defaults"]["save_steps"]),
        eval_strategy="steps",
        eval_steps=int(base_cfg["training_defaults"]["eval_steps"]),
        logging_steps=int(base_cfg["training_defaults"]["logging_steps"]),
        save_total_limit=int(base_cfg["training_defaults"]["save_total_limit"]),
        predict_with_generate=True,
        seed=seed,
        report_to="wandb" if base_cfg["logging"]["use_wandb"] else "none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    latest = find_latest_checkpoint(sft_out_dir)
    train_res = trainer.train(resume_from_checkpoint=latest if latest else None)
    logger.log({"stage": "sft", "train_loss": float(train_res.training_loss), **param_stats})
    trainer.save_model(str(ckpt_dir / "stage1_sft_final"))

    if args.run_dpo or regime == "multitask_dpo":
        dpo_path = data_dir / "dpo_train.jsonl"
        if dpo_path.exists():
            dpo_rows = load_jsonl(dpo_path)
            dpo_hf_ds = HFDataset.from_list(dpo_rows)
            pref_cfg = exp_cfg.get("stage2_preference", {})
            dpo_out_dir = str(ckpt_dir / "stage2_preference")
            pref_trainer = build_preference_trainer(
                model=model,
                tokenizer=tokenizer,
                train_dataset=dpo_hf_ds,
                eval_dataset=None,
                output_dir=dpo_out_dir,
                algorithm=str(pref_cfg.get("algorithm", "dpo")),
                beta=float(pref_cfg.get("beta", 0.1)),
                learning_rate=float(pref_cfg.get("learning_rate", 5e-5)),
                num_train_epochs=int(pref_cfg.get("num_train_epochs", 2)),
                per_device_train_batch_size=max(2, gpu_profile.per_device_train_batch_size // 2),
                gradient_accumulation_steps=gpu_profile.gradient_accumulation_steps * 2,
                fp16=gpu_profile.fp16,
                bf16=gpu_profile.bf16,
            )
            pref_res = pref_trainer.train()
            pref_trainer.save_model(str(ckpt_dir / "stage2_preference_final"))
            logger.log({"stage": "preference_dpo", "train_loss": float(pref_res.training_loss)})
        else:
            print(f"[train_seq2seq] Skipping DPO: {dpo_path} not found.")

    logger.finish()
    print(f"[train_seq2seq] Completed run: {run_name}")


if __name__ == "__main__":
    main()
