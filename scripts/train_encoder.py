#!/usr/bin/env python3
"""CLI training script for Encoder-Only Seq2Edit + Multi-Task Karaka + PEFT regimes.

Supports all 5 regimes (full_ft, lora, dora, adapter_layerwise, multitask_dpo Stage 1)
across NepBERTa, MuRIL, and IndicBERTv2 with Colab GPU auto-profiling and crash-resilient resume.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import Seq2EditMultiTaskDataset
from src.models.encoder_seq2edit import MultiTaskSeq2EditEncoder
from src.models.finetuning_factory import (
    apply_finetuning_regime,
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
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def set_seed(seed: int) -> None:
    import numpy as np  # type: ignore
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Encoder Seq2Edit Nepali Dative GEC model.")
    parser.add_argument("--base-config", type=str, default="configs/base_config.yaml")
    parser.add_argument("--exp-config", type=str, default="configs/experiments/dora.yaml")
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        choices=["nepberta", "muril", "indicbert_v2"],
        help="Override backbone key from experiment YAML.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore

    base_cfg = load_yaml(args.base_config)
    exp_cfg = load_yaml(args.exp_config)

    seed = args.seed if args.seed is not None else int(base_cfg["reproducibility"]["seed"])
    set_seed(seed)

    workspace = mount_drive_or_local(
        colab_root=base_cfg["paths"]["colab_drive_root"],
        local_root=base_cfg["paths"]["local_root"],
    )
    gpu_profile = profile_gpu(seq2seq=False)
    print(f"[train_encoder] GPU Profile: {gpu_profile.to_dict()}")

    backbone_key = args.backbone or exp_cfg["model"]["backbone_key"]
    model_id = base_cfg["backbones"]["encoder"][backbone_key]
    regime = exp_cfg["regime"]
    run_name = f"encoder_{backbone_key}_{regime}_seed{seed}"

    ckpt_dir = workspace / base_cfg["paths"]["checkpoints_subdir"] / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger(
        log_dir=workspace / base_cfg["paths"]["logs_subdir"],
        experiment_name=run_name,
        csv_filename=base_cfg["logging"]["csv_log_filename"],
        use_wandb=bool(base_cfg["logging"]["use_wandb"]),
        wandb_project=base_cfg["logging"]["wandb_project"],
        config={"base": base_cfg, "exp": exp_cfg, "gpu": gpu_profile.to_dict()},
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, do_lower_case=False, strip_accents=False, use_fast=True
    )
    safety = assert_tokenizer_devanagari_safe(tokenizer)
    print(f"[train_encoder] Tokenizer safety check passed: {safety}")

    data_dir = workspace / base_cfg["paths"]["data_subdir"]
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "validation.jsonl")

    with (Path(base_cfg["paths"]["lexicons_dir"]) / "pronoun_oblique_map.json").open(
        "r", encoding="utf-8"
    ) as fh:
        oblique_map = json.load(fh)["erroneous_to_correct"]

    max_len = int(base_cfg["dataset"]["max_seq_length"])
    train_ds = Seq2EditMultiTaskDataset(
        train_rows, tokenizer, max_length=max_len, oblique_err_to_corr=oblique_map
    )
    val_ds = Seq2EditMultiTaskDataset(
        val_rows, tokenizer, max_length=max_len, oblique_err_to_corr=oblique_map
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=gpu_profile.per_device_train_batch_size,
        shuffle=True,
        num_workers=gpu_profile.dataloader_num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=gpu_profile.per_device_eval_batch_size,
        shuffle=False,
        num_workers=gpu_profile.dataloader_num_workers,
    )

    train_cfg = exp_cfg.get("training", exp_cfg.get("stage1_sft", {}))
    model = MultiTaskSeq2EditEncoder.from_pretrained_backbone(
        model_id,
        use_karaka_head=bool(exp_cfg["model"].get("use_karaka_head", True)),
        use_ged_gate=bool(exp_cfg["model"].get("use_ged_gate", True)),
        focal_gamma=float(train_cfg.get("focal_loss_gamma", 2.0)),
        karaka_loss_weight=float(
            train_cfg.get("karaka_loss_weight", base_cfg["training_defaults"]["karaka_loss_weight"])
        ),
        ged_loss_weight=float(
            train_cfg.get("ged_loss_weight", base_cfg["training_defaults"]["ged_loss_weight"])
        ),
    )
    model = apply_finetuning_regime(
        model, regime=regime, paradigm="encoder", peft_cfg=exp_cfg.get("peft", {})
    )
    param_stats = summarize_trainable_parameters(model)
    print(f"[train_encoder] Parameter Stats ({run_name}): {param_stats}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    epochs = args.epochs or int(train_cfg.get("num_train_epochs", 5))
    lr = float(train_cfg.get("learning_rate", 3e-5))
    grad_accum = gpu_profile.gradient_accumulation_steps
    total_steps = max(1, (len(train_loader) // grad_accum) * epochs)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(train_cfg.get("warmup_ratio", 0.1))),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=gpu_profile.fp16)

    start_step = 0
    latest_ckpt = find_latest_checkpoint(ckpt_dir)
    if latest_ckpt and base_cfg["training_defaults"]["resume_from_checkpoint"]:
        state_path = Path(latest_ckpt) / "trainer_state.pt"
        if state_path.exists():
            ckpt = torch.load(state_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt.get("global_step", 0))
            print(f"[train_encoder] Resumed from {latest_ckpt} at step {start_step}")

    save_steps = int(base_cfg["training_defaults"]["save_steps"])
    global_step = start_step
    amp_dtype = torch.bfloat16 if gpu_profile.bf16 else torch.float16

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(gpu_profile.fp16 or gpu_profile.bf16),
            ):
                out = model(**batch)
                loss = out.loss / grad_accum

            scaler.scale(loss).backward()
            if (batch_idx + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 50 == 0:
                    logger.log({"epoch": epoch + 1, **out.loss_breakdown}, step=global_step)

                if global_step % save_steps == 0:
                    step_dir = ckpt_dir / f"checkpoint-{global_step}"
                    step_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "global_step": global_step,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "param_stats": param_stats,
                        },
                        step_dir / "trainer_state.pt",
                    )

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        # End-of-epoch validation loss
        model.eval()
        val_losses = []
        with torch.no_grad():
            for vbatch in val_loader:
                vbatch = {k: v.to(device) for k, v in vbatch.items()}
                vout = model(**vbatch)
                if vout.loss is not None:
                    val_losses.append(float(vout.loss.item()))
        mean_val = sum(val_losses) / max(1, len(val_losses))
        logger.log({"epoch": epoch + 1, "val_loss": round(mean_val, 5)}, step=global_step)
        print(f"[train_encoder] Epoch {epoch + 1}/{epochs} | val_loss={mean_val:.4f}")

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_path = ckpt_dir / "final_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "param_stats": param_stats}, final_path)
    tokenizer.save_pretrained(ckpt_dir / "tokenizer")
    logger.finish()
    print(f"[train_encoder] Saved final checkpoint to {final_path}")


if __name__ == "__main__":
    main()
