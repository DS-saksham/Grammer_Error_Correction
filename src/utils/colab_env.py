"""Google Colab environment helper: Drive mounting, GPU VRAM auto-scaler, and crash-resilient resume."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class GPUProfile:
    """Hardware-aware training hyperparameters tuned for Colab T4 / L4 / A100 / CPU."""

    device_name: str
    vram_gb: float
    is_cuda: bool
    fp16: bool
    bf16: bool
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    gradient_checkpointing: bool
    dataloader_num_workers: int
    tier: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_colab() -> bool:
    """Return True if running inside Google Colab."""
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ


def mount_drive_or_local(
    colab_root: str = "/content/drive/MyDrive/nepali_dative_gec",
    local_root: str = "./outputs/nepali_dative_gec",
) -> Path:
    """Mount Google Drive if on Colab, else create and return a local workspace directory."""
    if is_colab():
        try:
            from google.colab import drive  # type: ignore

            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive", force_remount=False)
            root = Path(colab_root)
        except Exception:
            root = Path(local_root)
    else:
        root = Path(local_root)

    for sub in ("data", "checkpoints", "logs", "results"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def profile_gpu(seq2seq: bool = False) -> GPUProfile:
    """Detect GPU hardware (T4, L4, A100, or CPU) and return OOM-safe training settings."""
    try:
        import torch

        if not torch.cuda.is_available():
            return GPUProfile(
                device_name="CPU",
                vram_gb=0.0,
                is_cuda=False,
                fp16=False,
                bf16=False,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=8,
                gradient_accumulation_steps=4,
                gradient_checkpointing=False,
                dataloader_num_workers=0,
                tier="cpu",
            )

        props = torch.cuda.get_device_properties(0)
        name = props.name
        vram_gb = round(props.total_memory / (1024**3), 2)
        bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except ImportError:
        return GPUProfile(
            device_name="CPU (torch not installed)",
            vram_gb=0.0,
            is_cuda=False,
            fp16=False,
            bf16=False,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=4,
            gradient_checkpointing=False,
            dataloader_num_workers=0,
            tier="cpu",
        )

    upper = name.upper()
    if "A100" in upper or "H100" in upper or vram_gb >= 36.0:
        return GPUProfile(
            device_name=name,
            vram_gb=vram_gb,
            is_cuda=True,
            fp16=False,
            bf16=bf16_supported,
            per_device_train_batch_size=32 if seq2seq else 64,
            per_device_eval_batch_size=64,
            gradient_accumulation_steps=1,
            gradient_checkpointing=seq2seq,
            dataloader_num_workers=4,
            tier="a100_high_vram",
        )

    if "L4" in upper or "A10" in upper or vram_gb >= 20.0:
        return GPUProfile(
            device_name=name,
            vram_gb=vram_gb,
            is_cuda=True,
            fp16=not bf16_supported,
            bf16=bf16_supported,
            per_device_train_batch_size=16 if seq2seq else 32,
            per_device_eval_batch_size=32,
            gradient_accumulation_steps=2 if seq2seq else 1,
            gradient_checkpointing=True,
            dataloader_num_workers=2,
            tier="l4_mid_vram",
        )

    # Default: Tesla T4 (15GB VRAM) or smaller consumer GPUs
    return GPUProfile(
        device_name=name,
        vram_gb=vram_gb,
        is_cuda=True,
        fp16=True,
        bf16=False,
        per_device_train_batch_size=8 if seq2seq else 16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4 if seq2seq else 2,
        gradient_checkpointing=True,
        dataloader_num_workers=2,
        tier="t4_15gb",
    )


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Optional[str]:
    """Locate the highest-step Hugging Face checkpoint directory for crash-resilient resume."""
    root = Path(checkpoint_dir)
    if not root.exists():
        return None
    pattern = re.compile(r"^checkpoint-(\d+)$")
    candidates = []
    for child in root.iterdir():
        if child.is_dir():
            match = pattern.match(child.name)
            if match:
                candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return str(candidates[-1][1])


class ExperimentLogger:
    """Dual CSV (Drive/local) + optional Weights & Biases logger with offline fallback."""

    def __init__(
        self,
        log_dir: str | Path,
        experiment_name: str,
        csv_filename: str = "training_metrics.csv",
        use_wandb: bool = False,
        wandb_project: str = "nepali-sampradana-gec",
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / csv_filename
        self.experiment_name = experiment_name
        self._wandb_run = None

        if use_wandb:
            try:
                import wandb  # type: ignore

                mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
                self._wandb_run = wandb.init(
                    project=wandb_project,
                    name=experiment_name,
                    config=config or {},
                    mode=mode,
                    reinit=True,
                )
            except Exception:
                self._wandb_run = None

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Append metrics row to CSV and forward to W&B if active."""
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": self.experiment_name,
            "step": step if step is not None else "",
            **metrics,
        }
        file_exists = self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        if self._wandb_run is not None:
            try:
                self._wandb_run.log(metrics, step=step)
            except Exception:
                pass

    def finish(self) -> None:
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass
