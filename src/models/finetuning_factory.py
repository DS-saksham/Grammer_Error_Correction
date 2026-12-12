"""Unified Fine-Tuning & PEFT Factory supporting five regimes under identical splits & seeds.

Regimes:
1. full_ft           : Standard full fine-tuning (all parameters updated).
2. lora              : Low-Rank Adaptation (peft.LoraConfig, r=16, alpha=32, dropout=0.05).
3. dora              : Weight-Decomposed LoRA (use_dora=True) isolating directional morphological updates.
4. adapter_layerwise : Freeze bottom 6 morphological/script layers, unfreeze top layers with Bottleneck Adapters.
5. multitask_dpo     : Stage-1 Multi-Task Karaka SFT (with DoRA/LoRA) + Stage-2 TRL DPO/ORPO preference alignment.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

VALID_REGIMES = ("full_ft", "lora", "dora", "adapter_layerwise", "multitask_dpo")

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


if nn is not None:

    class BottleneckAdapter(nn.Module):
        """Lightweight residual Houlsby-style bottleneck adapter: Down -> GELU -> Dropout -> Up + Residual."""

        def __init__(
            self,
            hidden_size: int,
            bottleneck_dim: int = 64,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.down_proj = nn.Linear(hidden_size, bottleneck_dim)
            self.activation = nn.GELU()
            self.dropout = nn.Dropout(dropout)
            self.up_proj = nn.Linear(bottleneck_dim, hidden_size)
            # Near-identity initialization so adapter starts without disrupting pre-trained features
            nn.init.normal_(self.down_proj.weight, std=1e-2)
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.up_proj.bias)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            residual = hidden_states
            x = self.down_proj(hidden_states)
            x = self.activation(x)
            x = self.dropout(x)
            x = self.up_proj(x)
            return residual + x


    class AdapterWrappedLayer(nn.Module):
        """Wraps a Transformer encoder/decoder block to apply a BottleneckAdapter to its hidden output."""

        def __init__(
            self,
            layer: nn.Module,
            hidden_size: int,
            bottleneck_dim: int = 64,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.layer = layer
            self.adapter = BottleneckAdapter(hidden_size, bottleneck_dim, dropout)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            outputs = self.layer(*args, **kwargs)
            if isinstance(outputs, tuple):
                adapted = self.adapter(outputs[0])
                return (adapted,) + outputs[1:]
            return self.adapter(outputs)


def _find_transformer_layers(model: Any) -> Optional[Any]:
    """Locate the ModuleList of transformer blocks for BERT/MuRIL/NepBERTa/IndicBERT/BART/T5."""
    candidate_paths = (
        ("encoder", "encoder", "layer"),          # MultiTaskSeq2EditEncoder -> BertModel -> BertEncoder -> layer
        ("encoder", "layer"),                     # BertModel / RobertaModel / Albert
        ("model", "encoder", "layers"),           # IndicBART / MBart
        ("encoder", "block"),                     # mT5 encoder
        ("layers",),
    )
    for path in candidate_paths:
        curr = model
        found = True
        for attr in path:
            if hasattr(curr, attr):
                curr = getattr(curr, attr)
            else:
                found = False
                break
        if found and isinstance(curr, nn.ModuleList) and len(curr) > 0:
            return curr
    return None


def _detect_target_linear_modules(
    model: Any, preferred: Sequence[str]
) -> List[str]:
    """Return subset of preferred Linear leaf names that actually exist in `model`."""
    present = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in preferred:
                present.add(leaf)
    return sorted(present)


def summarize_trainable_parameters(model: Any) -> Dict[str, Any]:
    """Compute total parameters, trainable parameters, percentage, and estimated FP16 memory (MB)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    fp16_mb = round((total * 2) / (1024**2), 2)
    trainable_fp16_mb = round((trainable * 2) / (1024**2), 2)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
        "total_fp16_mb": fp16_mb,
        "trainable_fp16_mb": trainable_fp16_mb,
    }


def apply_finetuning_regime(
    model: Any,
    regime: str,
    paradigm: str = "encoder",
    peft_cfg: Optional[Dict[str, Any]] = None,
) -> Any:
    """Configure a PyTorch/HF model for one of the 5 fine-tuning regimes."""
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unsupported regime '{regime}'. Choose from {VALID_REGIMES}.")
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for apply_finetuning_regime.")

    cfg = peft_cfg or {}

    if regime == "full_ft":
        for param in model.parameters():
            param.requires_grad = True
        return model

    if regime == "adapter_layerwise":
        freeze_n = int(cfg.get("freeze_bottom_n_layers", 6))
        freeze_emb = bool(cfg.get("freeze_embeddings", True))
        bottleneck_dim = int(cfg.get("adapter_bottleneck_dim", 64))
        adapter_dropout = float(cfg.get("adapter_dropout", 0.1))

        # Freeze embeddings if present
        if freeze_emb:
            for name, param in model.named_parameters():
                if "embeddings" in name or "embed_tokens" in name or "shared" in name:
                    param.requires_grad = False

        layers = _find_transformer_layers(model)
        if layers is not None:
            hidden_size = getattr(model, "hidden_size", None)
            if hidden_size is None and hasattr(model, "config"):
                hidden_size = getattr(
                    model.config, "hidden_size", getattr(model.config, "d_model", 768)
                )
            hidden_size = int(hidden_size or 768)

            for idx in range(len(layers)):
                if idx < freeze_n:
                    for param in layers[idx].parameters():
                        param.requires_grad = False
                else:
                    for param in layers[idx].parameters():
                        param.requires_grad = True
                    layers[idx] = AdapterWrappedLayer(
                        layers[idx],
                        hidden_size=hidden_size,
                        bottleneck_dim=bottleneck_dim,
                        dropout=adapter_dropout,
                    )

        # Ensure task heads remain trainable
        for head_attr in ("edit_head", "karaka_head", "ged_gate", "lm_head"):
            head = getattr(model, head_attr, None)
            if head is not None:
                for param in head.parameters():
                    param.requires_grad = True
        return model

    # Regimes using PEFT LoRA / DoRA (including Stage-1 of multitask_dpo)
    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore

    use_dora = regime == "dora" or bool(cfg.get("use_dora", regime == "multitask_dpo"))
    r = int(cfg.get("r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    bias = str(cfg.get("bias", "none"))

    if paradigm == "seq2seq":
        preferred = cfg.get(
            "target_modules_seq2seq",
            ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2", "q", "k", "v", "o", "wi_0", "wi_1", "wo"],
        )
        target_modules = _detect_target_linear_modules(model, preferred) or ["q_proj", "v_proj"]
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_dora=use_dora,
            bias=bias,
            target_modules=target_modules,
        )
        return get_peft_model(model, lora_config)

    # Encoder Seq2Edit: apply PEFT directly to model.encoder so custom multi-task heads stay intact
    target_root = getattr(model, "encoder", model)
    preferred = cfg.get("target_modules_encoder", ["query", "key", "value", "dense"])
    target_modules = _detect_target_linear_modules(target_root, preferred) or ["query", "value"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_dora=use_dora,
        bias=bias,
        target_modules=target_modules,
    )
    peft_encoder = get_peft_model(target_root, lora_config)

    if hasattr(model, "encoder"):
        model.encoder = peft_encoder
        for head_attr in ("edit_head", "karaka_head", "ged_gate"):
            head = getattr(model, head_attr, None)
            if head is not None:
                for param in head.parameters():
                    param.requires_grad = True
        return model

    return peft_encoder


def build_preference_trainer(
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Optional[Any],
    output_dir: str,
    algorithm: str = "dpo",
    beta: float = 0.1,
    learning_rate: float = 5e-5,
    num_train_epochs: int = 2,
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    fp16: bool = False,
    bf16: bool = False,
) -> Any:
    """Build Stage-2 TRL DPOTrainer or ORPOTrainer to penalize overcorrection (FPR < 2%)."""
    algo = algorithm.lower()
    if algo == "orpo":
        from trl import ORPOConfig, ORPOTrainer  # type: ignore

        config = ORPOConfig(
            output_dir=output_dir,
            beta=beta,
            learning_rate=learning_rate,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            fp16=fp16,
            bf16=bf16,
            save_steps=500,
            save_total_limit=2,
            logging_steps=50,
            remove_unused_columns=False,
        )
        return ORPOTrainer(
            model=model,
            args=config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    from trl import DPOConfig, DPOTrainer  # type: ignore

    config = DPOConfig(
        output_dir=output_dir,
        beta=beta,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        fp16=fp16,
        bf16=bf16,
        save_steps=500,
        save_total_limit=2,
        logging_steps=50,
        remove_unused_columns=False,
    )
    return DPOTrainer(
        model=model,
        ref_model=None,  # PEFT implicit reference model saves ~50% VRAM on Colab T4
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
