"""Multi-Task Encoder Seq2Edit architecture for Nepali Dative Case GEC.

Components:
1. Pre-trained Devanagari/Indic encoder backbone (NepBERTa, MuRIL, or IndicBERTv2).
2. Token-level Edit Tag Head trained with Focal Loss (gamma=2.0) to overcome ~85-90% $KEEP imbalance.
3. Auxiliary Karaka Semantic Role Head (AGENT, RECIPIENT, EXPERIENCER, PATIENT, OTHER) for Stage-1 SFT.
4. Sentence-Level GED Gate with tunable confidence threshold tau to prevent overcorrection on clean text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from src.data.dataset import (
    EDIT_TAG_LABELS,
    ID2EDIT_TAG,
    KARAKA_LABELS,
    apply_edit_tags_to_tokens,
)
from src.utils.devanagari_utils import nepali_word_tokenize, normalize_nfc

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


if nn is not None:

    class FocalLoss(nn.Module):
        """Multi-class Focal Loss: FL(p_t) = -(1 - p_t)^gamma * log(p_t) with ignore_index=-100."""

        def __init__(
            self,
            gamma: float = 2.0,
            alpha: Optional[torch.Tensor] = None,
            ignore_index: int = -100,
        ) -> None:
            super().__init__()
            self.gamma = gamma
            self.register_buffer("alpha", alpha if alpha is not None else None)
            self.ignore_index = ignore_index

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            vocab_size = logits.size(-1)
            logits_flat = logits.reshape(-1, vocab_size)
            targets_flat = targets.reshape(-1)

            valid_mask = targets_flat != self.ignore_index
            if valid_mask.sum() == 0:
                return logits.sum() * 0.0

            valid_logits = logits_flat[valid_mask]
            valid_targets = targets_flat[valid_mask]

            log_probs = F.log_softmax(valid_logits, dim=-1)
            probs = torch.exp(log_probs)
            target_log_p = log_probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1)
            target_p = probs.gather(1, valid_targets.unsqueeze(1)).squeeze(1)

            focal_weight = (1.0 - target_p).pow(self.gamma)
            if self.alpha is not None:
                focal_weight = focal_weight * self.alpha[valid_targets]

            loss = -focal_weight * target_log_p
            return loss.mean()


    @dataclass
    class MultiTaskSeq2EditOutput:
        loss: Optional[torch.Tensor]
        edit_logits: torch.Tensor
        karaka_logits: Optional[torch.Tensor]
        ged_logits: Optional[torch.Tensor]
        loss_breakdown: Dict[str, float]


    class MultiTaskSeq2EditEncoder(nn.Module):
        """Encoder-Only Seq2Edit Tagger + Auxiliary Karaka Role Head + Sentence GED Gate."""

        def __init__(
            self,
            encoder: nn.Module,
            hidden_size: int,
            num_edit_tags: int = len(EDIT_TAG_LABELS),
            num_karaka_roles: int = len(KARAKA_LABELS),
            use_karaka_head: bool = True,
            use_ged_gate: bool = True,
            dropout: float = 0.1,
            focal_gamma: float = 2.0,
            karaka_loss_weight: float = 0.35,
            ged_loss_weight: float = 0.25,
            ignore_index: int = -100,
        ) -> None:
            super().__init__()
            self.encoder = encoder
            self.hidden_size = hidden_size
            self.use_karaka_head = use_karaka_head
            self.use_ged_gate = use_ged_gate
            self.karaka_loss_weight = karaka_loss_weight
            self.ged_loss_weight = ged_loss_weight
            self.ignore_index = ignore_index

            self.dropout = nn.Dropout(dropout)
            self.edit_head = nn.Linear(hidden_size, num_edit_tags)
            self.karaka_head = (
                nn.Linear(hidden_size, num_karaka_roles) if use_karaka_head else None
            )
            self.ged_gate = nn.Linear(hidden_size, 2) if use_ged_gate else None

            self.edit_loss_fn = FocalLoss(gamma=focal_gamma, ignore_index=ignore_index)
            self.karaka_loss_fn = nn.CrossEntropyLoss(ignore_index=ignore_index)
            self.ged_loss_fn = nn.CrossEntropyLoss()

        @classmethod
        def from_pretrained_backbone(
            cls,
            model_name_or_path: str,
            use_karaka_head: bool = True,
            use_ged_gate: bool = True,
            focal_gamma: float = 2.0,
            karaka_loss_weight: float = 0.35,
            ged_loss_weight: float = 0.25,
        ) -> "MultiTaskSeq2EditEncoder":
            from transformers import AutoModel  # type: ignore

            encoder = AutoModel.from_pretrained(model_name_or_path)
            hidden_size = int(encoder.config.hidden_size)
            return cls(
                encoder=encoder,
                hidden_size=hidden_size,
                use_karaka_head=use_karaka_head,
                use_ged_gate=use_ged_gate,
                focal_gamma=focal_gamma,
                karaka_loss_weight=karaka_loss_weight,
                ged_loss_weight=ged_loss_weight,
            )

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            karaka_labels: Optional[torch.Tensor] = None,
            ged_label: Optional[torch.Tensor] = None,
            **kwargs: Any,
        ) -> MultiTaskSeq2EditOutput:
            enc_out = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )
            seq_repr = self.dropout(enc_out.last_hidden_state)
            cls_repr = seq_repr[:, 0, :]

            edit_logits = self.edit_head(seq_repr)
            karaka_logits = self.karaka_head(seq_repr) if self.karaka_head is not None else None
            ged_logits = self.ged_gate(cls_repr) if self.ged_gate is not None else None

            total_loss: Optional[torch.Tensor] = None
            breakdown: Dict[str, float] = {}

            if labels is not None:
                edit_loss = self.edit_loss_fn(edit_logits, labels)
                total_loss = edit_loss
                breakdown["edit_focal_loss"] = float(edit_loss.detach().item())

                if karaka_logits is not None and karaka_labels is not None:
                    k_loss = self.karaka_loss_fn(
                        karaka_logits.reshape(-1, karaka_logits.size(-1)),
                        karaka_labels.reshape(-1),
                    )
                    total_loss = total_loss + self.karaka_loss_weight * k_loss
                    breakdown["karaka_loss"] = float(k_loss.detach().item())

                if ged_logits is not None and ged_label is not None:
                    g_loss = self.ged_loss_fn(ged_logits, ged_label)
                    total_loss = total_loss + self.ged_loss_weight * g_loss
                    breakdown["ged_loss"] = float(g_loss.detach().item())

                breakdown["total_loss"] = float(total_loss.detach().item())

            return MultiTaskSeq2EditOutput(
                loss=total_loss,
                edit_logits=edit_logits,
                karaka_logits=karaka_logits,
                ged_logits=ged_logits,
                loss_breakdown=breakdown,
            )

        @torch.no_grad()
        def predict_sentence(
            self,
            sentence: str,
            tokenizer: Any,
            ged_threshold: float = 0.50,
            max_length: int = 128,
            oblique_err_to_corr: Optional[Dict[str, str]] = None,
            ergative_to_dative: Optional[Dict[str, str]] = None,
            postprocessor: Optional[Any] = None,
        ) -> Dict[str, Any]:
            """Run single-sentence gated Seq2Edit inference with optional morphological verification."""
            self.eval()
            nfc = normalize_nfc(sentence)
            words = nepali_word_tokenize(nfc)
            if not words:
                return {"source": nfc, "prediction": nfc, "ged_error_prob": 0.0, "tags": []}

            encoded = tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            device = next(self.parameters()).device
            encoded_tensors = {k: v.to(device) for k, v in encoded.items()}
            outputs = self.forward(**encoded_tensors)

            ged_prob = 1.0
            if outputs.ged_logits is not None:
                ged_prob = float(F.softmax(outputs.ged_logits, dim=-1)[0, 1].item())
                if ged_prob < ged_threshold:
                    return {
                        "source": nfc,
                        "prediction": nfc,
                        "ged_error_prob": ged_prob,
                        "tags": ["$KEEP"] * len(words),
                        "gated_clean": True,
                    }

            pred_ids = outputs.edit_logits.argmax(dim=-1)[0].tolist()
            word_ids = encoded.word_ids(batch_index=0)
            word_tags: List[str] = ["$KEEP"] * len(words)
            seen = set()
            for sub_idx, wid in enumerate(word_ids):
                if wid is not None and wid not in seen and wid < len(words):
                    word_tags[wid] = ID2EDIT_TAG.get(pred_ids[sub_idx], "$KEEP")
                    seen.add(wid)

            prediction = apply_edit_tags_to_tokens(
                words,
                word_tags,
                oblique_err_to_corr=oblique_err_to_corr,
                ergative_to_dative=ergative_to_dative,
            )
            if postprocessor is not None:
                prediction = postprocessor(prediction)

            return {
                "source": nfc,
                "prediction": prediction,
                "ged_error_prob": ged_prob,
                "tags": word_tags,
                "gated_clean": False,
            }

else:  # pragma: no cover - graceful import when torch is not installed locally

    class FocalLoss:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required to instantiate FocalLoss.")


    class MultiTaskSeq2EditEncoder:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required to instantiate MultiTaskSeq2EditEncoder.")
