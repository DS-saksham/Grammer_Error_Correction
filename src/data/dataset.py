"""Dataset utilities for Seq2Edit Multi-Task, Seq2Seq GEC, and DPO Preference Alignment.

Enforces Section 6 invariants:
- Unicode NFC normalization on all inputs/targets.
- Subword-to-word label alignment strictly on the FIRST subword of each word,
  assigning -100 to continuation subwords and special tokens.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils.devanagari_utils import (
    align_word_labels_to_subwords,
    nepali_detokenize,
    nepali_word_tokenize,
    normalize_nfc,
)

# Canonical Seq2Edit token-level edit tag inventory
EDIT_TAG_LABELS: List[str] = [
    "$KEEP",
    "$DELETE",
    "$APPEND_लाई",
    "$APPEND_को_लागि",
    "$APPEND_का_लागि",
    "$REPLACE_लाई",
    "$REPLACE_OBLIQUE",
    "$SWAP_का_को",
    "$SWAP_को_का",
    "$STRIP_लाई",
]
EDIT_TAG2ID: Dict[str, int] = {tag: idx for idx, tag in enumerate(EDIT_TAG_LABELS)}
ID2EDIT_TAG: Dict[int, str] = {idx: tag for idx, tag in enumerate(EDIT_TAG_LABELS)}

# Canonical auxiliary Karaka semantic role inventory
KARAKA_LABELS: List[str] = [
    "OTHER",
    "AGENT",
    "RECIPIENT",
    "EXPERIENCER",
    "PATIENT",
]
KARAKA2ID: Dict[str, int] = {role: idx for idx, role in enumerate(KARAKA_LABELS)}
ID2KARAKA: Dict[int, str] = {idx: role for idx, role in enumerate(KARAKA_LABELS)}

_EXPERIENCER_CUES = (
    "भोक", "तिर्खा", "निद्रा", "जाडो", "गर्मी", "ज्वरो", "रुघा",
    "दुख्यो", "दुख्छ", "मन पर्छ", "मन पर्यो", "थाहा छ", "थाहा थियो",
    "डर लाग्यो", "डर लाग्छ", "खुसी लाग्यो", "दुःख लाग्यो", "चाहिन्छ", "चाहियो",
)


def derive_word_edit_tags_and_karaka_roles(
    source: str,
    target: str,
    oblique_err_to_corr: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Align source and target Nepali word tokens to produce (src_tokens, edit_tags, karaka_roles)."""
    src_tokens = nepali_word_tokenize(normalize_nfc(source))
    tgt_tokens = nepali_word_tokenize(normalize_nfc(target))
    oblique_map = oblique_err_to_corr or {}

    edit_tags = ["$KEEP"] * len(src_tokens)
    matcher = SequenceMatcher(None, src_tokens, tgt_tokens)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        elif tag == "replace":
            for offset in range(i2 - i1):
                si = i1 + offset
                ti = j1 + offset
                if ti >= j2:
                    edit_tags[si] = "$DELETE"
                    continue
                s_tok, t_tok = src_tokens[si], tgt_tokens[ti]
                if s_tok in oblique_map and oblique_map[s_tok] == t_tok:
                    edit_tags[si] = "$REPLACE_OBLIQUE"
                elif s_tok.endswith("लाई") and not t_tok.endswith("लाई"):
                    edit_tags[si] = "$STRIP_लाई"
                elif not s_tok.endswith("लाई") and t_tok.endswith("लाई"):
                    if s_tok.endswith(("ले", "मा", "बाट", "को")):
                        edit_tags[si] = "$REPLACE_लाई"
                    else:
                        edit_tags[si] = "$APPEND_लाई"
                elif s_tok.endswith("को") and t_tok.endswith("का"):
                    edit_tags[si] = "$SWAP_को_का"
                elif s_tok.endswith("का") and t_tok.endswith("को"):
                    edit_tags[si] = "$SWAP_का_को"
                else:
                    edit_tags[si] = "$REPLACE_लाई"
        elif tag == "delete":
            for si in range(i1, i2):
                edit_tags[si] = "$DELETE"
        elif tag == "insert":
            inserted = " ".join(tgt_tokens[j1:j2])
            anchor = max(0, i1 - 1)
            if anchor < len(edit_tags):
                if "का लागि" in inserted or "लागि" == inserted:
                    edit_tags[anchor] = (
                        "$APPEND_का_लागि"
                        if src_tokens[anchor].endswith("का")
                        else "$APPEND_को_लागि"
                    )
                elif "लाई" in inserted:
                    edit_tags[anchor] = "$APPEND_लाई"

    # Linguistically guided Karaka semantic role heuristic labels for Stage-1 multi-task supervision
    target_nfc = normalize_nfc(target)
    is_experiencer_clause = any(cue in target_nfc for cue in _EXPERIENCER_CUES)
    karaka_roles = ["OTHER"] * len(src_tokens)

    for idx, tok in enumerate(src_tokens):
        if edit_tags[idx] in (
            "$APPEND_लाई",
            "$REPLACE_लाई",
            "$REPLACE_OBLIQUE",
            "$APPEND_को_लागि",
            "$APPEND_का_लागि",
            "$SWAP_का_को",
            "$SWAP_को_का",
        ):
            karaka_roles[idx] = "EXPERIENCER" if is_experiencer_clause else "RECIPIENT"
        elif tok.endswith("ले") and edit_tags[idx] == "$KEEP":
            karaka_roles[idx] = "AGENT"
        elif tok.endswith("लाई") and edit_tags[idx] == "$KEEP":
            karaka_roles[idx] = "EXPERIENCER" if is_experiencer_clause else "RECIPIENT"
        elif edit_tags[idx] == "$STRIP_लाई":
            karaka_roles[idx] = "PATIENT"

    return src_tokens, edit_tags, karaka_roles


def apply_edit_tags_to_tokens(
    tokens: Sequence[str],
    tags: Sequence[str],
    oblique_err_to_corr: Optional[Dict[str, str]] = None,
    ergative_to_dative: Optional[Dict[str, str]] = None,
) -> str:
    """Apply predicted Seq2Edit tags onto Nepali word tokens to reconstruct corrected text."""
    oblique_map = oblique_err_to_corr or {}
    erg_map = ergative_to_dative or {}
    out: List[str] = []

    for tok, tag in zip(tokens, tags):
        if tag == "$KEEP":
            out.append(tok)
        elif tag == "$DELETE":
            continue
        elif tag == "$APPEND_लाई":
            out.append(tok if tok.endswith("लाई") else tok + "लाई")
        elif tag == "$APPEND_को_लागि":
            if tok.endswith("को"):
                out.extend([tok, "लागि"])
            else:
                out.extend([tok + "को", "लागि"])
        elif tag == "$APPEND_का_लागि":
            if tok.endswith("का"):
                out.extend([tok, "लागि"])
            else:
                out.extend([tok + "का", "लागि"])
        elif tag == "$REPLACE_लाई":
            if tok in erg_map:
                out.append(erg_map[tok])
            elif tok.endswith("बाट") and len(tok) > 3:
                out.append(tok[:-3] + "लाई")
            elif tok.endswith(("ले", "मा", "को", "का")) and len(tok) > 2:
                out.append(tok[:-2] + "लाई")
            else:
                out.append(tok if tok.endswith("लाई") else tok + "लाई")
        elif tag == "$REPLACE_OBLIQUE":
            out.append(oblique_map.get(tok, tok))
        elif tag == "$SWAP_का_को":
            if tok.endswith("का"):
                out.append(tok[:-2] + "को")
            else:
                out.append(tok)
        elif tag == "$SWAP_को_का":
            if tok.endswith("को"):
                out.append(tok[:-2] + "का")
            else:
                out.append(tok)
        elif tag == "$STRIP_लाई":
            out.append(tok[:-3] if tok.endswith("लाई") and len(tok) > 3 else tok)
        else:
            out.append(tok)

    return nepali_detokenize(out)


try:
    import torch
    from torch.utils.data import Dataset as TorchDataset
except ImportError:  # pragma: no cover - local CPU environment without torch
    torch = None  # type: ignore
    TorchDataset = object  # type: ignore


class Seq2EditMultiTaskDataset(TorchDataset):
    """PyTorch Dataset for Multi-Task Encoder (Edit Tag Head + Karaka Role Head + GED Gate)."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 128,
        ignore_index: int = -100,
        oblique_err_to_corr: Optional[Dict[str, str]] = None,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.ignore_index = ignore_index
        self.oblique_err_to_corr = oblique_err_to_corr or {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.records[idx]
        source = normalize_nfc(row["source"])
        target = normalize_nfc(row["target"])
        ged_label = 0 if source == target else 1

        src_tokens, edit_tags, karaka_roles = derive_word_edit_tags_and_karaka_roles(
            source, target, self.oblique_err_to_corr
        )
        edit_tag_ids = [EDIT_TAG2ID.get(t, 0) for t in edit_tags]
        karaka_ids = [KARAKA2ID.get(r, 0) for r in karaka_roles]

        encoded = self.tokenizer(
            src_tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_attention_mask=True,
        )
        word_ids = encoded.word_ids()
        aligned_edit = align_word_labels_to_subwords(
            word_ids, edit_tag_ids, ignore_index=self.ignore_index
        )
        aligned_karaka = align_word_labels_to_subwords(
            word_ids, karaka_ids, ignore_index=self.ignore_index
        )

        item = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": aligned_edit,
            "karaka_labels": aligned_karaka,
            "ged_label": ged_label,
        }
        if torch is not None:
            return {k: torch.tensor(v, dtype=torch.long) for k, v in item.items()}
        return item


class Seq2SeqGECDataset(TorchDataset):
    """PyTorch Dataset for Encoder-Decoder minimal-edit GEC (IndicBART / mT5)."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        max_source_length: int = 128,
        max_target_length: int = 128,
        task_prefix: str = "नेपाली सम्प्रदान कारक सुधार: ",
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.task_prefix = normalize_nfc(task_prefix)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.records[idx]
        source = f"{self.task_prefix}{normalize_nfc(row['source'])}"
        target = normalize_nfc(row["target"])

        model_inputs = self.tokenizer(
            source,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
        )
        labels = self.tokenizer(
            text_target=target,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
        )["input_ids"]

        pad_id = self.tokenizer.pad_token_id
        labels = [-100 if tok == pad_id else tok for tok in labels]

        item = {
            "input_ids": model_inputs["input_ids"],
            "attention_mask": model_inputs["attention_mask"],
            "labels": labels,
        }
        if torch is not None:
            return {k: torch.tensor(v, dtype=torch.long) for k, v in item.items()}
        return item


def build_dpo_preference_records(
    records: Sequence[Dict[str, Any]],
    task_prefix: str = "नेपाली सम्प्रदान कारक सुधार: ",
) -> List[Dict[str, str]]:
    """Format (prompt, chosen=minimal_edit_target, rejected=overcorrected_target) for TRL DPO/ORPO."""
    prefix = normalize_nfc(task_prefix)
    triples: List[Dict[str, str]] = []
    for row in records:
        source = normalize_nfc(row["source"])
        chosen = normalize_nfc(row["target"])
        rejected = normalize_nfc(row.get("dpo_rejected") or source)
        if chosen == rejected:
            continue
        triples.append(
            {
                "prompt": f"{prefix}{source}",
                "chosen": chosen,
                "rejected": rejected,
            }
        )
    return triples
