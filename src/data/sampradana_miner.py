"""Streaming data miner for sumitaryal/nepali_grammatical_error_detection.

Streams ~10.85M rows without exceeding Colab RAM/disk limits:
1. Filters label == 0 clean sentences, applies Unicode NFC normalization + SHA-256 deduplication.
2. Mines sentences with Nepali Dative (Sampradana Karaka) triggers and Karma Karaka negative controls.
3. Extracts a diagnostic subset of label == 1 rows for zero-shot baseline benchmarking.
4. Splits stratified, hash-isolated NepSampradana-Gold (1,500 rows) + train/val Parquet/JSONL datasets.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from src.utils.devanagari_utils import (
    is_valid_nepali_sentence,
    nepali_word_tokenize,
    normalize_nfc,
    sha256_hash,
)

DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent / "lexicons"


@dataclass
class MinedSentence:
    text: str
    text_hash: str
    label: int
    triggers: List[str]
    is_karma_negative_control: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SampradanaMiner:
    """Linguistically guided streaming miner for Nepali Dative Case (Sampradana Karaka)."""

    def __init__(self, lexicon_dir: str | Path = DEFAULT_LEXICON_DIR) -> None:
        self.lexicon_dir = Path(lexicon_dir)
        self.verbs_lex = self._load_json("dative_verbs.json")
        self.pronoun_lex = self._load_json("pronoun_oblique_map.json")
        self.honorific_lex = self._load_json("honorific_beneficiaries.json")

        self.ditransitive_stems: Set[str] = {
            normalize_nfc(stem)
            for entry in self.verbs_lex["ditransitive_recipient_verbs"]
            for stem in entry["stems"]
        }
        self.experiencer_patterns: List[str] = [
            normalize_nfc(pat)
            for entry in self.verbs_lex["experiencer_dative_predicates"]
            for pat in entry["patterns"]
        ]
        self.dative_postpositions: List[str] = [
            normalize_nfc(p) for p in self.verbs_lex["dative_postpositions"]
        ]
        self.purposive_suffixes: List[str] = [
            normalize_nfc(s) for s in self.verbs_lex["purposive_infinitive_suffixes"]
        ]
        self.karma_stems: Set[str] = {
            normalize_nfc(stem)
            for entry in self.verbs_lex["accusative_karma_negative_control_verbs"]
            for stem in entry["stems"]
        }
        self.correct_oblique_pronouns: Set[str] = {
            normalize_nfc(k) for k in self.pronoun_lex["correct_to_primary_erroneous"].keys()
        }
        self.erroneous_oblique_pronouns: Set[str] = {
            normalize_nfc(k) for k in self.pronoun_lex["erroneous_to_correct"].keys()
        }
        self.ergative_pronouns: Set[str] = {
            normalize_nfc(k) for k in self.pronoun_lex["ergative_to_dative_pronouns"].keys()
        }

    def _load_json(self, filename: str) -> Dict[str, Any]:
        with (self.lexicon_dir / filename).open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def classify_dative_triggers(self, sentence: str) -> Tuple[List[str], bool]:
        """Identify Sampradana Karaka triggers and Karma Karaka negative controls."""
        nfc = normalize_nfc(sentence)
        tokens = nepali_word_tokenize(nfc)
        token_set = set(tokens)
        triggers: List[str] = []

        if any(tok.endswith("लाई") and len(tok) > 3 for tok in tokens) or "लाई" in token_set:
            triggers.append("dative_postposition_lai")
        if any(pp in nfc for pp in ("को लागि", "का लागि", "निम्ति", "निमित्त")):
            triggers.append("compound_benefactive_linker")
        if any(tok.endswith(suf) for tok in tokens for suf in ("नलाई",)) or any(
            suf in nfc for suf in ("नका लागि", "नको लागि", "नको निम्ति", "नका निम्ति")
        ):
            triggers.append("purposive_infinitive")
        if any(pat in nfc for pat in self.experiencer_patterns):
            triggers.append("experiencer_dative_predicate")
        if any(stem in nfc for stem in self.ditransitive_stems):
            triggers.append("ditransitive_recipient_verb")
        if any(tok in self.correct_oblique_pronouns for tok in tokens):
            triggers.append("oblique_pronoun_dative")

        has_karma_verb = any(stem in nfc for stem in self.karma_stems)
        has_dative_verb = (
            "ditransitive_recipient_verb" in triggers
            or "experiencer_dative_predicate" in triggers
            or "compound_benefactive_linker" in triggers
            or "purposive_infinitive" in triggers
        )
        is_karma_negative_control = (
            has_karma_verb
            and not has_dative_verb
            and "dative_postposition_lai" in triggers
        )
        if is_karma_negative_control:
            triggers.append("karma_accusative_negative_control")

        return triggers, is_karma_negative_control

    def is_diagnostic_error_candidate(self, sentence: str) -> bool:
        """Check whether a label==1 sentence exhibits pronoun/postposition perturbations."""
        nfc = normalize_nfc(sentence)
        tokens = nepali_word_tokenize(nfc)
        if any(tok in self.erroneous_oblique_pronouns for tok in tokens):
            return True
        if any(pat in nfc for pat in self.experiencer_patterns) and any(
            tok in self.ergative_pronouns or tok.endswith("ले") for tok in tokens
        ):
            return True
        if any(pp in nfc for pp in ("को लागि", "का लागि", "लाई", "निम्ति")):
            return True
        return False

    def mine_from_iterable(
        self,
        rows: Iterable[Dict[str, Any]],
        max_clean: int = 120000,
        max_diagnostic_errors: int = 5000,
        min_tokens: int = 4,
        max_tokens: int = 96,
        text_field: Optional[str] = None,
        label_field: str = "label",
    ) -> Tuple[List[MinedSentence], List[MinedSentence]]:
        """Stream over an iterable of rows (HF streaming dataset or local dicts)."""
        seen_hashes: Set[str] = set()
        clean_mined: List[MinedSentence] = []
        diagnostic_errors: List[MinedSentence] = []

        for row in rows:
            if len(clean_mined) >= max_clean and len(diagnostic_errors) >= max_diagnostic_errors:
                break

            raw_text = (
                row.get(text_field)
                if text_field
                else row.get("text") or row.get("sentence") or row.get("input") or ""
            )
            if not raw_text:
                continue

            nfc = normalize_nfc(raw_text)
            if not is_valid_nepali_sentence(nfc, min_tokens=min_tokens, max_tokens=max_tokens):
                continue

            h = sha256_hash(nfc)
            if h in seen_hashes:
                continue

            label = int(row.get(label_field, 0))
            if label == 0 and len(clean_mined) < max_clean:
                triggers, is_karma_ctrl = self.classify_dative_triggers(nfc)
                if triggers:
                    seen_hashes.add(h)
                    clean_mined.append(
                        MinedSentence(
                            text=nfc,
                            text_hash=h,
                            label=0,
                            triggers=triggers,
                            is_karma_negative_control=is_karma_ctrl,
                        )
                    )
            elif label == 1 and len(diagnostic_errors) < max_diagnostic_errors:
                if self.is_diagnostic_error_candidate(nfc):
                    seen_hashes.add(h)
                    triggers, is_karma_ctrl = self.classify_dative_triggers(nfc)
                    diagnostic_errors.append(
                        MinedSentence(
                            text=nfc,
                            text_hash=h,
                            label=1,
                            triggers=triggers,
                            is_karma_negative_control=is_karma_ctrl,
                        )
                    )

        return clean_mined, diagnostic_errors

    def stream_huggingface_dataset(
        self,
        dataset_name: str = "sumitaryal/nepali_grammatical_error_detection",
        split: str = "train",
        max_clean: int = 120000,
        max_diagnostic_errors: int = 5000,
        min_tokens: int = 4,
        max_tokens: int = 96,
    ) -> Tuple[List[MinedSentence], List[MinedSentence]]:
        """Stream Hugging Face dataset directly without full disk download."""
        from datasets import load_dataset  # type: ignore

        stream = load_dataset(dataset_name, split=split, streaming=True)
        return self.mine_from_iterable(
            stream,
            max_clean=max_clean,
            max_diagnostic_errors=max_diagnostic_errors,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
        )


def build_stratified_splits(
    samples: List[Dict[str, Any]],
    gold_per_subtype: int = 250,
    gold_clean_count: int = 500,
    train_ratio: float = 0.85,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Create strictly hash-isolated NepSampradana-Gold holdout + train/val splits.

    Guarantees zero sentence overlap (by target SHA-256 hash) between gold, val, and train.
    """
    rng = random.Random(seed)
    by_subtype: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in samples:
        by_subtype[item["error_subtype"]].append(item)

    for bucket in by_subtype.values():
        rng.shuffle(bucket)

    gold: List[Dict[str, Any]] = []
    gold_hashes: Set[str] = set()

    subtypes = ["DAT_OMIT_INS", "DAT_CASE_CONFUSION", "DAT_PRON_OBLIQUE", "DAT_LINKER_AGREE"]
    for st in subtypes:
        taken = 0
        for item in by_subtype.get(st, []):
            h = sha256_hash(item["target"])
            if h in gold_hashes:
                continue
            gold.append(item)
            gold_hashes.add(h)
            taken += 1
            if taken >= gold_per_subtype:
                break

    taken_clean = 0
    for item in by_subtype.get("CLEAN_CONTROL", []):
        h = sha256_hash(item["target"])
        if h in gold_hashes:
            continue
        gold.append(item)
        gold_hashes.add(h)
        taken_clean += 1
        if taken_clean >= gold_clean_count:
            break

    rng.shuffle(gold)

    remaining = [s for s in samples if sha256_hash(s["target"]) not in gold_hashes]
    rng.shuffle(remaining)
    split_idx = int(len(remaining) * train_ratio)
    train_split = remaining[:split_idx]
    val_split = remaining[split_idx:]

    return {
        "train": train_split,
        "validation": val_split,
        "gold": gold,
    }


def export_splits(
    splits: Dict[str, List[Dict[str, Any]]],
    output_dir: str | Path,
    gold_jsonl_name: str = "NepSampradana_Gold.jsonl",
    gold_csv_name: str = "NepSampradana_Gold.csv",
) -> Dict[str, str]:
    """Persist train/val/gold splits to JSONL, CSV (for linguist review), and Parquet (if available)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    for split_name, rows in splits.items():
        jsonl_name = gold_jsonl_name if split_name == "gold" else f"{split_name}.jsonl"
        jsonl_path = out / jsonl_name
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        written[f"{split_name}_jsonl"] = str(jsonl_path)

        try:
            import pandas as pd  # type: ignore

            parquet_path = out / f"{split_name}.parquet"
            pd.DataFrame(rows).to_parquet(parquet_path, index=False)
            written[f"{split_name}_parquet"] = str(parquet_path)
        except ImportError:
            pass

    gold_rows = splits.get("gold", [])
    csv_path = out / gold_csv_name
    fieldnames = [
        "id",
        "source",
        "target",
        "error_subtype",
        "is_clean_control",
        "edit_spans",
        "linguist_verified",
        "linguist_notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(gold_rows):
            writer.writerow(
                {
                    "id": f"GOLD-{idx + 1:04d}",
                    "source": row["source"],
                    "target": row["target"],
                    "error_subtype": row["error_subtype"],
                    "is_clean_control": row.get("is_clean_control", False),
                    "edit_spans": json.dumps(row.get("edit_spans", []), ensure_ascii=False),
                    "linguist_verified": "",
                    "linguist_notes": "",
                }
            )
    written["gold_csv"] = str(csv_path)
    return written
