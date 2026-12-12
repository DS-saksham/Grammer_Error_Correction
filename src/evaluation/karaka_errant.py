"""Karaka-ERRANT: Span-level Precision, Recall, and F0.5 scorer for Nepali Dative Case GEC.

Extracts word-level edit spans from (source, prediction) and (source, reference) pairs,
classifies each edit into the 4 Sampradana Karaka subtypes, and computes micro/per-subtype
Precision, Recall, and F0.5 (weighting Precision 2x more than Recall, standard in GEC).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.utils.devanagari_utils import nepali_word_tokenize, normalize_nfc

DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent.parent / "data" / "lexicons"
SUBTYPES = ("DAT_OMIT_INS", "DAT_CASE_CONFUSION", "DAT_PRON_OBLIQUE", "DAT_LINKER_AGREE")


@dataclass(frozen=True)
class SpanEdit:
    start: int
    end: int
    source_span: str
    target_span: str
    subtype: str


@dataclass
class PRFScore:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f0_5: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_f_beta(tp: int, fp: int, fn: int, beta: float = 0.5) -> PRFScore:
    """Compute Precision, Recall, and F_beta (default F_0.5)."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    beta_sq = beta * beta
    denom = beta_sq * precision + recall
    f_beta = ((1.0 + beta_sq) * precision * recall / denom) if denom > 0 else 0.0
    return PRFScore(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f0_5=round(f_beta, 6),
    )


class KarakaErrantScorer:
    """Span-level ERRANT-style evaluator specialized for Nepali Sampradana Karaka."""

    def __init__(self, lexicon_dir: str | Path = DEFAULT_LEXICON_DIR) -> None:
        self.lexicon_dir = Path(lexicon_dir)
        with (self.lexicon_dir / "pronoun_oblique_map.json").open("r", encoding="utf-8") as fh:
            pron_lex = json.load(fh)
        self.oblique_err_to_corr: Dict[str, str] = {
            normalize_nfc(k): normalize_nfc(v)
            for k, v in pron_lex["erroneous_to_correct"].items()
        }
        self.erg_to_dat: Dict[str, str] = {
            normalize_nfc(k): normalize_nfc(v)
            for k, v in pron_lex["ergative_to_dative_pronouns"].items()
        }

    def classify_edit_subtype(self, src_span: str, tgt_span: str) -> str:
        """Classify a single edit span into one of the 4 Sampradana Karaka subtypes."""
        s = normalize_nfc(src_span)
        t = normalize_nfc(tgt_span)

        # 1. Oblique pronominal stem morphophonemics
        if s in self.oblique_err_to_corr and self.oblique_err_to_corr[s] == t:
            return "DAT_PRON_OBLIQUE"
        if t in self.oblique_err_to_corr and self.oblique_err_to_corr[t] == s:
            return "DAT_PRON_OBLIQUE"

        # 2. Genitive linker agreement (का <-> को)
        if (s.endswith("को") and t.endswith("का")) or (s.endswith("का") and t.endswith("को")):
            return "DAT_LINKER_AGREE"

        # 3. Case-marker substitution confusion (ले/मा/बाट/को -> लाई)
        if s in self.erg_to_dat and self.erg_to_dat[s] == t:
            return "DAT_CASE_CONFUSION"
        if t.endswith("लाई") and s.endswith(("ले", "मा", "बाट", "को", "का")):
            return "DAT_CASE_CONFUSION"
        if s.endswith("लाई") and t.endswith(("ले", "मा", "बाट", "को", "का")):
            return "DAT_CASE_CONFUSION"

        # 4. Omission / Redundant insertion of लाई, लागि, निम्ति, निमित्त
        if (
            (not s and t in ("लाई", "लागि", "निम्ति", "निमित्त"))
            or (not t and s in ("लाई", "लागि", "निम्ति", "निमित्त"))
            or (t.endswith("लाई") and not s.endswith("लाई"))
            or (s.endswith("लाई") and not t.endswith("लाई"))
        ):
            return "DAT_OMIT_INS"

        return "OTHER"

    def extract_edits(self, source: str, target: str) -> Set[SpanEdit]:
        """Extract canonical span-level edits between NFC-normalized source and target."""
        src_toks = nepali_word_tokenize(normalize_nfc(source))
        tgt_toks = nepali_word_tokenize(normalize_nfc(target))
        matcher = SequenceMatcher(None, src_toks, tgt_toks)
        edits: Set[SpanEdit] = set()

        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == "equal":
                continue
            src_span = " ".join(src_toks[i1:i2])
            tgt_span = " ".join(tgt_toks[j1:j2])
            subtype = self.classify_edit_subtype(src_span, tgt_span)
            edits.add(SpanEdit(i1, i2, src_span, tgt_span, subtype))
        return edits

    def evaluate(
        self,
        sources: Sequence[str],
        predictions: Sequence[str],
        references: Sequence[str],
        beta: float = 0.5,
    ) -> Dict[str, Any]:
        """Compute overall and per-subtype span-level Precision, Recall, and F_0.5."""
        if not (len(sources) == len(predictions) == len(references)):
            raise ValueError("sources, predictions, and references must have equal length.")

        total_tp = total_fp = total_fn = 0
        subtype_counts: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"tp": 0, "fp": 0, "fn": 0}
        )

        for src, pred, ref in zip(sources, predictions, references):
            pred_edits = self.extract_edits(src, pred)
            gold_edits = self.extract_edits(src, ref)

            # Match edits strictly by (start, end, source_span, target_span)
            pred_keys = {(e.start, e.end, e.source_span, e.target_span): e for e in pred_edits}
            gold_keys = {(e.start, e.end, e.source_span, e.target_span): e for e in gold_edits}

            matched_keys = set(pred_keys.keys()) & set(gold_keys.keys())
            fp_keys = set(pred_keys.keys()) - set(gold_keys.keys())
            fn_keys = set(gold_keys.keys()) - set(pred_keys.keys())

            total_tp += len(matched_keys)
            total_fp += len(fp_keys)
            total_fn += len(fn_keys)

            for k in matched_keys:
                st = gold_keys[k].subtype
                subtype_counts[st]["tp"] += 1
            for k in fp_keys:
                st = pred_keys[k].subtype
                subtype_counts[st]["fp"] += 1
            for k in fn_keys:
                st = gold_keys[k].subtype
                subtype_counts[st]["fn"] += 1

        overall = compute_f_beta(total_tp, total_fp, total_fn, beta=beta)
        per_subtype: Dict[str, Dict[str, Any]] = {}
        for st in SUBTYPES:
            c = subtype_counts[st]
            per_subtype[st] = compute_f_beta(c["tp"], c["fp"], c["fn"], beta=beta).to_dict()
        if "OTHER" in subtype_counts:
            c = subtype_counts["OTHER"]
            per_subtype["OTHER"] = compute_f_beta(c["tp"], c["fp"], c["fn"], beta=beta).to_dict()

        return {
            "overall": overall.to_dict(),
            "per_subtype": per_subtype,
        }
