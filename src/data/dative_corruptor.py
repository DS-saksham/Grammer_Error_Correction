"""Linguistically controlled synthetic Nepali Dative Case (Sampradana Karaka) error generator.

Generates balanced (source_erroneous, target_clean, error_subtype, edit_spans, dpo_rejected) records
across all 4 grammatical phenomena PLUS 25% untouched CLEAN_CONTROL sentences:
  1. DAT_OMIT_INS       : Dative postposition omission & redundant 'लाई' insertion on inanimate objects
  2. DAT_CASE_CONFUSION : Case-marker substitution confusion (ले/मा/बाट/को replacing लाई)
  3. DAT_PRON_OBLIQUE   : Oblique pronominal stem morphophonemic errors (उसलाई -> ऊलाई, etc.)
  4. DAT_LINKER_AGREE   : Genitive linker agreement errors (का लागि <-> को लागि)
  5. CLEAN_CONTROL      : Untouched clean sentences (including Karma Karaka negative controls)
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils.devanagari_utils import (
    nepali_detokenize,
    nepali_word_tokenize,
    normalize_nfc,
    verify_matra_halant_integrity,
)

DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent / "lexicons"

ERROR_SUBTYPES = (
    "DAT_OMIT_INS",
    "DAT_CASE_CONFUSION",
    "DAT_PRON_OBLIQUE",
    "DAT_LINKER_AGREE",
)
CLEAN_CONTROL = "CLEAN_CONTROL"


@dataclass
class EditSpan:
    start_tok: int
    end_tok: int
    source_text: str
    target_text: str
    subtype: str


@dataclass
class CorruptedSample:
    source: str
    target: str
    error_subtype: str
    edit_spans: List[Dict[str, Any]] = field(default_factory=list)
    is_clean_control: bool = False
    dpo_rejected: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DativeCorruptor:
    """Deterministic/seeded synthetic error injector and DPO preference triple generator."""

    def __init__(
        self,
        lexicon_dir: str | Path = DEFAULT_LEXICON_DIR,
        seed: int = 42,
    ) -> None:
        self.lexicon_dir = Path(lexicon_dir)
        self.rng = random.Random(seed)

        with (self.lexicon_dir / "dative_verbs.json").open("r", encoding="utf-8") as fh:
            self.verbs_lex = json.load(fh)
        with (self.lexicon_dir / "pronoun_oblique_map.json").open("r", encoding="utf-8") as fh:
            self.pronoun_lex = json.load(fh)
        with (self.lexicon_dir / "honorific_beneficiaries.json").open("r", encoding="utf-8") as fh:
            self.honorific_lex = json.load(fh)

        self.correct_to_err_pronoun: Dict[str, str] = {
            normalize_nfc(k): normalize_nfc(v)
            for k, v in self.pronoun_lex["correct_to_primary_erroneous"].items()
        }
        self.dative_to_ergative_pronoun: Dict[str, str] = {
            normalize_nfc(v): normalize_nfc(k)
            for k, v in self.pronoun_lex["ergative_to_dative_pronouns"].items()
        }
        self.inanimate_objects = {
            normalize_nfc(w) for w in self.verbs_lex["inanimate_direct_objects_no_lai"]
        }
        self.confusable_markers = ["ले", "मा", "बाट", "को"]

    def corrupt_oblique_pronoun(self, clean_sentence: str) -> Optional[CorruptedSample]:
        """Type 3 (DAT_PRON_OBLIQUE): Corrupt valid oblique dative pronouns (उसलाई -> ऊलाई)."""
        target = normalize_nfc(clean_sentence)
        tokens = nepali_word_tokenize(target)
        candidate_indices = [
            idx for idx, tok in enumerate(tokens) if tok in self.correct_to_err_pronoun
        ]
        if not candidate_indices:
            return None

        idx = self.rng.choice(candidate_indices)
        orig_tok = tokens[idx]
        err_tok = self.correct_to_err_pronoun[orig_tok]
        corrupted = list(tokens)
        corrupted[idx] = err_tok
        source = nepali_detokenize(corrupted)
        if source == target:
            return None

        return CorruptedSample(
            source=source,
            target=target,
            error_subtype="DAT_PRON_OBLIQUE",
            edit_spans=[
                asdict(EditSpan(idx, idx + 1, err_tok, orig_tok, "DAT_PRON_OBLIQUE"))
            ],
            is_clean_control=False,
            dpo_rejected=self._build_overcorrected_candidate(source, target),
        )

    def corrupt_linker_agreement(self, clean_sentence: str) -> Optional[CorruptedSample]:
        """Type 4 (DAT_LINKER_AGREE): Swap honorific/plural 'का लागि' <-> singular 'को लागि'."""
        target = normalize_nfc(clean_sentence)
        tokens = nepali_word_tokenize(target)
        swaps = [
            ("का", "को", {"लागि", "निम्ति", "निमित्त"}),
            ("को", "का", {"लागि", "निम्ति", "निमित्त"}),
        ]

        candidates: List[Tuple[int, str, str]] = []
        for idx in range(len(tokens) - 1):
            tok, nxt = tokens[idx], tokens[idx + 1]
            for good_sfx, bad_sfx, followers in swaps:
                if nxt in followers and tok.endswith(good_sfx) and len(tok) > len(good_sfx):
                    corrupted_tok = tok[: -len(good_sfx)] + bad_sfx
                    candidates.append((idx, tok, corrupted_tok))
                elif nxt in followers and tok == good_sfx:
                    candidates.append((idx, tok, bad_sfx))

        if not candidates:
            return None

        idx, orig_tok, err_tok = self.rng.choice(candidates)
        corrupted = list(tokens)
        corrupted[idx] = err_tok
        source = nepali_detokenize(corrupted)
        if source == target:
            return None

        return CorruptedSample(
            source=source,
            target=target,
            error_subtype="DAT_LINKER_AGREE",
            edit_spans=[
                asdict(EditSpan(idx, idx + 1, err_tok, orig_tok, "DAT_LINKER_AGREE"))
            ],
            is_clean_control=False,
            dpo_rejected=self._build_overcorrected_candidate(source, target),
        )

    def corrupt_case_confusion(self, clean_sentence: str) -> Optional[CorruptedSample]:
        """Type 2 (DAT_CASE_CONFUSION): Substitute 'लाई' with ergative/locative/instrumental/genitive."""
        target = normalize_nfc(clean_sentence)
        tokens = nepali_word_tokenize(target)
        candidates: List[Tuple[int, str, str]] = []

        for idx, tok in enumerate(tokens):
            if tok in self.dative_to_ergative_pronoun:
                candidates.append((idx, tok, self.dative_to_ergative_pronoun[tok]))
            elif tok.endswith("लाई") and len(tok) > 3:
                stem = tok[:-3]
                bad_marker = self.rng.choice(self.confusable_markers)
                candidates.append((idx, tok, stem + bad_marker))

        if not candidates:
            return None

        idx, orig_tok, err_tok = self.rng.choice(candidates)
        corrupted = list(tokens)
        corrupted[idx] = err_tok
        source = nepali_detokenize(corrupted)
        if source == target:
            return None

        return CorruptedSample(
            source=source,
            target=target,
            error_subtype="DAT_CASE_CONFUSION",
            edit_spans=[
                asdict(EditSpan(idx, idx + 1, err_tok, orig_tok, "DAT_CASE_CONFUSION"))
            ],
            is_clean_control=False,
            dpo_rejected=self._build_overcorrected_candidate(source, target),
        )

    def corrupt_omit_or_insert(self, clean_sentence: str) -> Optional[CorruptedSample]:
        """Type 1 (DAT_OMIT_INS): Omit dative postposition OR redundantly insert 'लाई' on inanimate noun."""
        target = normalize_nfc(clean_sentence)
        tokens = nepali_word_tokenize(target)

        # Option A: Omission of 'लाई' or 'लागि'/'निम्ति'
        omit_candidates: List[Tuple[int, str, str]] = []
        for idx, tok in enumerate(tokens):
            if tok.endswith("लाई") and len(tok) > 3 and tok not in self.correct_to_err_pronoun:
                omit_candidates.append((idx, tok, tok[:-3]))
            elif tok in ("लागि", "निम्ति", "निमित्त") and idx > 0:
                omit_candidates.append((idx, tok, ""))

        # Option B: Redundant 'लाई' insertion on an inanimate direct object
        ins_candidates: List[Tuple[int, str, str]] = [
            (idx, tok, tok + "लाई")
            for idx, tok in enumerate(tokens)
            if tok in self.inanimate_objects
        ]

        pool = omit_candidates + ins_candidates
        if not pool:
            return None

        idx, orig_tok, err_tok = self.rng.choice(pool)
        corrupted = list(tokens)
        if err_tok == "":
            corrupted.pop(idx)
            span = EditSpan(idx, idx, "", orig_tok, "DAT_OMIT_INS")
        else:
            corrupted[idx] = err_tok
            span = EditSpan(idx, idx + 1, err_tok, orig_tok, "DAT_OMIT_INS")

        source = nepali_detokenize(corrupted)
        if source == target:
            return None
        ok, _ = verify_matra_halant_integrity(target, source)
        if not ok:
            return None

        return CorruptedSample(
            source=source,
            target=target,
            error_subtype="DAT_OMIT_INS",
            edit_spans=[asdict(span)],
            is_clean_control=False,
            dpo_rejected=self._build_overcorrected_candidate(source, target),
        )

    def _build_overcorrected_candidate(self, source: str, target: str) -> str:
        """Construct a realistic overcorrected rewrite for DPO/ORPO preference alignment.

        Simulates failure modes where a Seq2Seq model makes unnecessary edits:
        - Adding redundant 'लाई' onto an inanimate noun, OR
        - Dropping a valid postposition/word elsewhere, OR
        - Rewriting a valid clean sentence when it should have stayed untouched.
        """
        tokens = nepali_word_tokenize(target)
        # 1. Try adding redundant 'लाई' on an inanimate object
        for idx, tok in enumerate(tokens):
            if tok in self.inanimate_objects:
                over = list(tokens)
                over[idx] = tok + "लाई"
                cand = nepali_detokenize(over)
                if cand != target:
                    return cand

        # 2. Try stripping a valid 'लाई' to simulate over-deletion on clean controls
        for idx, tok in enumerate(tokens):
            if tok.endswith("लाई") and len(tok) > 3:
                over = list(tokens)
                over[idx] = tok[:-3]
                cand = nepali_detokenize(over)
                if cand != target and cand != source:
                    return cand

        # 3. Fallback: unnecessary insertion of 'को लागि' before final verb/punctuation
        if len(tokens) >= 3:
            over = list(tokens)
            insert_at = max(1, len(over) - 2)
            over.insert(insert_at, "लागि")
            cand = nepali_detokenize(over)
            if cand != target:
                return cand
        return source

    def make_clean_control(self, clean_sentence: str) -> CorruptedSample:
        """Create an untouched CLEAN_CONTROL pair (source == target) with an overcorrected DPO negative."""
        target = normalize_nfc(clean_sentence)
        return CorruptedSample(
            source=target,
            target=target,
            error_subtype=CLEAN_CONTROL,
            edit_spans=[],
            is_clean_control=True,
            dpo_rejected=self._build_overcorrected_candidate(target, target),
        )

    def corrupt_sentence(
        self, clean_sentence: str, preferred_subtype: Optional[str] = None
    ) -> Optional[CorruptedSample]:
        """Inject a single controlled dative error of the requested (or eligible) subtype."""
        dispatch = {
            "DAT_OMIT_INS": self.corrupt_omit_or_insert,
            "DAT_CASE_CONFUSION": self.corrupt_case_confusion,
            "DAT_PRON_OBLIQUE": self.corrupt_oblique_pronoun,
            "DAT_LINKER_AGREE": self.corrupt_linker_agreement,
        }
        if preferred_subtype in dispatch:
            return dispatch[preferred_subtype](clean_sentence)

        order = list(ERROR_SUBTYPES)
        self.rng.shuffle(order)
        for subtype in order:
            sample = dispatch[subtype](clean_sentence)
            if sample is not None:
                return sample
        return None

    def generate_balanced_dataset(
        self,
        clean_sentences: Sequence[str],
        clean_control_ratio: float = 0.25,
    ) -> List[Dict[str, Any]]:
        """Generate balanced erroneous pairs across all 4 subtypes + clean_control_ratio untouched controls."""
        sentences = [normalize_nfc(s) for s in clean_sentences if normalize_nfc(s)]
        self.rng.shuffle(sentences)

        num_total = len(sentences)
        num_clean = int(round(num_total * clean_control_ratio))
        clean_pool = sentences[:num_clean]
        corrupt_pool = sentences[num_clean:]

        results: List[Dict[str, Any]] = []
        for sent in clean_pool:
            results.append(self.make_clean_control(sent).to_dict())

        subtype_counts = {st: 0 for st in ERROR_SUBTYPES}
        for sent in corrupt_pool:
            # Prioritize whichever subtype currently has the lowest count for balance
            ranked_subtypes = sorted(ERROR_SUBTYPES, key=lambda st: subtype_counts[st])
            sample = None
            for st in ranked_subtypes:
                sample = self.corrupt_sentence(sent, preferred_subtype=st)
                if sample is not None:
                    subtype_counts[st] += 1
                    break
            if sample is not None:
                results.append(sample.to_dict())
            else:
                results.append(self.make_clean_control(sent).to_dict())

        self.rng.shuffle(results)
        return results
