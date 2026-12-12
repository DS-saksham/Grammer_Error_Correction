"""Deterministic Devanagari oblique pronominal stem, genitive linker, and matra verifier.

Acts as a precision-preserving post-processing guard over Encoder Seq2Edit and Seq2Seq outputs:
1. Enforces Unicode NFC normalization and matra/halant integrity.
2. Repairs residual oblique pronoun morphophonemic errors (e.g., ऊलाई -> उसलाई, हाम्रोलाई -> हामीलाई).
3. Repairs honorific/plural genitive linker mismatches (e.g., उहाँको लागि -> उहाँका लागि,
   विद्यार्थीहरूको लागि -> विद्यार्थीहरूका लागि) while leaving valid singular forms untouched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple

from src.utils.devanagari_utils import (
    nepali_detokenize,
    nepali_word_tokenize,
    normalize_nfc,
    verify_matra_halant_integrity,
)

DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent.parent / "data" / "lexicons"


@dataclass
class PostprocessResult:
    text: str
    applied_rules: List[str] = field(default_factory=list)
    integrity_ok: bool = True


class DativeMorphPostprocessor:
    """Deterministic Nepali Sampradana Karaka morphological & Unicode verifier."""

    def __init__(self, lexicon_dir: str | Path = DEFAULT_LEXICON_DIR) -> None:
        self.lexicon_dir = Path(lexicon_dir)
        with (self.lexicon_dir / "pronoun_oblique_map.json").open("r", encoding="utf-8") as fh:
            pron_lex = json.load(fh)
        with (self.lexicon_dir / "honorific_beneficiaries.json").open("r", encoding="utf-8") as fh:
            hon_lex = json.load(fh)

        self.erroneous_to_correct: Dict[str, str] = {
            normalize_nfc(k): normalize_nfc(v)
            for k, v in pron_lex["erroneous_to_correct"].items()
        }
        self.plural_suffixes: Tuple[str, ...] = tuple(
            normalize_nfc(s) for s in hon_lex["plural_suffixes"]
        )
        ka_gov = hon_lex["ka_lagi_governors"]
        self.ka_governors: Set[str] = set()
        for group in (
            "honorific_pronouns",
            "honorific_kinship_and_titles",
            "collective_and_institutional_nouns",
            "purposive_infinitive_stems_preferring_ka",
        ):
            self.ka_governors.update(normalize_nfc(w) for w in ka_gov.get(group, []))

        ko_gov = hon_lex["ko_lagi_governors"]
        self.ko_governors: Set[str] = {
            normalize_nfc(w) for w in ko_gov.get("singular_non_honorific_nouns", [])
        }
        self.compound_followers: Set[str] = {"लागि", "निम्ति", "निमित्त"}

    def _should_take_ka(self, stem: str) -> bool:
        if stem in self.ka_governors:
            return True
        if any(stem.endswith(sfx) for sfx in self.plural_suffixes):
            return True
        if stem.endswith("न") and len(stem) >= 3 and stem in self.ka_governors:
            return True
        return False

    def _should_take_ko(self, stem: str) -> bool:
        if stem in self.ko_governors and not any(
            stem.endswith(sfx) for sfx in self.plural_suffixes
        ):
            return True
        return False

    def verify_and_fix(self, sentence: str) -> PostprocessResult:
        """Apply deterministic NFC, oblique pronoun, and genitive linker verification."""
        original_nfc = normalize_nfc(sentence)
        if not original_nfc:
            return PostprocessResult(text="", applied_rules=[], integrity_ok=True)

        tokens = nepali_word_tokenize(original_nfc)
        updated = list(tokens)
        applied: List[str] = []

        # Pass 1: Oblique pronominal stem morphophonemics (e.g., ऊलाई -> उसलाई)
        for idx, tok in enumerate(updated):
            if tok in self.erroneous_to_correct:
                fixed = self.erroneous_to_correct[tok]
                updated[idx] = fixed
                applied.append(f"oblique:{tok}->{fixed}")

        # Pass 2: Split pronoun + standalone 'लाई' (e.g., 'ऊ लाई' -> 'उसलाई')
        merged: List[str] = []
        i = 0
        while i < len(updated):
            if i + 1 < len(updated) and updated[i + 1] == "लाई":
                combined = updated[i] + "लाई"
                if combined in self.erroneous_to_correct:
                    fixed = self.erroneous_to_correct[combined]
                    merged.append(fixed)
                    applied.append(f"oblique_merge:{updated[i]} लाई->{fixed}")
                    i += 2
                    continue
            merged.append(updated[i])
            i += 1
        updated = merged

        # Pass 3: Genitive linker agreement before लागि / निम्ति / निमित्त
        for idx in range(len(updated) - 1):
            tok, nxt = updated[idx], updated[idx + 1]
            if nxt not in self.compound_followers:
                continue
            if tok.endswith("को") and len(tok) > 2:
                stem = tok[:-2]
                if self._should_take_ka(stem):
                    fixed = stem + "का"
                    updated[idx] = fixed
                    applied.append(f"linker_ka:{tok} {nxt}->{fixed} {nxt}")
            elif tok.endswith("का") and len(tok) > 2:
                stem = tok[:-2]
                if self._should_take_ko(stem):
                    fixed = stem + "को"
                    updated[idx] = fixed
                    applied.append(f"linker_ko:{tok} {nxt}->{fixed} {nxt}")

        candidate = nepali_detokenize(updated)
        ok, _ = verify_matra_halant_integrity(original_nfc, candidate)
        if not ok:
            return PostprocessResult(
                text=original_nfc,
                applied_rules=["fallback_integrity_guard"],
                integrity_ok=False,
            )

        return PostprocessResult(text=candidate, applied_rules=applied, integrity_ok=True)

    def __call__(self, sentence: str) -> str:
        return self.verify_and_fix(sentence).text
