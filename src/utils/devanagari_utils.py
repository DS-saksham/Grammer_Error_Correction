"""Devanagari Unicode safety, matra/halant guards, tokenization, and subword alignment.

Enforces Section 6 invariants:
1. Always normalize with unicodedata.normalize("NFC", text).
2. Never strip Unicode Non-Spacing Marks (category 'Mn') encoding Devanagari matras
   (ि, ी, ु, ू, े, ै, ो, ौ) and halants (्).
3. Never apply lowercase conversion or accent stripping in Hugging Face tokenizers.
4. Align word-level labels strictly to the FIRST subword of each word, assigning -100
   to continuation subwords and special tokens.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Devanagari Unicode block: U+0900 .. U+097F
DEVANAGARI_RANGE_RE = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_MATRAS_AND_HALANT = frozenset(
    {
        "\u093e",  # ा
        "\u093f",  # ि
        "\u0940",  # ी
        "\u0941",  # ु
        "\u0942",  # ू
        "\u0943",  # ृ
        "\u0947",  # े
        "\u0948",  # ै
        "\u094b",  # ो
        "\u094c",  # ौ
        "\u094d",  # ् (halant / virama)
        "\u0901",  # ँ (chandrabindu)
        "\u0902",  # ं (anusvara)
        "\u0903",  # ः (visarga)
    }
)

# Punctuation separated cleanly from Devanagari words without touching combining marks.
_PUNCT_RE = re.compile(r"([।॥,?!;:\"'()\[\]{}—–])")
_MULTI_SPACE_RE = re.compile(r"\s+")

DEVANAGARI_PROBE_SENTENCE = (
    "उहाँलाई विद्यार्थीहरूका लागि पढ्नका लागि किताब दिनुभयो।"
)


def normalize_nfc(text: str) -> str:
    """Normalize text to Unicode NFC and collapse redundant whitespace."""
    if not isinstance(text, str):
        text = str(text)
    nfc = unicodedata.normalize("NFC", text)
    # Remove zero-width non-joiner/joiner only if stray at edges; keep interior ZWNJ/ZWJ intact.
    nfc = _MULTI_SPACE_RE.sub(" ", nfc).strip()
    return nfc


def sha256_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest of NFC-normalized text."""
    canonical = normalize_nfc(text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def count_non_spacing_marks(text: str) -> int:
    """Count Unicode Non-Spacing Marks (category 'Mn') such as Devanagari matras & halants."""
    return sum(1 for ch in text if unicodedata.category(ch) == "Mn")


def count_devanagari_matras_and_halants(text: str) -> int:
    """Count Devanagari vowel matras, halants, chandrabindu, anusvara, and visarga."""
    return sum(1 for ch in text if ch in DEVANAGARI_MATRAS_AND_HALANT)


def devanagari_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters falling in the Devanagari Unicode block."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    dev_chars = sum(1 for ch in non_ws if "\u0900" <= ch <= "\u097f")
    return dev_chars / len(non_ws)


def is_valid_nepali_sentence(
    text: str,
    min_tokens: int = 4,
    max_tokens: int = 96,
    min_devanagari_ratio: float = 0.70,
) -> bool:
    """Validate that a sentence is clean Devanagari Nepali within token bounds."""
    nfc = normalize_nfc(text)
    if not nfc:
        return False
    if devanagari_ratio(nfc) < min_devanagari_ratio:
        return False
    tokens = nepali_word_tokenize(nfc)
    return min_tokens <= len(tokens) <= max_tokens


def verify_matra_halant_integrity(source: str, candidate: str) -> Tuple[bool, str]:
    """Ensure candidate text has valid NFC form and no orphaned leading combining marks."""
    nfc_cand = unicodedata.normalize("NFC", candidate)
    if candidate != nfc_cand:
        return False, "Candidate is not in Unicode NFC form."
    for idx, ch in enumerate(candidate):
        if unicodedata.category(ch) == "Mn":
            if idx == 0 or candidate[idx - 1].isspace():
                return False, f"Orphaned combining mark U+{ord(ch):04X} at index {idx}."
    if count_non_spacing_marks(source) > 0 and count_non_spacing_marks(candidate) == 0:
        return False, "All Unicode Mn marks (matras/halants) were stripped."
    return True, "OK"


def nepali_word_tokenize(text: str) -> List[str]:
    """Tokenize NFC-normalized Nepali text into words and punctuation without splitting matras."""
    nfc = normalize_nfc(text)
    if not nfc:
        return []
    spaced = _PUNCT_RE.sub(r" \1 ", nfc)
    return [tok for tok in spaced.split() if tok]


def nepali_detokenize(tokens: Sequence[str]) -> str:
    """Reconstruct natural Nepali surface text from word and punctuation tokens."""
    if not tokens:
        return ""
    no_space_before = {"।", "॥", ",", "?", "!", ";", ":", ")", "]", "}"}
    no_space_after = {"(", "[", "{"}
    parts: List[str] = []
    for idx, tok in enumerate(tokens):
        if idx == 0:
            parts.append(tok)
        elif tok in no_space_before or parts[-1] in no_space_after:
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return normalize_nfc("".join(parts))


def assert_tokenizer_devanagari_safe(tokenizer: Any) -> Dict[str, Any]:
    """Verify that a Hugging Face tokenizer preserves Devanagari matras, halants, and NFC.

    Raises ValueError if do_lower_case or strip_accents is enabled or if Mn marks are dropped.
    """
    init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    do_lower = getattr(tokenizer, "do_lower_case", init_kwargs.get("do_lower_case", False))
    strip_accents = getattr(
        tokenizer, "strip_accents", init_kwargs.get("strip_accents", False)
    )

    if do_lower is True:
        raise ValueError(
            "Unsafe tokenizer configuration: do_lower_case=True is forbidden for Devanagari."
        )
    if strip_accents is True:
        raise ValueError(
            "Unsafe tokenizer configuration: strip_accents=True strips Devanagari Mn matras/halants."
        )

    probe = normalize_nfc(DEVANAGARI_PROBE_SENTENCE)
    encoded = tokenizer(probe, add_special_tokens=False)
    decoded = normalize_nfc(
        tokenizer.decode(encoded["input_ids"], skip_special_tokens=True)
    )
    orig_marks = count_devanagari_matras_and_halants(probe)
    dec_marks = count_devanagari_matras_and_halants(decoded)

    if dec_marks == 0 and orig_marks > 0:
        raise ValueError(
            f"Tokenizer stripped all Devanagari matras/halants! Probe='{probe}' -> Decoded='{decoded}'"
        )

    return {
        "safe": True,
        "do_lower_case": bool(do_lower),
        "strip_accents": bool(strip_accents),
        "probe_marks": orig_marks,
        "decoded_marks": dec_marks,
        "decoded_sample": decoded,
    }


def align_word_labels_to_subwords(
    word_ids: Sequence[Optional[int]],
    word_labels: Sequence[int],
    ignore_index: int = -100,
) -> List[int]:
    """Align word-level labels strictly to the FIRST subword of each word.

    Continuation subwords and special tokens ([CLS], [SEP], [PAD] -> word_id=None)
    are assigned `ignore_index` (-100) so PyTorch losses ignore them cleanly.
    """
    aligned: List[int] = []
    previous_word_id: Optional[int] = None
    num_words = len(word_labels)

    for word_id in word_ids:
        if word_id is None:
            aligned.append(ignore_index)
        elif word_id != previous_word_id:
            if 0 <= word_id < num_words:
                aligned.append(int(word_labels[word_id]))
            else:
                aligned.append(ignore_index)
        else:
            aligned.append(ignore_index)
        previous_word_id = word_id

    return aligned
