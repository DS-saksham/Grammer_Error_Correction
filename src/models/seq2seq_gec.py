"""Encoder-Decoder (Seq2Seq) wrapper for IndicBART and mT5-base with constrained minimal-edit decoding."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.devanagari_utils import (
    assert_tokenizer_devanagari_safe,
    nepali_word_tokenize,
    normalize_nfc,
    verify_matra_halant_integrity,
)


def compute_token_overlap_ratio(source: str, candidate: str) -> float:
    """Compute token Jaccard overlap to guard against hallucinated or excessive Seq2Seq rewrites."""
    src_toks = set(nepali_word_tokenize(normalize_nfc(source)))
    cand_toks = set(nepali_word_tokenize(normalize_nfc(candidate)))
    if not src_toks and not cand_toks:
        return 1.0
    union = src_toks | cand_toks
    return len(src_toks & cand_toks) / max(1, len(union))


class Seq2SeqDativeGEC:
    """Minimal-edit Seq2Seq GEC wrapper supporting ai4bharat/IndicBART and google/mt5-base."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        task_prefix: str = "नेपाली सम्प्रदान कारक सुधार: ",
        min_token_overlap: float = 0.55,
        max_len_delta_ratio: float = 0.35,
        postprocessor: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.task_prefix = normalize_nfc(task_prefix)
        self.min_token_overlap = min_token_overlap
        self.max_len_delta_ratio = max_len_delta_ratio
        self.postprocessor = postprocessor

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        task_prefix: str = "नेपाली सम्प्रदान कारक सुधार: ",
        min_token_overlap: float = 0.55,
        postprocessor: Optional[Any] = None,
    ) -> "Seq2SeqDativeGEC":
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            do_lower_case=False,
            strip_accents=False,
            use_fast=True,
        )
        assert_tokenizer_devanagari_safe(tokenizer)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
        return cls(
            model=model,
            tokenizer=tokenizer,
            task_prefix=task_prefix,
            min_token_overlap=min_token_overlap,
            postprocessor=postprocessor,
        )

    def _select_minimal_edit_beam(self, source: str, candidates: List[str]) -> str:
        """Select the highest-ranked beam candidate that obeys Devanagari integrity & minimal-edit bounds."""
        src_nfc = normalize_nfc(source)
        src_len = max(1, len(nepali_word_tokenize(src_nfc)))

        for cand in candidates:
            cand_nfc = normalize_nfc(cand)
            if not cand_nfc:
                continue
            ok, _ = verify_matra_halant_integrity(src_nfc, cand_nfc)
            if not ok:
                continue
            overlap = compute_token_overlap_ratio(src_nfc, cand_nfc)
            cand_len = len(nepali_word_tokenize(cand_nfc))
            len_delta = abs(cand_len - src_len) / src_len
            if overlap >= self.min_token_overlap and len_delta <= self.max_len_delta_ratio:
                return cand_nfc

        # Conservative fallback: preserve original source sentence rather than hallucinate
        return src_nfc

    def correct_batch(
        self,
        sentences: List[str],
        num_beams: int = 4,
        num_return_sequences: int = 4,
        max_new_tokens: int = 128,
        length_penalty: float = 1.0,
    ) -> List[str]:
        """Run constrained minimal-edit beam decoding over a batch of Nepali sentences."""
        import torch

        self.model.eval()
        device = next(self.model.parameters()).device
        nfc_sources = [normalize_nfc(s) for s in sentences]
        prompts = [f"{self.task_prefix}{s}" for s in nfc_sources]

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=160,
        ).to(device)

        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=min(num_beams, num_return_sequences),
                max_new_tokens=max_new_tokens,
                length_penalty=length_penalty,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        k = min(num_beams, num_return_sequences)
        predictions: List[str] = []
        for idx, src in enumerate(nfc_sources):
            beams = decoded[idx * k : (idx + 1) * k]
            best = self._select_minimal_edit_beam(src, beams)
            if self.postprocessor is not None:
                best = self.postprocessor(best)
            predictions.append(best)
        return predictions
