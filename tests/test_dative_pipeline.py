"""Comprehensive test suite for Nepali Dative Case (Sampradana Karaka) GEC.

Compatible with both `pytest -v tests/test_dative_pipeline.py` and
`python3 -m unittest -v tests/test_dative_pipeline.py`.
"""

from __future__ import annotations

import json
import py_compile
import unicodedata
import unittest
from pathlib import Path

import yaml

from src.data.dative_corruptor import DativeCorruptor
from src.data.dataset import (
    apply_edit_tags_to_tokens,
    build_dpo_preference_records,
    derive_word_edit_tags_and_karaka_roles,
)
from src.data.sampradana_miner import SampradanaMiner, build_stratified_splits
from src.evaluation.karaka_errant import KarakaErrantScorer, compute_f_beta
from src.evaluation.metrics import compute_clean_text_fpr, compute_gleu
from src.evaluation.statistical_tests import (
    format_results_latex,
    format_results_markdown,
    mcnemar_test,
    paired_bootstrap_resampling,
)
from src.models.dative_morph_postprocessor import DativeMorphPostprocessor
from src.utils.colab_env import profile_gpu
from src.utils.devanagari_utils import (
    align_word_labels_to_subwords,
    assert_tokenizer_devanagari_safe,
    count_devanagari_matras_and_halants,
    nepali_detokenize,
    nepali_word_tokenize,
    normalize_nfc,
    sha256_hash,
    verify_matra_halant_integrity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import peft  # noqa: F401

    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False


class _DummySafeTokenizer:
    do_lower_case = False
    strip_accents = False

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr(i) for i in ids)


class _DummyUnsafeTokenizer(_DummySafeTokenizer):
    do_lower_case = True


class TestDevanagariInvariants(unittest.TestCase):
    def test_nfc_normalization_and_matra_preservation(self):
        raw = unicodedata.normalize("NFD", "उहाँलाई   विद्यार्थीहरूका लागि किताब दिनुभयो।")
        nfc = normalize_nfc(raw)
        self.assertEqual(nfc, unicodedata.normalize("NFC", nfc))
        self.assertGreater(count_devanagari_matras_and_halants(nfc), 5)
        ok, msg = verify_matra_halant_integrity(raw, nfc)
        self.assertTrue(ok, msg)

    def test_tokenizer_safety_guard(self):
        res = assert_tokenizer_devanagari_safe(_DummySafeTokenizer())
        self.assertTrue(res["safe"])
        with self.assertRaises(ValueError):
            assert_tokenizer_devanagari_safe(_DummyUnsafeTokenizer())

    def test_first_subword_label_alignment(self):
        # Word 0 splits into 2 subwords, Word 1 into 3 subwords, surrounded by [CLS]/[SEP]/[PAD]
        word_ids = [None, 0, 0, 1, 1, 1, 2, None, None]
        word_labels = [3, 0, 5]
        aligned = align_word_labels_to_subwords(word_ids, word_labels, ignore_index=-100)
        self.assertEqual(aligned, [-100, 3, -100, 0, -100, -100, 5, -100, -100])

    def test_word_tokenize_detokenize_roundtrip(self):
        sent = "उहाँलाई हिजो राति ज्वरो आयो।"
        toks = nepali_word_tokenize(sent)
        self.assertEqual(toks[-1], "।")
        self.assertEqual(nepali_detokenize(toks), normalize_nfc(sent))


class TestMorphologyAndCorruption(unittest.TestCase):
    def setUp(self):
        self.corruptor = DativeCorruptor(seed=42)
        self.postproc = DativeMorphPostprocessor()

    def test_all_six_blueprint_oblique_pronouns_repaired(self):
        cases = [
            ("ऊलाई किताब दिनुहोस्।", "उसलाई किताब दिनुहोस्।"),
            ("योलाई राम्ररी हेर्नुहोस्।", "यसलाई राम्ररी हेर्नुहोस्।"),
            ("त्योलाई यहाँ ल्याउनुहोस्।", "त्यसलाई यहाँ ल्याउनुहोस्।"),
            ("कोलाई यो पत्र पठाउने?", "कसलाई यो पत्र पठाउने?"),
            ("जोलाई सहयोग चाहिन्छ।", "जसलाई सहयोग चाहिन्छ।"),
            ("हाम्रोलाई अवसर दिनुहोस्।", "हामीलाई अवसर दिनुहोस्।"),
        ]
        for bad, expected in cases:
            self.assertEqual(self.postproc(bad), normalize_nfc(expected))

    def test_genitive_linker_agreement_and_negative_controls(self):
        self.assertEqual(
            self.postproc("उहाँको लागि चिया ल्याउनुहोस्।"),
            normalize_nfc("उहाँका लागि चिया ल्याउनुहोस्।"),
        )
        self.assertEqual(
            self.postproc("विद्यार्थीहरूको लागि छात्रवृत्ति खुल्यो।"),
            normalize_nfc("विद्यार्थीहरूका लागि छात्रवृत्ति खुल्यो।"),
        )
        # Valid Karma Karaka negative control & singular linker must stay untouched
        karma = "रामले भाइलाई बोलायो।"
        self.assertEqual(self.postproc(karma), normalize_nfc(karma))
        singular = "रामको लागि किताब किनेँ।"
        self.assertEqual(self.postproc(singular), normalize_nfc(singular))

    def test_four_synthetic_error_types_and_clean_control(self):
        s_oblique = self.corruptor.corrupt_oblique_pronoun("रामले उसलाई किताब दियो।")
        self.assertIsNotNone(s_oblique)
        self.assertEqual(s_oblique.error_subtype, "DAT_PRON_OBLIQUE")
        self.assertIn("ऊलाई", s_oblique.source)

        s_case = self.corruptor.corrupt_case_confusion("मलाई भोक लाग्यो।")
        self.assertIsNotNone(s_case)
        self.assertEqual(s_case.error_subtype, "DAT_CASE_CONFUSION")
        self.assertIn("मैले", s_case.source)

        s_linker = self.corruptor.corrupt_linker_agreement("उहाँका लागि चिया पकाएँ।")
        self.assertIsNotNone(s_linker)
        self.assertEqual(s_linker.error_subtype, "DAT_LINKER_AGREE")
        self.assertIn("उहाँको", s_linker.source)

        s_omit = self.corruptor.corrupt_omit_or_insert("बहिनीलाई संगीत मन पर्छ।")
        self.assertIsNotNone(s_omit)
        self.assertEqual(s_omit.error_subtype, "DAT_OMIT_INS")
        self.assertNotEqual(s_omit.source, s_omit.target)

        clean = self.corruptor.make_clean_control("रामले भाइलाई बोलायो।")
        self.assertTrue(clean.is_clean_control)
        self.assertEqual(clean.source, clean.target)
        self.assertNotEqual(clean.dpo_rejected, clean.target)

    def test_seq2edit_tag_derivation_and_apply_roundtrip(self):
        oblique_map = json.loads(
            (REPO_ROOT / "src/data/lexicons/pronoun_oblique_map.json").read_text(encoding="utf-8")
        )
        src = "मैले भोक लाग्यो।"
        tgt = "मलाई भोक लाग्यो।"
        toks, tags, roles = derive_word_edit_tags_and_karaka_roles(
            src, tgt, oblique_map["erroneous_to_correct"]
        )
        self.assertEqual(tags[0], "$REPLACE_लाई")
        self.assertEqual(roles[0], "EXPERIENCER")
        reconstructed = apply_edit_tags_to_tokens(
            toks,
            tags,
            oblique_err_to_corr=oblique_map["erroneous_to_correct"],
            ergative_to_dative=oblique_map["ergative_to_dative_pronouns"],
        )
        self.assertEqual(reconstructed, normalize_nfc(tgt))


class TestMinerAndLeakageIsolation(unittest.TestCase):
    def test_miner_dedup_karma_control_and_zero_gold_leakage(self):
        miner = SampradanaMiner()
        rows = [
            {"text": "मलाई आज भोक लाग्यो।", "label": 0},
            {"text": "मलाई आज भोक लाग्यो।", "label": 0},  # exact duplicate
            {"text": "रामले भाइलाई बजारमा बोलायो।", "label": 0},  # Karma negative control
            {"text": "उहाँका लागि चिया ल्याउनुहोस्।", "label": 0},
            {"text": "रामले उसलाई किताब दियो।", "label": 0},
            {"text": "ऊलाई हिजो किताब दियो।", "label": 1},  # diagnostic error
        ]
        clean, diag = miner.mine_from_iterable(rows, max_clean=50, max_diagnostic_errors=10)
        self.assertEqual(len(clean), 4)  # deduplicated
        self.assertEqual(len(diag), 1)
        karma_flags = [m.is_karma_negative_control for m in clean if "बोलायो" in m.text]
        self.assertEqual(karma_flags, [True])

        corruptor = DativeCorruptor(seed=42)
        dataset = corruptor.generate_balanced_dataset([m.text for m in clean], clean_control_ratio=0.25)
        splits = build_stratified_splits(dataset, gold_per_subtype=1, gold_clean_count=1, seed=42)
        gold_hashes = {sha256_hash(r["target"]) for r in splits["gold"]}
        train_hashes = {sha256_hash(r["target"]) for r in splits["train"]}
        val_hashes = {sha256_hash(r["target"]) for r in splits["validation"]}
        self.assertTrue(gold_hashes.isdisjoint(train_hashes))
        self.assertTrue(gold_hashes.isdisjoint(val_hashes))

        dpo_triples = build_dpo_preference_records(dataset)
        self.assertTrue(all(t["chosen"] != t["rejected"] for t in dpo_triples))


class TestEvaluationAndStatistics(unittest.TestCase):
    def test_f05_exact_math(self):
        # TP=8, FP=2, FN=4 -> P=0.8, R=0.666667 -> F0.5 = 1.25*0.8*(2/3) / (0.25*0.8 + 2/3) = (2/3)/(13/15) = 10/13
        score = compute_f_beta(tp=8, fp=2, fn=4, beta=0.5)
        self.assertAlmostEqual(score.precision, 0.8, places=5)
        self.assertAlmostEqual(score.recall, 2.0 / 3.0, places=5)
        self.assertAlmostEqual(score.f0_5, 10.0 / 13.0, places=5)

    def test_karaka_errant_gleu_fpr_and_significance(self):
        scorer = KarakaErrantScorer()
        sources = [
            "ऊलाई किताब दियो।",
            "मैले भोक लाग्यो।",
            "उहाँको लागि चिया ल्याउनुहोस्।",
            "रामले भाइलाई बोलायो।",
        ]
        refs = [
            "उसलाई किताब दियो।",
            "मलाई भोक लाग्यो।",
            "उहाँका लागि चिया ल्याउनुहोस्।",
            "रामले भाइलाई बोलायो।",
        ]
        # System A: identity (0 corrections); System B: perfect corrections
        res_b = scorer.evaluate(sources, refs, refs, beta=0.5)
        self.assertAlmostEqual(res_b["overall"]["f0_5"], 1.0, places=5)
        self.assertEqual(res_b["per_subtype"]["DAT_PRON_OBLIQUE"]["tp"], 1)
        self.assertEqual(res_b["per_subtype"]["DAT_CASE_CONFUSION"]["tp"], 1)
        self.assertEqual(res_b["per_subtype"]["DAT_LINKER_AGREE"]["tp"], 1)

        gleu_b = compute_gleu(sources, refs, refs)
        self.assertAlmostEqual(gleu_b, 1.0, places=4)

        fpr_b = compute_clean_text_fpr(sources, refs, refs)
        self.assertEqual(fpr_b["clean_total"], 1)
        self.assertEqual(fpr_b["overcorrected"], 0)
        self.assertTrue(fpr_b["passes_2pct_target"])

        boot = paired_bootstrap_resampling(
            sources,
            sources,
            refs,
            refs,
            score_fn=lambda s, p, r: scorer.evaluate(s, p, r)["overall"]["f0_5"],
            n_resamples=200,
            alpha=0.01,
            seed=42,
        )
        self.assertGreater(boot["delta_b_minus_a"], 0.9)

        mcn = mcnemar_test(sources, refs, refs, alpha=0.01)
        self.assertEqual(mcn["b_only_correct"], 3)
        self.assertEqual(mcn["a_only_correct"], 0)

        rows = [
            {
                "model": "MuRIL",
                "regime": "dora",
                "precision": 0.92,
                "recall": 0.88,
                "f0_5": 0.912,
                "gleu": 0.895,
                "clean_fpr_pct": 1.2,
                "trainable_pct": 1.45,
                "latency_ms": 14.2,
            }
        ]
        self.assertIn("MuRIL", format_results_markdown(rows))
        self.assertIn(r"\toprule", format_results_latex(rows))


class TestConfigsNotebooksAndSyntax(unittest.TestCase):
    def test_yaml_configs_valid(self):
        yaml_files = list((REPO_ROOT / "configs").rglob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 6)
        for yf in yaml_files:
            data = yaml.safe_load(yf.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)

    def test_colab_notebooks_valid_nbformat_v4(self):
        nb_files = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(nb_files), 4)
        for nbf in nb_files:
            nb = json.loads(nbf.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 4)
            all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
            self.assertIn("drive.mount", all_src)
            self.assertIn("nvidia-smi", all_src)

    def test_all_python_files_compile(self):
        for pyf in list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "scripts").rglob("*.py")):
            py_compile.compile(str(pyf), doraise=True)

    def test_colab_gpu_profiler_cpu_fallback(self):
        prof = profile_gpu(seq2seq=False)
        self.assertGreaterEqual(prof.per_device_train_batch_size, 4)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local environment")
class TestPyTorchAndPEFTModels(unittest.TestCase):
    def test_encoder_seq2edit_tensor_shapes_and_focal_loss(self):
        from src.models.encoder_seq2edit import MultiTaskSeq2EditEncoder

        class _TinyEncoder(nn.Module):
            def __init__(self, hidden: int = 32):
                super().__init__()
                self.emb = nn.Embedding(100, hidden)
                self.layers = nn.ModuleList(
                    [nn.TransformerEncoderLayer(d_model=hidden, nhead=4, batch_first=True) for _ in range(8)]
                )

            def forward(self, input_ids, attention_mask=None, **kwargs):
                x = self.emb(input_ids)
                for layer in self.layers:
                    x = layer(x)
                return type("Out", (), {"last_hidden_state": x})()

        model = MultiTaskSeq2EditEncoder(
            encoder=_TinyEncoder(32),
            hidden_size=32,
            use_karaka_head=True,
            use_ged_gate=True,
            focal_gamma=2.0,
        )
        input_ids = torch.randint(0, 100, (2, 12))
        labels = torch.randint(0, 10, (2, 12))
        labels[:, 0] = -100
        karaka = torch.randint(0, 5, (2, 12))
        karaka[:, 0] = -100
        ged = torch.tensor([0, 1], dtype=torch.long)

        out = model(input_ids=input_ids, labels=labels, karaka_labels=karaka, ged_label=ged)
        self.assertEqual(out.edit_logits.shape, (2, 12, 10))
        self.assertEqual(out.karaka_logits.shape, (2, 12, 5))
        self.assertEqual(out.ged_logits.shape, (2, 2))
        self.assertIsNotNone(out.loss)
        out.loss.backward()

    @unittest.skipUnless(HAS_PEFT, "PEFT not installed in local environment")
    def test_peft_parameter_counts(self):
        from src.models.finetuning_factory import (
            apply_finetuning_regime,
            summarize_trainable_parameters,
        )

        class _TinyBlock(nn.Module):
            def __init__(self, d=32):
                super().__init__()
                self.query = nn.Linear(d, d)
                self.value = nn.Linear(d, d)

            def forward(self, x):
                return self.value(self.query(x))

        m_full = _TinyBlock()
        apply_finetuning_regime(m_full, "full_ft", paradigm="encoder")
        s_full = summarize_trainable_parameters(m_full)
        self.assertAlmostEqual(s_full["trainable_pct"], 100.0, places=2)

        m_lora = _TinyBlock()
        m_lora = apply_finetuning_regime(
            m_lora, "lora", paradigm="encoder", peft_cfg={"r": 4, "target_modules_encoder": ["query", "value"]}
        )
        s_lora = summarize_trainable_parameters(m_lora)
        self.assertLess(s_lora["trainable_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()
