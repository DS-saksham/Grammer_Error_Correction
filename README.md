# Nepali Dative Case (*Sampradana Karaka* — सम्प्रदान कारक) Grammatical Error Correction

> **Publication-Grade Research Repository** for:
> *"Parameter-Efficient and Linguistically-Guided Fine-Tuning for Low-Resource Case-Marker Correction: A Study on Nepali Dative Case (Sampradana Karaka)"*

## Overview

This repository implements an end-to-end, linguistically guided Grammatical Error Correction (GEC) framework specialized for **Nepali Dative Case (*Sampradana Karaka*)** while preserving valid non-dative sentences (including *Karma Karaka* accusative `लाई` and inanimate objects) untouched.

### Four Targeted Grammatical Phenomena
1. **Dative Postposition Omission & Redundant Insertion (`DAT_OMIT_INS`)**:
   - Recipient/Beneficiary marking with ditransitive verbs (`दिनु`, `पठाउनु`, `भन्नु`, `सिकाउनु`, `सुम्पनु`, `बाँड्नु`, `खुवाउनु`, `सुनाउनु`).
   - Experiencer Dative Subjects (`मलाई भोक लाग्यो`, `उहाँलाई ज्वरो आयो`, `बहिनीलाई संगीत मन पर्छ`, `तिमीलाई थाहा छ`).
   - Purposive infinitives (`-नलाई`, `-नका लागि`, e.g., `पढ्नका लागि`, `खानलाई`).
   - **Negative Controls**: Accusative `लाई` (*Karma Karaka*, e.g., `रामले भाइलाई बोलायो`) and inanimate direct objects that must not receive `लाई`.
2. **Case-Marker Substitution Confusion (`DAT_CASE_CONFUSION` / *Karaka Bhrama*)**:
   - Ergative `ले`, Locative `मा`, Instrumental `बाट`, or Genitive `को` erroneously substituted in dative contexts (`रामले भोक लाग्यो` → `रामलाई भोक लाग्यो`).
3. **Oblique Pronominal Stem Morphophonemics (`DAT_PRON_OBLIQUE`)**:
   - Mandatory oblique stem transformations before `लाई` (`ऊ + लाई → उसलाई`, `यो → यसलाई`, `त्यो → त्यसलाई`, `को → कसलाई`, `जो → जसलाई`, `हामी → हामीलाई`).
4. **Genitive Linker Agreement (`DAT_LINKER_AGREE`)**:
   - Honorific/plural vs. singular/non-honorific agreement in compound datives (`उहाँका लागि`, `विद्यार्थीहरूका लागि`, `देशका लागि` vs. `मेरो लागि`, `रामको लागि`).

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── configs/
│   ├── base_config.yaml
│   └── experiments/
│       ├── full_ft.yaml
│       ├── lora.yaml
│       ├── dora.yaml
│       ├── adapter_layerwise.yaml
│       └── multitask_dpo.yaml
├── src/
│   ├── utils/
│   │   ├── colab_env.py                  # Drive mount, GPU VRAM auto-scaler, crash-resilient resume
│   │   └── devanagari_utils.py           # NFC normalization, matra/halant guard, word-subword aligner
│   ├── data/
│   │   ├── lexicons/
│   │   │   ├── dative_verbs.json
│   │   │   ├── pronoun_oblique_map.json
│   │   │   └── honorific_beneficiaries.json
│   │   ├── sampradana_miner.py           # Streaming extractor for sumitaryal/nepali_grammatical_error_detection
│   │   ├── dative_corruptor.py           # 4-type synthetic corruptor + 25% Clean Control + DPO triples
│   │   └── dataset.py                    # Seq2Edit, Multi-Task, Seq2Seq & DPO PyTorch/HF datasets
│   ├── models/
│   │   ├── encoder_seq2edit.py           # Multi-Task Encoder (Edit Head + Focal Loss + Karaka Head + GED Gate)
│   │   ├── seq2seq_gec.py                # IndicBART / mT5 constrained minimal-edit Seq2Seq wrapper
│   │   ├── finetuning_factory.py         # Unified PEFT factory (Full-FT, LoRA, DoRA, Layer-Adapters)
│   │   └── dative_morph_postprocessor.py # Deterministic Devanagari oblique stem & matra verifier
│   └── evaluation/
│       ├── karaka_errant.py              # Span-level Precision, Recall, F0.5 by 4 Dative subtypes
│       ├── metrics.py                    # GLEU, Clean-Text FPR, Inference Latency, VRAM & Param stats
│       └── statistical_tests.py          # Paired Bootstrap Resampling & McNemar's test (p < 0.01)
├── scripts/
│   ├── prepare_data.py
│   ├── train_encoder.py
│   ├── train_seq2seq.py
│   └── run_q1_benchmark.py
├── notebooks/
│   ├── 01_Colab_Data_Mining_and_Synthetic_Gen.ipynb
│   ├── 02_Colab_Train_Encoder_Seq2Edit_PEFT.ipynb
│   ├── 03_Colab_Train_Seq2Seq_PEFT_and_DPO.ipynb
│   └── 04_Colab_Q1_Evaluation_and_LaTeX_Tables.ipynb
├── tests/
│   └── test_dative_pipeline.py
└── docs/
    └── Nepali_Sampradana_GEC_Technical_Report.pdf
```

---

## Pre-Trained Backbones & Five Fine-Tuning Regimes

| Paradigm | Backbones | Fine-Tuning Regimes |
| :--- | :--- | :--- |
| **Encoder-Only (`Seq2Edit` + Karaka + GED Gate)** | `NepBERTa/NepBERTa`, `google/muril-base-cased`, `ai4bharat/IndicBERTv2-MLM-only` | `full_ft`, `lora`, `dora`, `adapter_layerwise`, `multitask_dpo` (Stage 1) |
| **Encoder-Decoder (`Seq2Seq` Minimal-Edit)** | `ai4bharat/IndicBART`, `google/mt5-base` | `full_ft`, `lora`, `dora`, `multitask_dpo` (Stage 1 SFT + Stage 2 DPO/ORPO) |

---

## Quickstart: Google Colab Execution Workflow

1. **Data Mining & Synthetic Generation**: Open `notebooks/01_Colab_Data_Mining_and_Synthetic_Gen.ipynb` in Google Colab, mount Google Drive (`/content/drive/MyDrive/nepali_dative_gec/`), stream `sumitaryal/nepali_grammatical_error_detection`, mine Dative sentences, generate synthetic training splits + DPO triples, and export the isolated 1,500-sentence `NepSampradana-Gold` holdout benchmark.
2. **Encoder-Only Seq2Edit + PEFT Training**: Open `notebooks/02_Colab_Train_Encoder_Seq2Edit_PEFT.ipynb` and select the backbone (`NepBERTa`, `MuRIL`, `IndicBERTv2`) and regime (`full_ft`, `lora`, `dora`, `adapter_layerwise`, `multitask_dpo`). GPU VRAM auto-profiling configures `fp16`/`bf16`, micro-batch size, gradient accumulation, and `save_total_limit=2` Drive checkpoints with automatic `resume_from_checkpoint=True`.
3. **Seq2Seq PEFT + DPO Alignment**: Open `notebooks/03_Colab_Train_Seq2Seq_PEFT_and_DPO.ipynb` to train `IndicBART` and `mT5-base` with minimal-edit SFT followed by DPO/ORPO preference alignment targeting Clean-Text FPR < 2%.
4. **Q1 Evaluation & LaTeX Tables**: Open `notebooks/04_Colab_Q1_Evaluation_and_LaTeX_Tables.ipynb` to benchmark all checkpoints on `NepSampradana-Gold`, compute span-level $P, R, F_{0.5}$, GLEU, Clean-Text FPR, paired bootstrap resampling, McNemar's test ($p < 0.01$), and export publication-ready LaTeX tables.

---

## Local CLI Usage & Testing

```bash
# Run local unit tests (works with unittest or pytest)
python3 -m unittest tests/test_dative_pipeline.py
# Or with pytest (when installed):
pytest -v tests/test_dative_pipeline.py

# Prepare data (supports --local-demo for offline sanity runs)
python3 scripts/prepare_data.py --config configs/base_config.yaml --local-demo

# Train Encoder Seq2Edit
python3 scripts/train_encoder.py --base-config configs/base_config.yaml --exp-config configs/experiments/dora.yaml

# Train Seq2Seq + DPO
python3 scripts/train_seq2seq.py --base-config configs/base_config.yaml --exp-config configs/experiments/multitask_dpo.yaml

# Run Q1 Benchmark & Export LaTeX Tables
python3 scripts/run_q1_benchmark.py --base-config configs/base_config.yaml
```
