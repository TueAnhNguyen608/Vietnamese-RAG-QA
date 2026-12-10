# 🇻🇳 Vietnamese Hybrid RAG & Extractive Question Answering (UIT-ViQuAD 2.0)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.45%2B-yellow.svg)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-QLoRA-green.svg)](https://huggingface.co/docs/peft)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-orange.svg)](https://www.gradio.app/)

An end-to-end **Vietnamese Open-Domain Question Answering** framework built and benchmarked on **UIT-ViQuAD 2.0** (covering both answerable and unanswerable adversarial questions).

This repository implements and systematically compares two architectures:
1. **Hybrid Retrieval-Augmented Generation (RAG):** Combines lexical (**BM25** with Vietnamese word segmentation) and dense semantic retrieval (**BGE-M3** via **Reciprocal Rank Fusion**), cross-encoder reranking (**BGE-Reranker-v2-m3**), and a **4-bit QLoRA** fine-tuned **Qwen2.5-3B-Instruct** generator trained on a balanced answerable/unanswerable dataset to mitigate hallucination.
2. **Extractive Question Answering (Baseline):** Fine-tunes **PhoBERT-base** with sliding-window chunking and null-score thresholding for direct span extraction (`start_logits` / `end_logits`).

---

## 📐 System Architecture

```text
[Vietnamese User Query]
          │
          ├──► BM25 Sparse Retrieval (pyvi) ────┐
          │                                     ├──► Reciprocal Rank Fusion (Top-15)
          └──► BGE-M3 Dense Retrieval (FAISS) ──┘                 │
                                                                  ▼
                                                 BGE-Reranker-v2-m3 (Top-3 Contexts)
                                                                  │
                        ┌─────────────────────────────────────────┴─────────────────────────────────────────┐
                        ▼                                                                                   ▼
     [Branch 1: Generative RAG]                                                          [Branch 2: Extractive QA]
     Anti-Hallucination System Prompt                                                    PhoBERT-base (Fine-tuned)
     + Qwen2.5-3B-Instruct (4-bit QLoRA)                                                 Direct Span Extraction
                        │                                                                                   │
                        ▼                                                                                   ▼
     Grounded Answer / Standardized Abstention                                           Extracted Text Span (Top-1)
```

---

## 📂 Repository Structure

```text
Vietnamese-RAG-QA/
├── app.py                           # Side-by-side interactive web demo (Gradio)
├── download_data.py                 # UIT-ViQuAD 2.0 dataset downloader and preprocessor
├── pyproject.toml                   # Project metadata and build configuration
├── requirements.txt                 # Python dependencies
├── data/
│   ├── raw/                         # Raw dataset splits (train.json, validation.json, test.json)
│   ├── processed/                   # Normalized text and deduplicated corpus
│   └── indexed/                     # FAISS vector index, embeddings, and document store
├── models/
│   ├── phobert-viquad-final/        # Fine-tuned PhoBERT-base checkpoints (generated after training)
│   └── qwen-viquad-lora/            # Fine-tuned Qwen2.5-3B QLoRA adapters (generated after training)
├── results/
│   ├── phobert_eval_validation.json # Detailed evaluation metrics for PhoBERT-base
│   └── rag_eval_validation.json     # Retrieval, QLoRA QA, hallucination, and error analysis logs
├── scripts/
│   ├── run_indexing.py              # Build knowledge base (1,665 passages) and FAISS index
│   ├── train_phobert.py             # Train PhoBERT-base Extractive QA model
│   ├── train_llm_lora.py            # Fine-tune Qwen2.5-3B-Instruct with 4-bit QLoRA
│   ├── run_evaluation.py            # Evaluate PhoBERT-base and tune abstention threshold
│   ├── run_rag_evaluation.py        # Benchmark Hybrid Retrieval, Reranker, and RAG pipeline
│   └── predict_test.py              # Run inference on the test split
├── src/
│   ├── api/                         # FastAPI inference endpoints
│   ├── configs/                     # System and hyperparameter configurations
│   ├── embedding/                   # BGE-M3 dense encoder wrapper
│   ├── evaluation/                  # EM, F1, Recall@K, MRR@10, and Hallucination Rate metrics
│   ├── ingestion/                   # Document normalization and deduplication pipeline
│   ├── rag/                         # System prompts and deterministic LLM answer generator
│   ├── retrieval/                   # HybridRetriever (BM25 + FAISS + RRF) and Cross-Encoder Reranker
│   ├── utils/                       # Logging and helper utilities
│   └── vectorstore/                 # FAISS IndexFlatIP management
└── tests/                           # Unit tests for retrieval and evaluation metrics
```

---

## ⚙️ Environment Setup

Requires **Python 3.10+** and a CUDA-enabled GPU (minimum **15 GB VRAM**, such as NVIDIA Tesla T4, is recommended for 4-bit QLoRA training and inference).

```bash
# 1. Clone the repository
git clone [https://github.com/TueAnhNguyen608/Vietnamese-RAG-QA.git](https://github.com/TueAnhNguyen608/Vietnamese-RAG-QA.git)
cd Vietnamese-RAG-QA

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 End-to-End Reproduction Guide

All datasets, FAISS vector indices, and model checkpoints are generated automatically via the scripts below (large binary weights are excluded from Git tracking).

### Step 1: Download Dataset & Build Vector Index
```bash
python download_data.py
python scripts/run_indexing.py
```

### Step 2: Train Models
```bash
# Train Extractive QA Baseline (PhoBERT-base)
python scripts/train_phobert.py

# Fine-tune Generative RAG Model (Qwen2.5-3B-Instruct + 4-bit QLoRA)
python scripts/train_llm_lora.py
```

### Step 3: Run Evaluation & Benchmarks
```bash
# Evaluate PhoBERT-base Extractive QA
python scripts/run_evaluation.py

# Evaluate Hybrid Retrieval (3,814 queries) & Generative RAG (500 stratified queries)
python scripts/run_rag_evaluation.py
```
Evaluation metrics and qualitative error cases are saved to `results/phobert_eval_validation.json` and `results/rag_eval_validation.json`.

### Step 4: Launch Interactive Gradio Demo
```bash
python app.py
```
Open `http://127.0.0.1:7860` in your browser to compare **Qwen2.5-3B + QLoRA (RAG)** and **PhoBERT-base (Extractive QA)** side by side.

---

## 📊 Experimental Results (UIT-ViQuAD 2.0 Validation)

### 1. Retrieval Performance (3,814 Queries — 1,665 Passages)

| Retrieval Strategy | Recall@1 (%) | Recall@3 (%) | Recall@5 (%) | MRR@10 (%) | Latency / Query |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 (Sparse Lexical) | 71.55 | 85.74 | 89.72 | 79.39 | 1.85 ms |
| BGE-M3 (Dense Semantic) | 70.45 | 86.94 | 91.61 | 79.36 | 2.27 ms |
| Hybrid Retrieval (BM25 + BGE-M3 via RRF) | 76.59 | 90.90 | 93.97 | 84.21 | 4.12 ms |
| **Hybrid + BGE-Reranker-v2-m3 (Ours)** | **87.89** | **95.60** | **96.67** | **91.72** | **120.24 ms** |

### 2. End-to-End QA & Hallucination Control (500 Stratified Samples)

| Model / Configuration | Overall EM (%) | Overall F1 (%) | Answerable EM (%) | Abstention Acc (%) | Hallucination Rate (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-3B-Instruct (Zero-shot 4-bit) | 28.00 | 50.19 | 28.24 | 27.45 | 72.55% |
| PhoBERT-base (Fine-tuned, τ = 0.0) | 47.25 | 57.88 | 51.87 | 36.69 | 63.31% |
| PhoBERT-base (Fine-tuned, τ = 0.5) | 46.85 | 58.24 | **53.52** | 31.61 | 68.39% |
| **Qwen2.5-3B + QLoRA (Proposed RAG)** | **49.60** | **62.88** | 40.92 | **69.28** | **30.72%** |

### Key Takeaways & System Trade-offs
* **Hallucination Mitigation:** Fine-tuning Qwen2.5-3B with 4-bit QLoRA on a balanced 70/30 (answerable/unanswerable) dataset reduces the hallucination rate from **72.55% to 30.72%**, outperforming PhoBERT-base in overall Exact Match (**49.60% vs. 47.25%**) and F1 (**62.88% vs. 57.88%**).
* **Resource & Latency Footprint (NVIDIA T4):** The entire 4-bit RAG pipeline fits within **7.8 GB VRAM**. While PhoBERT achieves near-instant inference (**144.7 ms** end-to-end), autoregressive decoding in Qwen2.5-3B takes **3.39 s/query**—highlighting a clear latency-vs-faithfulness trade-off for production deployment.

---

## 🧪 Unit Tests

```bash
pytest tests/
```

---

## 📚 Citation & Acknowledgments

If you use this codebase or reference our experimental setup, please cite the UIT-ViQuAD 2.0 dataset:

```bibtex
@inproceedings{nguyen-etal-2020-vietnamese,
    title = "A Vietnamese Dataset for Evaluating Machine Reading Comprehension",
    author = "Nguyen, Kiet Van and Nguyen, Duc-Vu and Nguyen, Anh Gia-Tuan and Nguyen, Ngan Luu-Thuy",
    booktitle = "Proceedings of the 28th International Conference on Computational Linguistics (COLING)",
    year = "2020",
    pages = "2595--2605"
}
```

**Author:** Tue Anh Nguyen — University of Engineering and Technology, Vietnam National University, Hanoi (VNU-UET).