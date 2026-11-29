# 🇻🇳 Vietnamese RAG & Extractive Question Answering (UIT-ViQuAD 2.0)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.45%2B-yellow.svg)](https://huggingface.co/docs/transformers)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-orange.svg)](https://www.gradio.app/)

Hệ thống **Hỏi đáp Tiếng Việt trên miền kiến thức mở (Open-Domain Question Answering)** được xây dựng và đánh giá trên bộ dữ liệu **UIT-ViQuAD 2.0** (bao gồm cả câu hỏi có đáp án và câu hỏi không thể trả lời — *Unanswerable Questions*).

Dự án thực hiện đối chiếu toàn diện hai hướng tiếp cận:
1. **Retrieval-Augmented Generation (RAG):** Kết hợp truy hồi lai (**BM25** + **BGE-M3** qua **Reciprocal Rank Fusion**), tái xếp hạng ngữ nghĩa (**BGE-Reranker-v2-m3**) và sinh câu trả lời bằng **Qwen2.5-3B-Instruct** tinh chỉnh **4-bit QLoRA** nhằm tối ưu khả năng bám sát ngữ cảnh và chống ảo giác (*hallucination*).
2. **Extractive Question Answering:** Tinh chỉnh mô hình **PhoBERT-base** để trích xuất trực tiếp đoạn văn bản chứa câu trả lời (`start_logits` / `end_logits`).

---

## 📐 Kiến trúc Hệ thống

```text
[Câu hỏi người dùng]
       │
       ├──► BM25 Sparse Retrieval (pyvi) ────┐
       │                                     ├──► Reciprocal Rank Fusion (Top-15)
       └──► BGE-M3 Dense Retrieval (FAISS) ──┘                 │
                                                               ▼
                                              BGE-Reranker-v2-m3 (Top-3 Contexts)
                                                               │
                        ┌──────────────────────────────────────┴──────────────────────────────────────┐
                        ▼                                                                             ▼
     [Nhánh 1: Generative RAG]                                                      [Nhánh 2: Extractive QA]
     System Prompt chống ảo giác                                                   PhoBERT-base (Fine-tuned)
     + Qwen2.5-3B-Instruct (4-bit QLoRA)                                            Trích xuất Span trực tiếp
                        │                                                                             │
                        ▼                                                                             ▼
     Câu trả lời tổng hợp / Từ chối trả lời                                         Cụm từ trích xuất từ Top-1
```

---

## 📂 Cấu trúc Mã nguồn

```text
Vietnamese-RAG-QA/
├── app.py                          # Giao diện Web Demo đối chiếu trực tiếp (Gradio)
├── download_data.py                # Script tải và tiền xử lý bộ dữ liệu UIT-ViQuAD 2.0
├── pyproject.toml                  # Cấu hình dự án & thông tin gói
├── requirements.txt                # Danh sách thư viện phụ thuộc
├── data/
│   ├── raw/                        # Dữ liệu gốc (train.json, validation.json, test.json)
│   ├── processed/                  # Dữ liệu đã chuẩn hóa
│   └── indexed/                    # Chỉ mục FAISS (viquad.faiss), embeddings & documents.json
├── models/
│   ├── phobert-viquad-final/       # Trọng số PhoBERT-base sau khi fine-tune
│   └── qwen-viquad-lora/           # Trọng số LoRA Adapter của Qwen2.5-3B-Instruct
├── results/
│   ├── phobert_eval_validation.json# Kết quả đánh giá chi tiết của PhoBERT-base
│   └── rag_eval_validation.json    # Kết quả đánh giá Truy hồi, QLoRA & 30 mẫu phân tích lỗi
├── scripts/
│   ├── run_indexing.py             # Xây dựng Knowledge Base & Vector Index (BGE-M3 + FAISS)
│   ├── train_phobert.py            # Huấn luyện mô hình PhoBERT-base Extractive QA
│   ├── train_llm_lora.py           # Tinh chỉnh Qwen2.5-3B-Instruct với 4-bit QLoRA
│   ├── run_evaluation.py           # Đánh giá PhoBERT trên tập Validation
│   ├── run_rag_evaluation.py       # Đánh giá toàn diện Pipeline RAG & tỷ lệ ảo giác
│   └── predict_test.py             # Sinh dự đoán trên tập Test
├── src/
│   ├── api/                        # FastAPI endpoints
│   ├── configs/                    # Cấu hình tham số hệ thống
│   ├── embedding/                  # Module mã hóa văn bản BGE-M3
│   ├── evaluation/                 # Tính toán EM, F1, Recall@K, MRR & Hallucination Rate
│   ├── ingestion/                  # Nạp dữ liệu & chia đoạn (chunking)
│   ├── rag/                        # Prompt template chống ảo giác & bộ sinh câu trả lời
│   ├── retrieval/                  # Hybrid Retriever (BM25 + Dense + RRF) & Cross-Encoder Reranker
│   ├── utils/                      # Logging & tiện ích
│   └── vectorstore/                # Quản lý FAISS Vector Store
└── tests/                          # Unit tests cho metrics và retrieval
```

---

## ⚙️ Cài đặt Môi trường

Yêu cầu **Python 3.10+** và GPU hỗ trợ CUDA (khuyến nghị tối thiểu **15GB VRAM** như NVIDIA T4 để chạy suy luận 4-bit).

```bash
# 1. Clone repository
git clone [https://github.com/TueAnhNguyen608/Vietnamese-RAG-QA.git](https://github.com/TueAnhNguyen608/Vietnamese-RAG-QA.git)
cd Vietnamese-RAG-QA

# 2. Tạo môi trường ảo và cài đặt thư viện
python -m venv .venv
source .venv/bin/activate        # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 📦 Tải Dữ liệu & Trọng số Mô hình (Pretrained Checkpoints)

Do giới hạn dung lượng của GitHub, các tệp chỉ mục vector lớn và trọng số mô hình đã huấn luyện được lưu trữ ngoài:

* **Trọng số mô hình & Chỉ mục dữ liệu (`vietnamese_rag_qa_outputs.zip`):** `[Cập nhật đường link Google Drive / Kaggle Dataset của nhóm tại đây]`
* Sau khi tải về, giải nén vào thư mục gốc của dự án sao cho khớp với cấu trúc `data/indexed/` và `models/` ở trên.

---

## 🚀 Hướng dẫn Chạy & Tái tạo Kết quả Thực nghiệm

### Bước 1: Tải dữ liệu & Xây dựng Chỉ mục Tìm kiếm
```bash
python download_data.py
python scripts/run_indexing.py
```

### Bước 2: Huấn luyện Mô hình (Tùy chọn nếu đã tải trọng số)
```bash
# Huấn luyện PhoBERT-base Extractive QA
python scripts/train_phobert.py

# Tinh chỉnh Qwen2.5-3B-Instruct bằng 4-bit QLoRA
python scripts/train_llm_lora.py
```

### Bước 3: Chạy Đánh giá Thực nghiệm
```bash
# Đánh giá PhoBERT trên 3.814 mẫu Validation
python scripts/run_evaluation.py

# Đánh giá tầng Truy hồi (3.814 mẫu) & Sinh câu trả lời RAG (500 mẫu)
python scripts/run_rag_evaluation.py
```
Kết quả chi tiết được lưu tự động tại `results/phobert_eval_validation.json` và `results/rag_eval_validation.json`.

### Bước 4: Khởi chạy Giao diện Web Demo (Gradio)
```bash
python app.py
```
Mở trình duyệt tại địa chỉ cục bộ `http://127.0.0.1:7860` (hoặc đường dẫn công khai `*.gradio.live` hiển thị trên terminal).

---

## 📊 Kết quả Thực nghiệm trên UIT-ViQuAD 2.0 (Validation)

### 1. Hiệu năng Tầng Truy hồi (3.814 mẫu — 1.665 đoạn văn)

| Phương pháp Truy hồi | Recall@1 (%) | Recall@3 (%) | Recall@5 (%) | MRR@10 (%) |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Sparse Lexical) | 71.55 | 85.74 | 89.72 | 79.39 |
| BGE-M3 (Dense Semantic) | 70.45 | 86.94 | 91.61 | 79.36 |
| Hybrid Retrieval (BM25 + BGE-M3 via RRF) | 76.59 | 90.90 | 93.97 | 84.21 |
| **Hybrid + BGE-Reranker-v2-m3 (Đề xuất)** | **87.89** | **95.60** | **96.67** | **91.72** |

*Độ trễ trung bình tầng truy hồi lai: **4.12 ms**; tái xếp hạng Cross-Encoder: **116.12 ms**.*

### 2. So sánh Chất lượng Hỏi đáp & Khả năng Chống Ảo giác

| Mô hình / Cấu hình | Overall EM (%) | Overall F1 (%) | Abstention Acc (Unans.) (%) | Hallucination Rate (↓) (%) |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-3B-Instruct (Zero-shot 4-bit) | 28.00 | 50.19 | 27.45 | 72.55 |
| PhoBERT-base (Fine-tuned Extractive, $t=0.0$) | 47.25 | 57.88 | 36.69 | 63.31 |
| **Qwen2.5-3B-Instruct + QLoRA (RAG Đề xuất)** | **49.60** | **62.88** | **69.28** | **30.72** |

* **Giảm ảo giác vượt trội:** Tinh chỉnh QLoRA kết hợp dữ liệu cân bằng (câu hỏi có đáp án và không có đáp án) giúp giảm tỷ lệ ảo giác từ **72.55%** xuống còn **30.72%**, đồng thời nâng độ chính xác từ chối câu hỏi ngoài phạm vi từ **27.45%** lên **69.28%**.
* **Hiệu năng tổng thể:** Hệ thống RAG + QLoRA đạt **49.60% EM** và **62.88% F1**, vượt qua mô hình trích xuất chuyên biệt PhoBERT-base (**47.25% EM**, **57.88% F1**).

---

## 🧪 Kiểm thử Tự động (Unit Tests)

```bash
pytest tests/
```