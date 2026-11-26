import json
import os
import time
import numpy as np
import streamlit as st
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from scripts.run_evaluation import get_raw_prediction
from src.configs.settings import settings
from src.embedding.embedder import BGEEmbedder
from src.rag.generator import QwenRAGGenerator
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import BGEReranker

st.set_page_config(page_title="Vietnamese QA & RAG Demo", page_icon="🇻🇳", layout="wide")


@st.cache_resource
def load_retrieval_system():
    with open(os.path.join(settings.INDEX_DIR, "documents.json"), "r", encoding="utf-8") as f:
        documents = json.load(f)
    doc_embeddings = np.load(os.path.join(settings.INDEX_DIR, "doc_embeddings.npy"))
    embedder = BGEEmbedder(settings.EMBEDDING_MODEL)
    retriever = HybridRetriever(documents, doc_embeddings)
    reranker = BGEReranker(settings.RERANKER_MODEL)
    return documents, embedder, retriever, reranker


@st.cache_resource
def load_phobert():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(settings.PHOBERT_OUTPUT_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(settings.PHOBERT_OUTPUT_DIR).to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource
def load_rag_llm():
    lora_dir = settings.LORA_OUTPUT_DIR if os.path.exists(settings.LORA_OUTPUT_DIR) else None
    return QwenRAGGenerator(settings.LLM_MODEL, lora_path=lora_dir)


st.title("🇻🇳 Hệ thống Hỏi – Đáp Tiếng Việt (Extractive QA vs. 2-Stage RAG)")
st.caption("So sánh mô hình trích xuất PhoBERT và kiến trúc Hybrid Retrieval (BM25 + BGE-M3 + Reranker) + Qwen2.5 QLoRA")

with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống")
    mode = st.radio(
        "Chế độ hoạt động:",
        ["So sánh cả 2 (PhoBERT & RAG)", "Chỉ RAG (Kho tri thức toàn cục)", "Chỉ PhoBERT (Đoạn văn cố định)"],
    )
    default_th = settings.get_phobert_threshold()
    abstain_threshold = st.slider("Ngưỡng từ chối PhoBERT (Threshold)", -5.0, 5.0, default_th, 0.25)

    st.divider()
    st.header("📌 Câu hỏi mẫu nhanh")
    sample_file = os.path.join(settings.DATA_RAW_PATH, "validation.json")
    sample_q, sample_ctx = "", ""
    if os.path.exists(sample_file):
        with open(sample_file, "r", encoding="utf-8") as f:
            val_samples = json.load(f)[:50]
        idx = st.selectbox(
            "Chọn câu hỏi từ tập Validation:",
            range(len(val_samples)),
            format_func=lambda i: f"[{i+1}] {val_samples[i]['question'][:55]}...",
        )
        if st.button("Nạp mẫu này"):
            sample_q = val_samples[idx]["question"]
            sample_ctx = val_samples[idx]["context"]

question = st.text_input("Nhập câu hỏi tiếng Việt của bạn:", value=sample_q, placeholder="Ví dụ: Đại học Quốc gia TP.HCM thành lập vào ngày nào?")
custom_context = st.text_area(
    "Ngữ cảnh đầu vào (Bắt buộc cho PhoBERT; để trống nếu muốn RAG tự tìm trong kho tri thức):",
    value=sample_ctx,
    height=150,
)

if st.button("🚀 Tìm câu trả lời", type="primary") and question.strip():
    retrieved_contexts = []
    rerank_scores = []

    if "RAG" in mode:
        with st.spinner("Đang truy xuất Hybrid (BM25 + BGE-M3) & Reranking..."):
            documents, embedder, retriever, reranker = load_retrieval_system()
            t_ret = time.time()
            q_emb = embedder.encode_queries([question])[0]
            hybrid_hits = [idx for idx, _ in retriever.search_hybrid(question, q_emb, top_k=10)]
            reranked = reranker.rerank_batch([question], [hybrid_hits], documents, top_k=3)[0]
            ret_ms = (time.time() - t_ret) * 1000

            retrieved_contexts = [documents[idx] for idx, _ in reranked]
            rerank_scores = [score for _, score in reranked]

        st.subheader(f"📚 Top-3 đoạn văn truy xuất được ({ret_ms:.1f} ms)")
        for rank, (ctx, sc) in enumerate(zip(retrieved_contexts, rerank_scores), start=1):
            with st.expander(f"Đoạn #{rank} — Reranker Score: {sc:.4f}", expanded=(rank == 1)):
                st.write(ctx)

    col1, col2 = st.columns(2)

    if "PhoBERT" in mode:
        with col1:
            st.markdown("### ⚡ PhoBERT (Extractive QA)")
            target_ctx = custom_context.strip() if custom_context.strip() else (retrieved_contexts[0] if retrieved_contexts else "")
            if not target_ctx:
                st.warning("Vui lòng nhập ngữ cảnh hoặc chạy chế độ So sánh để tự lấy Top-1 ngữ cảnh.")
            else:
                pho_tok, pho_model, device = load_phobert()
                t0 = time.time()
                ans, best_sc, null_sc = get_raw_prediction(question, target_ctx, pho_tok, pho_model, device)
                pho_ms = (time.time() - t0) * 1000

                if (null_sc - best_sc) > abstain_threshold or not ans:
                    st.error("🚫 KHÔNG CÓ THÔNG TIN (Mô hình từ chối trả lời)")
                else:
                    st.success(f"**Đáp án:** {ans}")
                st.caption(f"Thời gian: **{pho_ms:.1f} ms** | Span Score: `{best_sc:.2f}` | Null Score: `{null_sc:.2f}`")

    if "RAG" in mode:
        with col2:
            st.markdown("### 🧠 RAG + Qwen2.5 (Generative QA)")
            rag_llm = load_rag_llm()
            ctxs_for_llm = [custom_context.strip()] if custom_context.strip() else retrieved_contexts
            t0 = time.time()
            rag_ans = rag_llm.generate(question, ctxs_for_llm, max_new_tokens=64)
            gen_ms = (time.time() - t0) * 1000

            if not rag_ans:
                st.error("🚫 KHÔNG CÓ THÔNG TIN (Chống ảo giác kích hoạt)")
            else:
                st.success(f"**Đáp án:** {rag_ans}")
            tag = "QLoRA Fine-tuned" if rag_llm.is_lora else "Base 4-bit"
            st.caption(f"Thời gian sinh: **{gen_ms:.1f} ms** | Phiên bản: `{tag}`")