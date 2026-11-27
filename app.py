import json
import os
import time
import torch
import numpy as np
import gradio as gr
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    BitsAndBytesConfig,
    pipeline,
)
from peft import PeftModel

try:
    from pyvi import ViTokenizer
    def tokenize_vi(text: str):
        return ViTokenizer.tokenize(text).lower().split()
except ImportError:
    def tokenize_vi(text: str):
        return text.lower().split()

# ==============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN & HỆ THỐNG
# ==============================================================================
BASE_LLM_ID = "Qwen/Qwen2.5-3B-Instruct"
LORA_ADAPTER_DIR = "./models/qwen-viquad-lora"
PHOBERT_DIR = "./models/phobert-viquad-final"
DOCS_PATH = "./data/indexed/documents.json"
EMB_PATH = "./data/indexed/doc_embeddings.npy"

DENSE_MODEL_ID = "BAAI/bge-m3"
RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"

SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp tiếng Việt trung thực và chính xác. "
    "Nhiệm vụ của bạn là trả lời câu hỏi CHỈ dựa trên các đoạn ngữ cảnh được cung cấp dưới đây. "
    "Nếu ngữ cảnh có chứa câu trả lời, hãy trích xuất hoặc diễn đạt lại thật ngắn gọn, chính xác. "
    "Nếu ngữ cảnh KHÔNG chứa thông tin để trả lời câu hỏi, tuyệt đối không tự suy diễn hay bịa đặt, "
    "hãy trả lời đúng câu: \"Xin lỗi, thông tin được cung cấp không đủ để trả lời câu hỏi này.\""
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Đang khởi tạo hệ thống trên thiết bị: {device.upper()}")

# ==============================================================================
# 2. NẠP DỮ LIỆU & XÂY DỰNG HYBRID RETRIEVER + RERANKER
# ==============================================================================
with open(DOCS_PATH, "r", encoding="utf-8") as f:
    raw_docs = json.load(f)

documents = []
for item in raw_docs:
    if isinstance(item, str):
        documents.append(item)
    elif isinstance(item, dict):
        documents.append(item.get("text") or item.get("context") or item.get("content") or str(item))

print(f"Đã nạp {len(documents)} đoạn văn bản vào Knowledge Base.")

tokenized_corpus = [tokenize_vi(doc) for doc in documents]
bm25 = BM25Okapi(tokenized_corpus)

dense_encoder = SentenceTransformer(DENSE_MODEL_ID, device=device)
if os.path.exists(EMB_PATH):
    doc_embeddings = np.load(EMB_PATH)
    # Chuẩn hóa L2 để tính Cosine Similarity bằng tích vô hướng
    norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_embeddings = doc_embeddings / np.clip(norms, 1e-12, None)
else:
    doc_embeddings = dense_encoder.encode(documents, normalize_embeddings=True, show_progress_bar=True)

reranker = CrossEncoder(RERANKER_MODEL_ID, device=device)

def hybrid_retrieve_and_rerank(query: str, top_k: int = 3, candidate_k: int = 15):
    # 1. BM25 Sparse Retrieval
    bm25_scores = bm25.get_scores(tokenize_vi(query))
    bm25_top = np.argsort(bm25_scores)[::-1][:candidate_k]

    # 2. Dense BGE-M3 Retrieval
    q_emb = dense_encoder.encode([query], normalize_embeddings=True)[0]
    dense_scores = np.dot(doc_embeddings, q_emb)
    dense_top = np.argsort(dense_scores)[::-1][:candidate_k]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores = {}
    k_rrf = 60
    for rank, idx in enumerate(bm25_top):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (k_rrf + rank + 1)
    for rank, idx in enumerate(dense_top):
        rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (k_rrf + rank + 1)

    candidates = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:candidate_k]

    # 4. Cross-Encoder Reranking
    pairs = [[query, documents[idx]] for idx in candidates]
    ce_scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)[:top_k]

    results = []
    for idx, score in ranked:
        results.append({
            "doc_id": idx,
            "score": float(score),
            "text": documents[idx],
        })
    return results

# ==============================================================================
# 3. NẠP MÔ HÌNH PHOBERT (EXTRACTIVE) & QWEN2.5-3B QLORA (GENERATIVE)
# ==============================================================================
print("Đang nạp PhoBERT Extractive QA...")
phobert_tokenizer = AutoTokenizer.from_pretrained(PHOBERT_DIR)
phobert_model = AutoModelForQuestionAnswering.from_pretrained(PHOBERT_DIR)
phobert_qa = pipeline(
    "question-answering",
    model=phobert_model,
    tokenizer=phobert_tokenizer,
    device=0 if device == "cuda" else -1,
)

print("Đang nạp Qwen2.5-3B-Instruct (4-bit) + LoRA Adapter...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
llm_tokenizer = AutoTokenizer.from_pretrained(BASE_LLM_ID)
base_llm = AutoModelForCausalLM.from_pretrained(
    BASE_LLM_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
llm_model = PeftModel.from_pretrained(base_llm, LORA_ADAPTER_DIR)
llm_model.eval()

def generate_rag_answer(query: str, contexts: list[str]) -> str:
    context_block = "\n\n".join([f"[Đoạn {i+1}]: {c}" for i, c in enumerate(contexts)])
    user_prompt = f"Ngữ cảnh:\n{context_block}\n\nCâu hỏi: {query}\nCâu trả lời:"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = llm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = llm_tokenizer(prompt_text, return_tensors="pt").to(llm_model.device)
    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=llm_tokenizer.eos_token_id,
        )
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    return llm_tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

def run_phobert(query: str, context: str) -> tuple[str, float]:
    # PhoBERT giới hạn 256 token nên cắt gọn ngữ cảnh an toàn
    res = phobert_qa(question=query, context=context[:1200])
    return res["answer"], float(res["score"])

# ==============================================================================
# 4. HÀM XỬ LÝ GIAO DIỆN GRADIO
# ==============================================================================
def qa_knowledge_base(query: str):
    if not query or not query.strip():
        return "Vui lòng nhập câu hỏi.", "", ""

    # Bước 1: Retrieval + Rerank
    t0 = time.time()
    retrieved = hybrid_retrieve_and_rerank(query, top_k=3)
    t_ret = (time.time() - t0) * 1000
    contexts = [r["text"] for r in retrieved]

    # Bước 2: Qwen2.5-3B QLoRA
    t1 = time.time()
    rag_ans = generate_rag_answer(query, contexts)
    t_rag = (time.time() - t1) * 1000

    # Bước 3: PhoBERT trên đoạn Top-1
    t2 = time.time()
    pb_ans, pb_score = run_phobert(query, contexts[0])
    t_pb = (time.time() - t2) * 1000

    rag_display = (
        f"### {rag_ans}\n\n"
        f"⏱️ *Truy hồi: {t_ret:.0f} ms | Sinh câu trả lời: {t_rag:.0f} ms | Tổng: {t_ret + t_rag:.0f} ms*"
    )
    pb_display = (
        f"### {pb_ans}\n\n"
        f"📊 *Độ tin cậy trích xuất: {pb_score:.2%} | Thời gian: {t_pb:.0f} ms*"
    )

    docs_md = ""
    for i, r in enumerate(retrieved, 1):
        docs_md += f"**Top {i} (Doc #{r['doc_id']} — Điểm Reranker: `{r['score']:.4f}`):**\n> {r['text']}\n\n"

    return rag_display, pb_display, docs_md

def qa_custom_context(context: str, query: str):
    if not context.strip() or not query.strip():
        return "Vui lòng nhập đầy đủ cả đoạn ngữ cảnh và câu hỏi.", ""

    t1 = time.time()
    rag_ans = generate_rag_answer(query, [context])
    t_rag = (time.time() - t1) * 1000

    t2 = time.time()
    pb_ans, pb_score = run_phobert(query, context)
    t_pb = (time.time() - t2) * 1000

    rag_display = f"### {rag_ans}\n\n⏱️ *Thời gian xử lý: {t_rag:.0f} ms*"
    pb_display = f"### {pb_ans}\n\n📊 *Độ tin cậy: {pb_score:.2%} | Thời gian: {t_pb:.0f} ms*"
    return rag_display, pb_display

# ==============================================================================
# 5. KHỞI TẠO GIAO DIỆN WEB (GRADIO BLOCKS)
# ==============================================================================
with gr.Blocks(theme=gr.themes.Soft(), title="Hệ thống Hỏi đáp Tiếng Việt - RAG & Extractive QA") as demo:
    gr.Markdown(
        """
        # 🇻🇳 Hệ thống Hỏi đáp Tiếng Việt (UIT-ViQuAD 2.0)
        **Kiến trúc:** Hybrid Retrieval (`BM25` + `BGE-M3` RRF) $\rightarrow$ `BGE-Reranker-v2-m3` $\rightarrow$ `Qwen2.5-3B-Instruct (QLoRA)` đối chiếu với `PhoBERT-base`.
        """
    )

    with gr.Tabs():
        with gr.TabItem("🔍 Hỏi đáp trên Kho tài liệu (End-to-End RAG)"):
            with gr.Row():
                query_input = gr.Textbox(
                    label="Nhập câu hỏi tiếng Việt",
                    placeholder="Ví dụ: Ai là người sáng lập ra triều đại nhà Lý? Hoặc thử hỏi một thông tin không có trong tài liệu...",
                    lines=2,
                    scale=4,
                )
                submit_btn = gr.Button("🚀 Hỏi hệ thống", variant="primary", scale=1)

            gr.Examples(
                examples=[
                    ["Việt Nam có diện tích bao nhiêu km vuông?"],
                    ["Chiến thắng Điện Biên Phủ diễn ra vào năm nào?"],
                    ["Giá cổ phiếu của tập đoàn Apple ngày hôm qua là bao nhiêu đô la?"],
                ],
                inputs=query_input,
                label="Câu hỏi mẫu (bao gồm câu hỏi ngoài dữ liệu để kiểm tra khả năng chống ảo giác)",
            )

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🤖 Qwen2.5-3B + QLoRA (RAG Generative)")
                    rag_output = gr.Markdown()
                with gr.Column():
                    gr.Markdown("#### 📌 PhoBERT-base (Extractive QA trên Top-1)")
                    pb_output = gr.Markdown()

            gr.Markdown("---")
            gr.Markdown("#### 📚 Top-3 Đoạn văn được truy hồi & xếp hạng lại (Reranked Contexts)")
            retrieved_output = gr.Markdown()

            submit_btn.click(
                fn=qa_knowledge_base,
                inputs=[query_input],
                outputs=[rag_output, pb_output, retrieved_output],
            )
            query_input.submit(
                fn=qa_knowledge_base,
                inputs=[query_input],
                outputs=[rag_output, pb_output, retrieved_output],
            )

        with gr.TabItem("📝 Đọc hiểu Ngữ cảnh tùy chỉnh (Custom Context)"):
            custom_ctx = gr.Textbox(
                label="Đoạn văn bản ngữ cảnh (Context)",
                placeholder="Dán một đoạn văn bản tiếng Việt bất kỳ vào đây...",
                lines=6,
            )
            custom_q = gr.Textbox(
                label="Câu hỏi về đoạn văn trên",
                placeholder="Đặt câu hỏi dựa trên nội dung đoạn văn...",
                lines=1,
            )
            custom_btn = gr.Button("🔍 Trả lời", variant="primary")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### 🤖 Qwen2.5-3B + QLoRA")
                    custom_rag_out = gr.Markdown()
                with gr.Column():
                    gr.Markdown("#### 📌 PhoBERT-base")
                    custom_pb_out = gr.Markdown()

            custom_btn.click(
                fn=qa_custom_context,
                inputs=[custom_ctx, custom_q],
                outputs=[custom_rag_out, custom_pb_out],
            )

if __name__ == "__main__":
    demo.launch(share=True)