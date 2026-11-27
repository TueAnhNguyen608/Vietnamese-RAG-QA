import gc
import json
import os
import random
import re
import time
import numpy as np
import torch
from tqdm import tqdm

from src.configs.settings import settings
from src.embedding.embedder import BGEEmbedder
from src.evaluation.metrics import compute_em_f1
from src.rag.generator import QwenRAGGenerator
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import BGEReranker

EVAL_SAMPLE_SIZE = 500
RANDOM_SEED = 42

ABSTENTION_PATTERNS = [
    "xin lỗi",
    "không có trong ngữ cảnh",
    "không có thông tin",
    "không được đề cập",
    "không tìm thấy thông tin",
    "ngữ cảnh không cung cấp",
]


def is_abstention(text: str) -> bool:
    cleaned = text.strip().lower()
    if not cleaned:
        return True
    return any(pat in cleaned for pat in ABSTENTION_PATTERNS)


def clean_prediction(text: str) -> str:
    if is_abstention(text):
        return ""
    # Loại bỏ các tiền tố giải thích thừa thường gặp ở LLM để khớp chuẩn trích xuất ViQuAD
    cleaned = text.strip()
    cleaned = re.sub(r"^(câu trả lời là|đáp án là|theo ngữ cảnh,?)\s*:?\s*", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip().rstrip(".")


def compute_retrieval_metrics(ranked_lists: list[list[int]], gold_doc_ids: list[int]) -> dict[str, float]:
    r1, r3, r5, mrr = 0.0, 0.0, 0.0, 0.0
    n = len(gold_doc_ids)
    for hits, gold_id in zip(ranked_lists, gold_doc_ids):
        if gold_id in hits[:1]:
            r1 += 1.0
        if gold_id in hits[:3]:
            r3 += 1.0
        if gold_id in hits[:5]:
            r5 += 1.0
        if gold_id in hits[:10]:
            rank = hits[:10].index(gold_id) + 1
            mrr += 1.0 / rank
    return {
        "recall@1": round((r1 / n) * 100, 2),
        "recall@3": round((r3 / n) * 100, 2),
        "recall@5": round((r5 / n) * 100, 2),
        "mrr@10": round((mrr / n) * 100, 2),
    }


def stratified_sample_with_idx(data: list[dict], sample_size: int, seed: int = 42) -> list[tuple[int, dict]]:
    rng = random.Random(seed)
    indexed = list(enumerate(data))
    ans = [(i, x) for i, x in indexed if len(x.get("answers", {}).get("text", [])) > 0]
    unans = [(i, x) for i, x in indexed if len(x.get("answers", {}).get("text", [])) == 0]

    n_ans = int(sample_size * (len(ans) / len(data)))
    n_unans = sample_size - n_ans

    sampled = rng.sample(ans, n_ans) + rng.sample(unans, n_unans)
    rng.shuffle(sampled)
    return sampled


def evaluate_generator(
    generator: QwenRAGGenerator,
    sampled_pairs: list[tuple[int, dict]],
    reranked_lists: list[list[int]],
    unique_contexts: list[str],
    gold_doc_ids: list[int],
    retrieval_avg_ms: float,
    rerank_avg_ms: float,
    label: str,
) -> tuple[dict, list[dict]]:
    total_em, total_f1 = 0.0, 0.0
    ans_em, ans_f1, ans_count = 0.0, 0.0, 0
    unans_em, unans_count = 0.0, 0
    hallucination_count = 0
    gen_latencies = []
    sample_predictions = []

    for orig_idx, item in tqdm(sampled_pairs, desc=f"Evaluating {label}"):
        top3_doc_ids = reranked_lists[orig_idx][:3]
        top3_contexts = [unique_contexts[d_id] for d_id in top3_doc_ids]
        gold_doc_id = gold_doc_ids[orig_idx]

        gold_answers = item.get("answers", {}).get("text", [])
        is_impossible = len(gold_answers) == 0

        t_gen = time.time()
        raw_pred = generator.generate(item["question"], top3_contexts, max_new_tokens=48)
        gen_latencies.append((time.time() - t_gen) * 1000)

        norm_pred = clean_prediction(raw_pred)

        if is_impossible:
            unans_count += 1
            abstained_correctly = (norm_pred == "")
            em_score = 1.0 if abstained_correctly else 0.0
            f1_score = 1.0 if abstained_correctly else 0.0
            unans_em += em_score
            if not abstained_correctly:
                hallucination_count += 1
        else:
            ans_count += 1
            if norm_pred == "":
                em_score, f1_score = 0.0, 0.0
            else:
                scores = compute_em_f1(norm_pred, gold_answers)
                em_score = scores["em"]
                f1_score = scores["f1"]
            ans_em += em_score
            ans_f1 += f1_score

        total_em += em_score
        total_f1 += f1_score

        if len(sample_predictions) < 30:
            sample_predictions.append(
                {
                    "question": item["question"],
                    "gold_answers": gold_answers,
                    "rag_prediction": raw_pred,
                    "normalized_prediction": norm_pred,
                    "retrieved_gold_in_top3": None if is_impossible else (gold_doc_id in top3_doc_ids),
                    "em": em_score,
                    "f1": round(f1_score, 4),
                }
            )

    n_eval = len(sampled_pairs)
    avg_gen_ms = round(float(np.mean(gen_latencies)), 2)
    end_to_end_ms = round(retrieval_avg_ms + rerank_avg_ms + avg_gen_ms, 2)

    metrics = {
        "model_variant": label,
        "sample_size": n_eval,
        "overall_em": round((total_em / n_eval) * 100, 2),
        "overall_f1": round((total_f1 / n_eval) * 100, 2),
        "answerable_count": ans_count,
        "answerable_em": round((ans_em / max(ans_count, 1)) * 100, 2),
        "answerable_f1": round((ans_f1 / max(ans_count, 1)) * 100, 2),
        "unanswerable_count": unans_count,
        "unanswerable_em_abstention_acc": round((unans_em / max(unans_count, 1)) * 100, 2),
        "hallucination_rate": round((hallucination_count / max(unans_count, 1)) * 100, 2),
        "avg_generation_ms": avg_gen_ms,
        "end_to_end_latency_ms": end_to_end_ms,
    }
    return metrics, sample_predictions


def main():
    data_path = os.path.join(settings.DATA_RAW_PATH, "validation.json")
    with open(data_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    unique_contexts = list(dict.fromkeys(item["context"] for item in val_data))
    ctx_to_id = {ctx: idx for idx, ctx in enumerate(unique_contexts)}
    gold_doc_ids = [ctx_to_id[item["context"]] for item in val_data]
    questions = [item["question"] for item in val_data]
    print(f"Tổng số đoạn văn duy nhất trong Knowledge Base: {len(unique_contexts)} đoạn.")

    embedder = BGEEmbedder(settings.EMBEDDING_MODEL)
    doc_embeddings = embedder.encode_documents(unique_contexts, batch_size=32)
    query_embeddings = embedder.encode_queries(questions, batch_size=64)

    retriever = HybridRetriever(unique_contexts, doc_embeddings)

    t0 = time.time()
    bm25_lists, dense_lists, hybrid_lists = [], [], []
    for i, q in enumerate(questions):
        bm25_lists.append([idx for idx, _ in retriever.search_bm25(q, top_k=10)])
        dense_lists.append([idx for idx, _ in retriever.search_dense(query_embeddings[i], top_k=10)])
        hybrid_lists.append([idx for idx, _ in retriever.search_hybrid(q, query_embeddings[i], top_k=10)])
    retrieval_avg_ms = round(((time.time() - t0) / len(questions)) * 1000, 2)

    reranker = BGEReranker(settings.RERANKER_MODEL)
    t_rerank = time.time()
    reranked_scored = reranker.rerank_batch(questions, hybrid_lists, unique_contexts, top_k=5, batch_size=64)
    reranked_lists = [[idx for idx, _ in row] for row in reranked_scored]
    rerank_avg_ms = round(((time.time() - t_rerank) / len(questions)) * 1000, 2)

    retrieval_report = {
        "bm25_sparse": compute_retrieval_metrics(bm25_lists, gold_doc_ids),
        "bge_m3_dense": compute_retrieval_metrics(dense_lists, gold_doc_ids),
        "hybrid_rrf": compute_retrieval_metrics(hybrid_lists, gold_doc_ids),
        "hybrid_plus_reranker": compute_retrieval_metrics(reranked_lists, gold_doc_ids),
        "avg_hybrid_retrieval_ms": retrieval_avg_ms,
        "avg_rerank_ms": rerank_avg_ms,
    }

    del embedder, reranker
    gc.collect()
    torch.cuda.empty_cache()

    sampled_pairs = stratified_sample_with_idx(val_data, EVAL_SAMPLE_SIZE, seed=RANDOM_SEED)
    short_model_name = settings.LLM_MODEL.split("/")[-1]

    # 1. Đánh giá Zero-shot LLM
    print(f"\n[A] Đang đánh giá Zero-shot LLM ({settings.LLM_MODEL})...")
    base_gen = QwenRAGGenerator(settings.LLM_MODEL, lora_path=None)
    base_metrics, base_examples = evaluate_generator(
        base_gen, sampled_pairs, reranked_lists, unique_contexts, gold_doc_ids,
        retrieval_avg_ms, rerank_avg_ms, label=f"{short_model_name} (Zero-shot 4-bit)"
    )
    del base_gen
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Đánh giá Fine-tuned QLoRA LLM
    lora_metrics, lora_examples = None, []
    if os.path.exists(settings.LORA_OUTPUT_DIR):
        print(f"\n[B] Đang đánh giá Fine-tuned QLoRA LLM ({settings.LORA_OUTPUT_DIR})...")
        lora_gen = QwenRAGGenerator(settings.LLM_MODEL, lora_path=settings.LORA_OUTPUT_DIR)
        lora_metrics, lora_examples = evaluate_generator(
            lora_gen, sampled_pairs, reranked_lists, unique_contexts, gold_doc_ids,
            retrieval_avg_ms, rerank_avg_ms, label=f"{short_model_name} + QLoRA (Fine-tuned)"
        )
        del lora_gen
        gc.collect()
        torch.cuda.empty_cache()

    final_report = {
        "retrieval_full_validation_3814": retrieval_report,
        "generation_base_llm": base_metrics,
        "generation_lora_llm": lora_metrics,
        "qualitative_examples": lora_examples if lora_examples else base_examples,
    }

    print(f"\n{'='*72}")
    print("BÁO CÁO TỔNG HỢP RAG: RETRIEVAL ABLATION & CHỐNG ẢO GIÁC (ZERO-SHOT vs QLORA)")
    print(f"{'='*72}")
    for k, v in retrieval_report.items():
        if isinstance(v, dict):
            print(f"  - {k:22s}: R@1={v['recall@1']}% | R@3={v['recall@3']}% | R@5={v['recall@5']}% | MRR={v['mrr@10']}%")

    for m in [base_metrics, lora_metrics]:
        if m:
            print(f"\n>>> {m['model_variant']}:")
            print(f"    Overall EM / F1            : {m['overall_em']}% / {m['overall_f1']}%")
            print(f"    Answerable EM / F1         : {m['answerable_em']}% / {m['answerable_f1']}%")
            print(f"    Unanswerable EM (Chống bịa): {m['unanswerable_em_abstention_acc']}% | Hallucination Rate: {m['hallucination_rate']}%")
            print(f"    End-to-End Latency         : {m['end_to_end_latency_ms']} ms/câu")

    os.makedirs("results", exist_ok=True)
    out_path = "results/rag_eval_validation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu báo cáo tại: {out_path}")


if __name__ == "__main__":
    main()