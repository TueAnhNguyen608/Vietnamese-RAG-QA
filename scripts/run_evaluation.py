import json
import os
import time
import numpy as np
import torch
from pyvi import ViTokenizer
from tqdm import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.evaluation.metrics import compute_em_f1

MODEL_PATH = "./models/phobert-viquad-final"
MAX_LENGTH = 256
DOC_STRIDE = 64
MAX_ANSWER_LENGTH = 50
N_BEST_SIZE = 20


def segment_text(text: str) -> str:
    if not text or not text.strip():
        return ""
    return ViTokenizer.tokenize(text)


def clean_phobert_answer(text: str) -> str:
    text = text.replace("<s>", "").replace("</s>", "").replace("<pad>", "").replace("<unk>", "")
    text = text.replace("_", " ")
    for punct in [".", ",", "!", "?", ":", ";", ")", "]", "}"]:
        text = text.replace(f" {punct}", punct)
    for punct in ["(", "[", "{"]:
        text = text.replace(f"{punct} ", punct)
    return " ".join(text.split()).strip()


def get_raw_prediction(question: str, context: str, tokenizer, model, device) -> tuple[str, float, float]:
    """Trả về (best_span_text, best_span_score, min_null_score) để hiệu chỉnh ngưỡng từ chối."""
    q_seg = segment_text(question)
    c_seg = segment_text(context)

    inputs = tokenizer(
        q_seg,
        c_seg,
        max_length=MAX_LENGTH,
        truncation="only_second",
        stride=DOC_STRIDE,
        return_overflowing_tokens=True,
        padding="max_length",
        return_tensors="pt",
    )

    input_ids_all = inputs["input_ids"]
    attention_mask_all = inputs["attention_mask"]

    best_score = -1e9
    best_answer = ""
    null_score = 1e9

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids_all.to(device),
            attention_mask=attention_mask_all.to(device),
        )
        start_logits_all = outputs.start_logits.cpu().numpy()
        end_logits_all = outputs.end_logits.cpu().numpy()

    for i in range(len(input_ids_all)):
        input_ids = input_ids_all[i].tolist()
        start_logits = start_logits_all[i]
        end_logits = end_logits_all[i]

        cls_score = float(start_logits[0] + end_logits[0])
        if cls_score < null_score:
            null_score = cls_score

        sep_positions = [idx for idx, tok_id in enumerate(input_ids) if tok_id == tokenizer.sep_token_id]
        if len(sep_positions) < 3:
            continue
        context_start = sep_positions[1] + 1
        context_end = sep_positions[2] - 1

        if context_start > context_end:
            continue

        start_indexes = np.argsort(start_logits)[-1 : -N_BEST_SIZE - 1 : -1].tolist()
        end_indexes = np.argsort(end_logits)[-1 : -N_BEST_SIZE - 1 : -1].tolist()

        for start_idx in start_indexes:
            for end_idx in end_indexes:
                if start_idx < context_start or end_idx > context_end:
                    continue
                if end_idx < start_idx or (end_idx - start_idx + 1) > MAX_ANSWER_LENGTH:
                    continue

                score = float(start_logits[start_idx] + end_logits[end_idx])
                if score > best_score:
                    best_score = score
                    raw_span = tokenizer.decode(input_ids[start_idx : end_idx + 1], skip_special_tokens=True)
                    best_answer = clean_phobert_answer(raw_span)

    return best_answer, best_score, null_score


def evaluate_with_threshold(cached_preds: list[dict], threshold: float) -> dict:
    total_em, total_f1 = 0.0, 0.0
    ans_em, ans_f1, ans_count = 0.0, 0.0, 0
    unans_em, unans_count = 0.0, 0

    for item in cached_preds:
        score_diff = item["null_score"] - item["best_score"]
        pred_answer = "" if score_diff > threshold else item["best_answer"]
        scores = compute_em_f1(pred_answer, item["gold_answers"])

        total_em += scores["em"]
        total_f1 += scores["f1"]

        if item["is_impossible"]:
            unans_count += 1
            unans_em += scores["em"]
        else:
            ans_count += 1
            ans_em += scores["em"]
            ans_f1 += scores["f1"]

    n = len(cached_preds)
    return {
        "threshold": round(threshold, 2),
        "overall_em": round((total_em / n) * 100, 2),
        "overall_f1": round((total_f1 / n) * 100, 2),
        "answerable_em": round((ans_em / max(ans_count, 1)) * 100, 2),
        "answerable_f1": round((ans_f1 / max(ans_count, 1)) * 100, 2),
        "unanswerable_em": round((unans_em / max(unans_count, 1)) * 100, 2),
    }


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy model tại {MODEL_PATH}")

    data_path = "data/raw/validation.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang nạp PhoBERT từ {MODEL_PATH} lên thiết bị: {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_PATH).to(device)
    model.eval()

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Warmup GPU 5 mẫu đầu để đo latency chính xác
    for item in data[:5]:
        _ = get_raw_prediction(item["question"], item["context"], tokenizer, model, device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    cached_preds = []
    start_time = time.time()

    for item in tqdm(data, desc="Inference on Validation (3,814 samples)"):
        answers_obj = item.get("answers", {})
        gold_answers = answers_obj.get("text", []) if isinstance(answers_obj, dict) else []
        is_impossible = item.get("is_impossible", len(gold_answers) == 0) or len(gold_answers) == 0

        best_answer, best_score, null_score = get_raw_prediction(
            item["question"], item["context"], tokenizer, model, device
        )
        cached_preds.append(
            {
                "best_answer": best_answer,
                "best_score": best_score,
                "null_score": null_score,
                "gold_answers": gold_answers,
                "is_impossible": is_impossible,
            }
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start_time
    avg_latency_ms = round((elapsed / len(data)) * 1000, 2)

    # 1. Kết quả mặc định (threshold = 0.0)
    default_metrics = evaluate_with_threshold(cached_preds, threshold=0.0)

    # 2. Quét tìm ngưỡng tối ưu nhất cho Overall F1
    best_metrics = default_metrics
    for th in np.arange(-8.0, 6.1, 0.25):
        m = evaluate_with_threshold(cached_preds, float(th))
        if m["overall_f1"] > best_metrics["overall_f1"]:
            best_metrics = m

    report = {
        "model": "PhoBERT-base (Fine-tuned UIT-ViQuAD 2.0)",
        "split": "validation",
        "device": str(device),
        "total_samples": len(data),
        "avg_latency_ms": avg_latency_ms,
        "total_inference_sec": round(elapsed, 2),
        "default_threshold_0": default_metrics,
        "tuned_optimal_threshold": best_metrics,
    }

    print(f"\n{'='*65}")
    print(f"BÁO CÁO ĐÁNH GIÁ PHOBERT EXTRACTIVE QA ({device.type.upper()} - {avg_latency_ms} ms/câu)")
    print(f"{'='*65}")
    print(f"[1] Ngưỡng mặc định (threshold = 0.0):")
    print(f"    Overall EM / F1      : {default_metrics['overall_em']}% / {default_metrics['overall_f1']}%")
    print(f"    Answerable EM / F1   : {default_metrics['answerable_em']}% / {default_metrics['answerable_f1']}%")
    print(f"    Unanswerable EM      : {default_metrics['unanswerable_em']}%")
    print(f"\n[2] Sau tối ưu ngưỡng từ chối trả lời (optimal threshold = {best_metrics['threshold']}):")
    print(f"    Overall EM / F1      : {best_metrics['overall_em']}% / {best_metrics['overall_f1']}%")
    print(f"    Answerable EM / F1   : {best_metrics['answerable_em']}% / {best_metrics['answerable_f1']}%")
    print(f"    Unanswerable EM      : {best_metrics['unanswerable_em']}%")

    os.makedirs("results", exist_ok=True)
    out_file = "results/phobert_eval_validation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu báo cáo chuẩn tại: {out_file}")


if __name__ == "__main__":
    main()