import json
import os
import time
import numpy as np
import torch
from pyvi import ViTokenizer
from tqdm import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.configs.settings import settings
from src.evaluation.metrics import compute_em_f1

MODEL_PATH = settings.PHOBERT_OUTPUT_DIR
MAX_LENGTH = settings.MAX_SEQ_LENGTH
DOC_STRIDE = settings.DOC_STRIDE
MAX_ANSWER_LENGTH = 50
N_BEST_SIZE = 20


def segment_with_char_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """
    Tách từ bằng ViTokenizer nhưng vẫn lưu chính xác vị trí ký tự (start_char, end_char)
    của từng token trên chuỗi `text` gốc chưa qua xử lý.
    """
    if not text or not text.strip():
        return "", []

    seg_text = ViTokenizer.tokenize(text)
    seg_tokens = seg_text.split()

    token_spans = []
    raw_idx = 0
    raw_len = len(text)

    for tok in seg_tokens:
        # Chuyển token đã ghép từ ('sinh_viên') về các âm tiết rời ('sinh', 'viên')
        sub_parts = [p for p in tok.split("_") if p]
        if not sub_parts:
            token_spans.append((raw_idx, raw_idx))
            continue

        tok_start = None
        tok_end = raw_idx

        for part in sub_parts:
            # Bỏ qua khoảng trắng trên văn bản gốc
            while raw_idx < raw_len and text[raw_idx].isspace():
                raw_idx += 1

            pos = text.find(part, raw_idx)
            if pos != -1:
                if tok_start is None:
                    tok_start = pos
                raw_idx = pos + len(part)
                tok_end = raw_idx
            else:
                # Fallback nếu tokenizer biến đổi ký tự hiếm
                if tok_start is None:
                    tok_start = raw_idx
                raw_idx = min(raw_idx + len(part), raw_len)
                tok_end = raw_idx

        if tok_start is None:
            tok_start = tok_end
        token_spans.append((tok_start, tok_end))

    return seg_text, token_spans


def get_raw_prediction(question: str, context: str, tokenizer, model, device) -> tuple[str, float, float]:
    """
    Trả về (best_span_text, best_span_score, min_null_score).
    Cắt câu trả lời trực tiếp từ `context` gốc theo vị trí ký tự (char span)
    để không bị dính khoảng trắng quanh dấu câu hay mất dấu ngoặc.
    """
    q_seg = ViTokenizer.tokenize(question) if question and question.strip() else ""
    c_seg, word_spans = segment_with_char_spans(context)
    c_words = c_seg.split()

    if not c_words:
        return "", -1e9, 1e9

    # Map từ index BPE subword của PhoBERT về index từ (word_idx) trong c_words
    subword_ids = []
    word_ids_map = []
    for w_idx, word in enumerate(c_words):
        pieces = tokenizer.encode(word, add_special_tokens=False)
        subword_ids.extend(pieces)
        word_ids_map.extend([w_idx] * len(pieces))

    q_ids = tokenizer.encode(q_seg, add_special_tokens=False)
    # Số lượng special tokens của PhoBERT: <s> question </s> </s> context </s> (4 tokens)
    max_context_len = MAX_LENGTH - len(q_ids) - 4
    if max_context_len <= 0:
        q_ids = q_ids[: MAX_LENGTH // 2]
        max_context_len = MAX_LENGTH - len(q_ids) - 4

    # Cắt sliding window giống hệt truncation="only_second" + stride=DOC_STRIDE
    features = []
    step = max(max_context_len - DOC_STRIDE, 1)
    for start_sub in range(0, max(len(subword_ids), 1), step):
        end_sub = min(start_sub + max_context_len, len(subword_ids))
        chunk_sub_ids = subword_ids[start_sub:end_sub]
        chunk_word_map = word_ids_map[start_sub:end_sub]

        input_ids = (
            [tokenizer.cls_token_id]
            + q_ids
            + [tokenizer.sep_token_id, tokenizer.sep_token_id]
            + chunk_sub_ids
            + [tokenizer.sep_token_id]
        )
        pad_len = MAX_LENGTH - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_len

        context_offset = len(q_ids) + 3
        features.append((input_ids, attention_mask, context_offset, chunk_word_map))

        if end_sub >= len(subword_ids):
            break

    input_ids_tensor = torch.tensor([f[0] for f in features], dtype=torch.long, device=device)
    attention_mask_tensor = torch.tensor([f[1] for f in features], dtype=torch.long, device=device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids_tensor, attention_mask=attention_mask_tensor)
        start_logits_all = outputs.start_logits.cpu().numpy()
        end_logits_all = outputs.end_logits.cpu().numpy()

    best_score = -1e9
    best_answer = ""
    null_score = 1e9

    for feat_idx, (_, _, context_offset, chunk_word_map) in enumerate(features):
        start_logits = start_logits_all[feat_idx]
        end_logits = end_logits_all[feat_idx]

        cls_score = float(start_logits[0] + end_logits[0])
        if cls_score < null_score:
            null_score = cls_score

        if not chunk_word_map:
            continue

        context_start = context_offset
        context_end = context_offset + len(chunk_word_map) - 1

        start_indexes = np.argsort(start_logits)[-1 : -N_BEST_SIZE - 1 : -1].tolist()
        end_indexes = np.argsort(end_logits)[-1 : -N_BEST_SIZE - 1 : -1].tolist()

        for s_idx in start_indexes:
            for e_idx in end_indexes:
                if s_idx < context_start or e_idx > context_end:
                    continue
                if e_idx < s_idx or (e_idx - s_idx + 1) > MAX_ANSWER_LENGTH:
                    continue

                score = float(start_logits[s_idx] + end_logits[e_idx])
                if score > best_score:
                    best_score = score
                    w_start = chunk_word_map[s_idx - context_start]
                    w_end = chunk_word_map[e_idx - context_start]
                    char_start = word_spans[w_start][0]
                    char_end = word_spans[w_end][1]
                    best_answer = context[char_start:char_end].strip()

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

    data_path = os.path.join(settings.DATA_RAW_PATH, "validation.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang nạp PhoBERT từ {MODEL_PATH} lên thiết bị: {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_PATH).to(device)
    model.eval()

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data[:5]:
        _ = get_raw_prediction(item["question"], item["context"], tokenizer, model, device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    cached_preds = []
    start_time = time.time()

    for item in tqdm(data, desc=f"Inference on Validation ({len(data)} samples)"):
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

    default_metrics = evaluate_with_threshold(cached_preds, threshold=0.0)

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