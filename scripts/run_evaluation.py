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
    """Chuyển chuỗi token PhoBERT (có dấu '_' nối từ) về văn bản tiếng Việt tự nhiên."""
    text = text.replace("<s>", "").replace("</s>", "").replace("<pad>", "").replace("<unk>", "")
    text = text.replace("_", " ")
    # Chuẩn hóa khoảng trắng trước dấu câu
    for punct in [".", ",", "!", "?", ":", ";", ")", "]", "}"]:
        text = text.replace(f" {punct}", punct)
    for punct in ["(", "[", "{"]:
        text = text.replace(f"{punct} ", punct)
    return " ".join(text.split()).strip()


def predict_single(question: str, context: str, tokenizer, model, device) -> str:
    """Dự đoán câu trả lời cho 1 cặp (question, context) dùng sliding window (không cần offset_mapping)."""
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

        # Điểm cho trường hợp không có câu trả lời (vị trí <s> = index 0)
        cls_score = float(start_logits[0] + end_logits[0])
        if cls_score < null_score:
            null_score = cls_score

        # Tìm vị trí bắt đầu và kết thúc của phần context trong chuỗi token PhoBERT:
        # Cấu trúc PhoBERT: <s> question </s> </s> context </s>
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

    # Nếu điểm không có đáp án cao hơn điểm đáp án tốt nhất -> trả về rỗng
    if null_score > best_score:
        return ""

    return best_answer


def run_eval_on_split(split_name: str, data_path: str, tokenizer, model, device):
    print(f"\n{'='*60}")
    print(f"Đang đánh giá trên tập: {split_name} ({data_path})")
    print(f"{'='*60}")

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_em = 0.0
    total_f1 = 0.0
    ans_em, ans_f1, ans_count = 0.0, 0.0, 0
    unans_em, unans_count = 0.0, 0

    start_time = time.time()

    for item in tqdm(data, desc=f"Evaluating {split_name}"):
        question = item["question"]
        context = item["context"]
        answers_obj = item.get("answers", {})
        gold_answers = answers_obj.get("text", []) if isinstance(answers_obj, dict) else []
        is_impossible = item.get("is_impossible", len(gold_answers) == 0)

        pred_answer = predict_single(question, context, tokenizer, model, device)
        scores = compute_em_f1(pred_answer, gold_answers)

        total_em += scores["em"]
        total_f1 += scores["f1"]

        if is_impossible or len(gold_answers) == 0:
            unans_count += 1
            unans_em += scores["em"]
        else:
            ans_count += 1
            ans_em += scores["em"]
            ans_f1 += scores["f1"]

    elapsed = time.time() - start_time
    n = len(data)
    avg_latency_ms = (elapsed / n) * 1000

    results = {
        "split": split_name,
        "total_samples": n,
        "overall_em": round((total_em / n) * 100, 2),
        "overall_f1": round((total_f1 / n) * 100, 2),
        "answerable_count": ans_count,
        "answerable_em": round((ans_em / max(ans_count, 1)) * 100, 2),
        "answerable_f1": round((ans_f1 / max(ans_count, 1)) * 100, 2),
        "unanswerable_count": unans_count,
        "unanswerable_em_no_ans_acc": round((unans_em / max(unans_count, 1)) * 100, 2),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "total_time_sec": round(elapsed, 1),
    }

    print(f"\nKết quả đánh giá PhoBERT trên tập {split_name.upper()}:")
    print(f"  - Overall EM         : {results['overall_em']}%")
    print(f"  - Overall F1         : {results['overall_f1']}%")
    print(f"  - Answerable EM / F1 : {results['answerable_em']}% / {results['answerable_f1']}% ({ans_count} câu)")
    print(f"  - Unanswerable EM    : {results['unanswerable_em_no_ans_acc']}% ({unans_count} câu)")
    print(f"  - Độ trễ trung bình  : {results['avg_latency_ms']} ms/câu (Tổng: {results['total_time_sec']}s)")

    os.makedirs("results", exist_ok=True)
    out_file = f"results/phobert_eval_{split_name}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu báo cáo chi tiết vào: {out_file}")
    return results


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy model tại {MODEL_PATH}. Hãy kiểm tra lại đường dẫn!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang nạp PhoBERT từ {MODEL_PATH} lên thiết bị: {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_PATH).to(device)
    model.eval()

    for split_name, path in [
        ("validation", "data/raw/validation.json"),
        ("test", "data/raw/test.json"),
    ]:
        if os.path.exists(path):
            run_eval_on_split(split_name, path, tokenizer, model, device)


if __name__ == "__main__":
    main()