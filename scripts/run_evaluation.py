import json
import os
import time
import torch
import numpy as np
from tqdm import tqdm
from pyvi import ViTokenizer
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

from src.evaluation.metrics import evaluate_predictions, compute_f1


MODEL_PATH = "./models/phobert-viquad-final"
OUTPUT_DIR = "./results"


def segment_vi(text: str) -> str:
    return ViTokenizer.tokenize(text)


def predict_single(
    question: str,
    context: str,
    tokenizer,
    model,
    device: torch.device,
    max_length: int = 256,
    stride: int = 128,
    null_score_diff_threshold: float = 0.0,
) -> str:
    """
    Dự đoán câu trả lời trích xuất bằng PhoBERT với cơ chế Sliding Window
    và ngưỡng phân biệt câu hỏi không có đáp án (No-Answer).
    """
    q_seg = segment_vi(question)
    c_seg = segment_vi(context)

    inputs = tokenizer(
        q_seg,
        c_seg,
        max_length=max_length,
        truncation="only_second",
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_tensors="pt",
    )

    offset_mapping = inputs.pop("offset_mapping").numpy()
    inputs.pop("overflow_to_sample_mapping")

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        start_logits = outputs.start_logits.cpu().numpy()
        end_logits = outputs.end_logits.cpu().numpy()

    best_score = -1e9
    best_answer = ""
    min_null_score = 1e9

    for i in range(len(input_ids)):
        s_logits = start_logits[i]
        e_logits = end_logits[i]
        offsets = offset_mapping[i]
        sequence_ids = inputs.sequence_ids(i)

        # Điểm cho trường hợp không có đáp án (token <s> ở vị trí 0)
        null_score = float(s_logits[0] + e_logits[0])
        if null_score < min_null_score:
            min_null_score = null_score

        # Tìm các vị trí token thuộc phần context (sequence_id == 1)
        context_indices = [idx for idx, seq_id in enumerate(sequence_ids) if seq_id == 1]
        if not context_indices:
            continue

        ctx_start, ctx_end = context_indices[0], context_indices[-1]

        # Lấy top 20 start/end logits để tối ưu tốc độ
        start_indexes = np.argsort(s_logits)[-20:][::-1]
        end_indexes = np.argsort(e_logits)[-20:][::-1]

        for start_idx in start_indexes:
            if start_idx < ctx_start or start_idx > ctx_end:
                continue
            for end_idx in end_indexes:
                if end_idx < start_idx or end_idx > ctx_end:
                    continue
                if end_idx - start_idx + 1 > 50:  # Giới hạn độ dài đáp án tối đa 50 tokens
                    continue

                score = float(s_logits[start_idx] + e_logits[end_idx])
                if score > best_score:
                    best_score = score
                    char_start = offsets[start_idx][0]
                    char_end = offsets[end_idx][1]
                    # Chuyển từ văn bản đã tách từ về dạng tự nhiên
                    raw_span = c_seg[char_start:char_end]
                    best_answer = raw_span.replace("_", " ").strip()

    # So sánh điểm câu trả lời tốt nhất với điểm No-Answer
    if (best_score - min_null_score) < null_score_diff_threshold:
        return ""
    return best_answer


def run_eval_on_split(split_name: str, data_path: str, tokenizer, model, device):
    print(f"\n{'='*60}")
    print(f"Đang đánh giá trên tập: {split_name} ({data_path})")
    print(f"{'='*60}")

    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    predictions = []
    error_cases = []
    start_time = time.time()

    for sample in tqdm(dataset, desc=f"Evaluating {split_name}"):
        question = sample["question"]
        context = sample["context"]

        # Lấy danh sách đáp án chuẩn từ cấu trúc UIT-ViQuAD 2.0
        answers_obj = sample.get("answers", {})
        if isinstance(answers_obj, dict):
            gold_answers = answers_obj.get("text", [])
        elif isinstance(answers_obj, list):
            gold_answers = [a["text"] for a in answers_obj if "text" in a]
        else:
            gold_answers = []

        pred_answer = predict_single(question, context, tokenizer, model, device)

        record = {
            "id": sample.get("id", ""),
            "question": question,
            "context": context,
            "gold_answers": gold_answers,
            "pred_answer": pred_answer,
        }
        predictions.append(record)

        # Lưu lại các mẫu dự đoán sai (F1 < 0.5) để phục vụ phân tích lỗi trong báo cáo
        valid_golds = [g for g in gold_answers if g.strip() != ""] or [""]
        f1 = max(compute_f1(g, pred_answer) for g in valid_golds)
        if f1 < 0.5 and len(error_cases) < 50:
            error_cases.append(record)

    elapsed = time.time() - start_time
    metrics = evaluate_predictions(predictions)
    metrics["avg_latency_ms"] = round((elapsed / len(dataset)) * 1000, 2)
    metrics["total_time_sec"] = round(elapsed, 2)

    print(f"\n>>> KẾT QUẢ {split_name.upper()} <<<")
    for k, v in metrics.items():
        print(f"  - {k}: {v}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(f"{OUTPUT_DIR}/phobert_{split_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(f"{OUTPUT_DIR}/phobert_{split_name}_errors.json", "w", encoding="utf-8") as f:
        json.dump(error_cases, f, ensure_ascii=False, indent=2)

    print(f"Đã lưu kết quả tại {OUTPUT_DIR}/phobert_{split_name}_metrics.json")
    print(f"Đã lưu 50 mẫu lỗi điển hình tại {OUTPUT_DIR}/phobert_{split_name}_errors.json")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy model tại {MODEL_PATH}. Hãy kiểm tra lại đường dẫn!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang nạp PhoBERT từ {MODEL_PATH} lên thiết bị: {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_PATH).to(device)
    model.eval()

    # Đánh giá lần lượt trên validation và test
    for split_name, path in [
        ("validation", "data/raw/validation.json"),
        ("test", "data/raw/test.json"),
    ]:
        if os.path.exists(path):
            run_eval_on_split(split_name, path, tokenizer, model, device)


if __name__ == "__main__":
    main()