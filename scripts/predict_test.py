import json
import os
import torch
from tqdm import tqdm
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from scripts.run_evaluation import get_raw_prediction
from src.configs.settings import settings


def main():
    test_path = os.path.join(settings.DATA_RAW_PATH, "test.json")
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    optimal_threshold = 0.0
    eval_report_path = "results/phobert_eval_validation.json"
    if os.path.exists(eval_report_path):
        with open(eval_report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        optimal_threshold = report.get("tuned_optimal_threshold", {}).get("threshold", 0.0)
    print(f"Sử dụng ngưỡng từ chối trả lời (threshold) = {optimal_threshold}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(settings.PHOBERT_OUTPUT_DIR)
    model = AutoModelForQuestionAnswering.from_pretrained(settings.PHOBERT_OUTPUT_DIR).to(device)
    model.eval()

    predictions = []
    for item in tqdm(test_data, desc=f"Predicting Test ({len(test_data)} samples)"):
        best_answer, best_score, null_score = get_raw_prediction(
            item["question"], item["context"], tokenizer, model, device
        )
        score_diff = null_score - best_score
        is_impossible = score_diff > optimal_threshold
        final_answer = "" if is_impossible else best_answer

        predictions.append(
            {
                "id": item.get("id"),
                "title": item.get("title", ""),
                "question": item["question"],
                "predicted_answer": final_answer,
                "is_impossible_pred": is_impossible,
                "confidence_margin": round(best_score - null_score, 4),
            }
        )

    os.makedirs("results", exist_ok=True)
    out_path = "results/test_predictions.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"Đã xuất {len(predictions)} dự đoán tập test tại: {out_path}")


if __name__ == "__main__":
    main()