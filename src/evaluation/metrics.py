import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """Chuẩn hóa câu trả lời tiếng Việt để so sánh công bằng."""
    if not s:
        return ""
    # Chuyển về chữ thường
    s = s.lower()
    # Loại bỏ dấu gạch dưới nếu có từ quá trình tách từ pyvi
    s = s.replace("_", " ")
    # Loại bỏ dấu câu
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    # Chuẩn hóa khoảng trắng thừa
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_exact(a_gold: str, a_pred: str) -> float:
    return float(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = normalize_answer(a_gold).split()
    pred_toks = normalize_answer(a_pred).split()

    # Trường hợp cả 2 đều rỗng (câu hỏi không có đáp án và model dự đoán đúng là không có)
    if len(gold_toks) == 0 and len(pred_toks) == 0:
        return 1.0
    # Trường hợp một bên rỗng, bên kia có chữ
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return 0.0

    common = Counter(gold_toks) & Counter(pred_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def evaluate_predictions(predictions: list[dict]) -> dict:
    """
    Tính điểm tổng hợp cho toàn bộ tập đánh giá, tách riêng:
    - Overall (Toàn bộ tập dữ liệu)
    - HasAns (Nhóm câu hỏi có câu trả lời)
    - NoAns (Nhóm câu hỏi không có câu trả lời - Unanswerable)
    """
    total_em, total_f1 = 0.0, 0.0
    has_ans_em, has_ans_f1, has_ans_count = 0.0, 0.0, 0
    no_ans_em, no_ans_f1, no_ans_count = 0.0, 0.0, 0

    for item in predictions:
        golds = item["gold_answers"]  # list các đáp án chuẩn (có thể rỗng hoặc [""])
        pred = item["pred_answer"]

        # Kiểm tra xem mẫu này thuộc nhóm HasAns hay NoAns
        valid_golds = [g for g in golds if g.strip() != ""]
        if not valid_golds:
            valid_golds = [""]
            is_unanswerable = True
        else:
            is_unanswerable = False

        # Lấy điểm cao nhất trong số các đáp án chuẩn (chuẩn SQuAD/ViQuAD)
        em = max(compute_exact(g, pred) for g in valid_golds)
        f1 = max(compute_f1(g, pred) for g in valid_golds)

        total_em += em
        total_f1 += f1

        if is_unanswerable:
            no_ans_em += em
            no_ans_f1 += f1
            no_ans_count += 1
        else:
            has_ans_em += em
            has_ans_f1 += f1
            has_ans_count += 1

    n = len(predictions)
    return {
        "total_samples": n,
        "overall_em": round((total_em / n) * 100, 2) if n else 0.0,
        "overall_f1": round((total_f1 / n) * 100, 2) if n else 0.0,
        "has_ans_count": has_ans_count,
        "has_ans_em": round((has_ans_em / has_ans_count) * 100, 2) if has_ans_count else 0.0,
        "has_ans_f1": round((has_ans_f1 / has_ans_count) * 100, 2) if has_ans_count else 0.0,
        "no_ans_count": no_ans_count,
        "no_ans_em": round((no_ans_em / no_ans_count) * 100, 2) if no_ans_count else 0.0,
        "no_ans_f1": round((no_ans_f1 / no_ans_count) * 100, 2) if no_ans_count else 0.0,
    }