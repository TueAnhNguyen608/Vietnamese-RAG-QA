import re
import string
from collections import Counter

EXTRA_PUNCT = "“”‘’–—…"
ALL_PUNCT = set(string.punctuation + EXTRA_PUNCT)


def normalize_answer(s: str) -> str:
    """Chuẩn hóa câu trả lời tiếng Việt: viết thường, bỏ dấu câu, gộp khoảng trắng."""
    if not s:
        return ""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in ALL_PUNCT)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_exact_match(prediction: str, ground_truths: list[str]) -> float:
    if not ground_truths:
        return 1.0 if normalize_answer(prediction) == "" else 0.0
    norm_pred = normalize_answer(prediction)
    return max(1.0 if norm_pred == normalize_answer(gt) else 0.0 for gt in ground_truths)


def compute_f1(prediction: str, ground_truths: list[str]) -> float:
    if not ground_truths:
        return 1.0 if normalize_answer(prediction) == "" else 0.0

    pred_tokens = normalize_answer(prediction).split()
    best_f1 = 0.0

    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if len(pred_tokens) == 0 or len(gt_tokens) == 0:
            f1 = 1.0 if pred_tokens == gt_tokens else 0.0
        else:
            common = Counter(pred_tokens) & Counter(gt_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                precision = num_same / len(pred_tokens)
                recall = num_same / len(gt_tokens)
                f1 = (2 * precision * recall) / (precision + recall)
        best_f1 = max(best_f1, f1)

    return best_f1


def compute_em_f1(prediction: str, ground_truths: list[str]) -> dict[str, float]:
    return {
        "em": compute_exact_match(prediction, ground_truths),
        "f1": compute_f1(prediction, ground_truths),
    }