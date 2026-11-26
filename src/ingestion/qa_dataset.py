import re
from pyvi import ViTokenizer
from tqdm import tqdm
from src.configs.settings import settings


def segment_text(text: str) -> str:
    if not text or not text.strip():
        return ""
    return ViTokenizer.tokenize(text)


def build_raw_to_seg_map(raw_text: str, seg_text: str) -> list[int]:
    """Ánh xạ từng chỉ số ký tự trong văn bản gốc sang văn bản đã tách từ ViTokenizer."""
    mapping = [-1] * len(raw_text)
    r_idx, s_idx = 0, 0
    r_len, s_len = len(raw_text), len(seg_text)

    while r_idx < r_len and s_idx < s_len:
        if raw_text[r_idx].isspace():
            r_idx += 1
            continue
        if seg_text[s_idx].isspace() or (seg_text[s_idx] == "_" and raw_text[r_idx] != "_"):
            s_idx += 1
            continue
        mapping[r_idx] = s_idx
        r_idx += 1
        s_idx += 1

    return mapping


def get_word_token_spans(seg_context: str, tokenizer) -> tuple[list[int], list[tuple[int, int, int, int]]]:
    """Tách từng từ đã phân đoạn và lưu kèm (seg_char_start, seg_char_end, tok_start, tok_end)."""
    c_tokens: list[int] = []
    word_spans: list[tuple[int, int, int, int]] = []

    for match in re.finditer(r"\S+", seg_context):
        word = match.group(0)
        w_char_start, w_char_end = match.span()
        w_toks = tokenizer(word, add_special_tokens=False)["input_ids"]
        if not w_toks:
            continue
        tok_start = len(c_tokens)
        c_tokens.extend(w_toks)
        tok_end = len(c_tokens) - 1
        word_spans.append((w_char_start, w_char_end, tok_start, tok_end))

    return c_tokens, word_spans


def prepare_train_features(examples, tokenizer):
    input_ids = []
    attention_masks = []
    start_positions = []
    end_positions = []

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    max_len = settings.MAX_SEQ_LENGTH
    stride = settings.DOC_STRIDE

    for i in tqdm(range(len(examples["question"])), desc="Tokenizing (Segmented + Sliding Window)"):
        raw_question = examples["question"][i]
        raw_context = examples["context"][i]

        q_seg = segment_text(raw_question)
        c_seg = segment_text(raw_context)

        q_tokens = tokenizer(q_seg, add_special_tokens=False)["input_ids"]
        if len(q_tokens) > 64:
            q_tokens = q_tokens[:64]

        c_tokens, word_spans = get_word_token_spans(c_seg, tokenizer)

        answers = examples.get("answers", [])[i] if "answers" in examples else {}
        has_answer = (
            isinstance(answers, dict)
            and len(answers.get("answer_start", [])) > 0
            and len(answers.get("text", [])) > 0
            and answers["text"][0].strip() != ""
        )

        ans_tok_start, ans_tok_end = -1, -1
        if has_answer:
            ans_text = answers["text"][0]
            raw_start = answers["answer_start"][0]
            raw_end = raw_start + len(ans_text) - 1

            if raw_context[raw_start : raw_start + len(ans_text)] != ans_text:
                found_idx = raw_context.find(ans_text)
                if found_idx != -1:
                    raw_start = found_idx
                    raw_end = raw_start + len(ans_text) - 1

            if 0 <= raw_start <= raw_end < len(raw_context):
                char_map = build_raw_to_seg_map(raw_context, c_seg)
                valid_starts = [char_map[idx] for idx in range(raw_start, raw_end + 1) if char_map[idx] != -1]
                if valid_starts:
                    seg_ans_start = valid_starts[0]
                    seg_ans_end = valid_starts[-1] + 1

                    matched_toks = [
                        (t_s, t_e)
                        for (w_s, w_e, t_s, t_e) in word_spans
                        if w_e > seg_ans_start and w_s < seg_ans_end
                    ]
                    if matched_toks:
                        ans_tok_start = matched_toks[0][0]
                        ans_tok_end = matched_toks[-1][1]

        max_c_len = max_len - len(q_tokens) - 4
        if max_c_len <= 0:
            continue

        step = max(max_c_len - stride, 1)
        c_len = len(c_tokens)
        win_starts = list(range(0, max(c_len, 1), step))

        for win_start in win_starts:
            win_end = min(win_start + max_c_len, c_len)
            chunk_c_tokens = c_tokens[win_start:win_end]

            seq_ids = [cls_id] + q_tokens + [sep_id, sep_id] + chunk_c_tokens + [sep_id]
            attn_mask = [1] * len(seq_ids)

            pad_len = max_len - len(seq_ids)
            if pad_len > 0:
                seq_ids += [pad_id] * pad_len
                attn_mask += [0] * pad_len

            context_offset = len(q_tokens) + 3

            if ans_tok_start != -1 and win_start <= ans_tok_start and ans_tok_end < win_end:
                start_pos = context_offset + (ans_tok_start - win_start)
                end_pos = context_offset + (ans_tok_end - win_start)
            else:
                start_pos = 0
                end_pos = 0

            input_ids.append(seq_ids)
            attention_masks.append(attn_mask)
            start_positions.append(start_pos)
            end_positions.append(end_pos)

            if win_end == c_len:
                break

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "start_positions": start_positions,
        "end_positions": end_positions,
    }