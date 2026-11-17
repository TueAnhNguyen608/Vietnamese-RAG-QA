from transformers import AutoTokenizer
from src.configs.settings import settings
import json
import os
from tqdm import tqdm

def prepare_train_features(examples, tokenizer):
    input_ids = []
    attention_masks = []
    start_positions = []
    end_positions = []

    for i in tqdm(range(len(examples["question"])), desc="Tokenizing"):
        question = examples["question"][i]
        context = examples["context"][i]
        
        answers = examples.get("answers", [])[i] if "answers" in examples else {}
        if not answers or len(answers.get("answer_start", [])) == 0 or answers["text"][0] == "":
            start_char = -1
            end_char = -1
        else:
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])

        # 1. Tokenize thủ công bằng 2 bước (tránh lỗi thư viện mới)
        q_tokens = tokenizer(question, add_special_tokens=False)["input_ids"]
        c_tokens = tokenizer(context, add_special_tokens=False)["input_ids"]

        # Tạo chuỗi ID: [CLS] + q_tokens + [SEP] + c_tokens + [SEP]
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        
        # Giới hạn độ dài (cắt bớt context nếu quá dài)
        max_len = settings.MAX_SEQ_LENGTH
        if len(q_tokens) + len(c_tokens) + 3 > max_len:
            allowed_c_len = max_len - len(q_tokens) - 3
            c_tokens = c_tokens[:allowed_c_len]

        input_ids_list = [cls_id] + q_tokens + [sep_id] + c_tokens + [sep_id]
        attention_mask_list = [1] * len(input_ids_list)

        # Padding
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        pad_len = max_len - len(input_ids_list)
        input_ids_list = input_ids_list + [pad_id] * pad_len
        attention_mask_list = attention_mask_list + [0] * pad_len

        cls_index = 0 # [CLS] luôn ở vị trí 0
        
        if start_char == -1:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            # 2. Tìm vị trí đáp án trong context bằng tính toán ký tự (không dùng offset_mapping)
            # Vị trí bắt đầu của context trong chuỗi gốc
            context_start_in_str = context.find(answers["text"][0])
            
            # Đếm số token của phần text trước đáp án để tìm vị trí token chính xác
            if context_start_in_str == -1:
                 start_positions.append(cls_index)
                 end_positions.append(cls_index)
            else:
                # Ước lượng vị trí token bắt đầu/kết thúc
                text_before_start = context[:start_char]
                text_before_end = context[:end_char]
                
                tokens_before_start = tokenizer(text_before_start, add_special_tokens=False)["input_ids"]
                tokens_before_end = tokenizer(text_before_end, add_special_tokens=False)["input_ids"]
                
                start_pos = len(q_tokens) + 2 + len(tokens_before_start)
                end_pos = len(q_tokens) + 2 + len(tokens_before_end) - 1
                
                # Đảm bảo vị trí không vượt quá độ dài
                if start_pos >= len(input_ids_list) - 1 or end_pos >= len(input_ids_list) - 1:
                    start_positions.append(cls_index)
                    end_positions.append(cls_index)
                else:
                    start_positions.append(start_pos)
                    end_positions.append(end_pos)

        input_ids.append(input_ids_list)
        attention_masks.append(attention_mask_list)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "start_positions": start_positions,
        "end_positions": end_positions,
    }