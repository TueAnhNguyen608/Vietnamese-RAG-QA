import json
import os
import random
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.configs.settings import settings


MODEL_NAME = settings.LLM_MODEL
TRAIN_DATA_PATH = os.path.join(settings.DATA_RAW_PATH, "train.json")
OUTPUT_DIR = settings.LORA_OUTPUT_DIR
MAX_SAMPLES = 12000
MAX_SEQ_LENGTH = 1024
UNANSWERABLE_RATIO = 0.30  # Giữ đúng tỷ lệ ~30% câu không có đáp án của ViQuAD 2.0
SEED = 42

SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp trích xuất tiếng Việt. "
    "Dựa vào ngữ cảnh được cung cấp, hãy trích xuất câu trả lời ngắn gọn, chính xác nhất (chỉ nêu cụm từ khóa, không giải thích dài dòng). "
    "Nếu ngữ cảnh hoàn toàn không chứa thông tin để trả lời, hãy trả lời đúng nguyên văn: "
    "\"Xin lỗi, thông tin không có trong ngữ cảnh được cung cấp.\""
)


def format_viquad_sft(sample: dict) -> dict:
    context = sample.get("context", "").strip()
    question = sample.get("question", "").strip()
    answers = sample.get("answers", {})
    answer_texts = answers.get("text", []) if isinstance(answers, dict) else []

    if answer_texts and len(answer_texts[0].strip()) > 0:
        target = answer_texts[0].strip()
    else:
        target = "Xin lỗi, thông tin không có trong ngữ cảnh được cung cấp."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Ngữ cảnh:\n{context}\n\nCâu hỏi: {question}"},
        {"role": "assistant", "content": target},
    ]
    return {"messages": messages}


def load_sft_dataset(path: str, max_samples: int) -> Dataset:
    random.seed(SEED)
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, dict) and "data" in raw_data:
        raw_data = raw_data["data"]

    # Tách riêng nhóm có đáp án và không có đáp án để đảm bảo tỷ lệ cân bằng
    answerable = []
    unanswerable = []
    for item in raw_data:
        answers = item.get("answers", {})
        answer_texts = answers.get("text", []) if isinstance(answers, dict) else []
        if answer_texts and len(answer_texts[0].strip()) > 0:
            answerable.append(item)
        else:
            unanswerable.append(item)

    random.shuffle(answerable)
    random.shuffle(unanswerable)

    n_unans = min(len(unanswerable), int(max_samples * UNANSWERABLE_RATIO))
    n_ans = min(len(answerable), max_samples - n_unans)

    balanced_data = answerable[:n_ans] + unanswerable[:n_unans]
    random.shuffle(balanced_data)

    formatted = [format_viquad_sft(item) for item in balanced_data]
    print(
        f"Tổng số mẫu SFT: {len(formatted)} "
        f"(Có đáp án: {n_ans} | Từ chối: {n_unans})"
    )
    return Dataset.from_list(formatted)


def enforce_fp16_fp32(model):
    for param in model.parameters():
        if param.requires_grad:
            if param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)
            param.register_hook(
                lambda grad: grad.to(torch.float32)
                if grad is not None and grad.dtype == torch.bfloat16
                else grad
            )
        else:
            if param.dtype == torch.bfloat16:
                param.data = param.data.to(torch.float16)

    for buf in model.buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)


def train_lora():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dataset = load_sft_dataset(TRAIN_DATA_PATH, MAX_SAMPLES)

    print(f"Đang nạp {MODEL_NAME} ở chế độ 4-bit NF4 (dtype=float16 chuẩn cho T4)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False
    model.config.dtype = torch.float16

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,  # Giảm từ 2e-4 xuống 1e-4 để tránh catastrophic forgetting
        lr_scheduler_type="cosine",
        warmup_steps=50,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        max_length=MAX_SEQ_LENGTH,
        completion_only_loss=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    enforce_fp16_fp32(trainer.model)

    print(f"Số mẫu hợp lệ sau khi tokenize: {len(trainer.train_dataset)}")
    print("Bắt đầu huấn luyện QLoRA...")
    trainer.train()

    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Đã lưu LoRA adapter thành công tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    train_lora()