import json
import os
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
        {
            "role": "system",
            "content": (
                "Bạn là trợ lý hỏi đáp tiếng Việt chính xác. Chỉ trả lời dựa trên "
                "ngữ cảnh được cung cấp. Nếu không có thông tin, hãy từ chối trả lời."
            ),
        },
        {
            "role": "user",
            "content": f"Ngữ cảnh:\n{context}\n\nCâu hỏi: {question}",
        },
        {
            "role": "assistant",
            "content": target,
        },
    ]
    return {"messages": messages}


def load_sft_dataset(path: str, max_samples: int) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, dict) and "data" in raw_data:
        raw_data = raw_data["data"]

    raw_data = raw_data[:max_samples]
    formatted = [format_viquad_sft(item) for item in raw_data]
    print(f"Tổng số mẫu SFT chuẩn bị huấn luyện QLoRA: {len(formatted)}")
    return Dataset.from_list(formatted)


def train_lora():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dataset = load_sft_dataset(TRAIN_DATA_PATH, MAX_SAMPLES)

    print(f"Đang nạp {MODEL_NAME} ở chế độ 4-bit NF4 (float16 chuẩn cho T4)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,  # Bắt buộc float16 trên T4
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        dtype=torch.float16,  # Thay cho torch_dtype đã deprecated
        device_map="auto",
    )
    model.config.use_cache = False

    # Chuẩn bị model k-bit và ép trainable params sang fp32 để GradScaler hoạt động ổn định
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

    # Đảm bảo không còn tham số trainable nào bị kẹt ở bfloat16
    for param in model.parameters():
        if param.requires_grad and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32)

    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=25,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        fp16=True,   # Bật fp16 cho Tesla T4
        bf16=False,  # Tắt tuyệt đối bf16 để tránh lỗi GradScaler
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

    print(f"Số mẫu hợp lệ sau khi tokenize (không bị mask hết): {len(trainer.train_dataset)}")
    print("Bắt đầu huấn luyện QLoRA...")
    trainer.train()

    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Đã lưu LoRA adapter thành công tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    train_lora()