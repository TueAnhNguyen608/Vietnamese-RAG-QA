import json
import os
import random
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer
from src.configs.settings import settings
from src.rag.prompt import build_rag_messages


def format_viquad_sft_samples(raw_data: list[dict], max_samples: int = 12000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    all_contexts = list(dict.fromkeys(x["context"] for x in raw_data if x.get("context")))

    ans_items = [x for x in raw_data if len(x.get("answers", {}).get("text", [])) > 0]
    unans_items = [x for x in raw_data if len(x.get("answers", {}).get("text", [])) == 0]

    n_unans = min(len(unans_items), int(max_samples * 0.35))
    n_ans = min(len(ans_items), max_samples - n_unans)

    selected = rng.sample(ans_items, n_ans) + rng.sample(unans_items, n_unans)
    rng.shuffle(selected)

    formatted = []
    for item in selected:
        answers = item.get("answers", {}).get("text", [])
        target_text = answers[0].strip() if len(answers) > 0 and answers[0].strip() else "KHÔNG CÓ THÔNG TIN"

        # Ghép thêm 2 đoạn nhiễu thành 3 đoạn để khớp 100% với top-3 retrieval lúc inference
        gold_ctx = item["context"]
        distractors = [c for c in rng.sample(all_contexts, min(5, len(all_contexts))) if c != gold_ctx][:2]
        chunks = [gold_ctx] + distractors
        rng.shuffle(chunks)

        messages = build_rag_messages(item["question"], chunks)
        messages.append({"role": "assistant", "content": target_text})
        formatted.append({"messages": messages})

    return formatted


def train_lora():
    train_path = os.path.join(settings.DATA_RAW_PATH, "train.json")
    with open(train_path, "r", encoding="utf-8") as f:
        raw_train = json.load(f)

    sft_records = format_viquad_sft_samples(raw_train, max_samples=12000, seed=42)
    print(f"Tổng số mẫu SFT chuẩn bị huấn luyện QLoRA: {len(sft_records)}")

    model_name = settings.LLM_MODEL
    print(f"Đang nạp {model_name} ở chế độ 4-bit NF4 (float16 cho T4)...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Đảm bảo tuyệt đối không còn tensor BFloat16 nào gây lỗi GradScaler trên GPU T4
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
        elif param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)

    model.print_trainable_parameters()

    def apply_template(example):
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}

    train_dataset = Dataset.from_list(sft_records).map(apply_template, remove_columns=["messages"])

    report_target = "wandb" if os.environ.get("WANDB_API_KEY") else "none"

    sft_config = SFTConfig(
        output_dir="./models/qwen-viquad-lora-checkpoints",
        dataset_text_field="text",
        max_length=1024,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        fp16=True,
        bf16=False,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=1,
        optim="paged_adamw_8bit",
        report_to=report_target,
        run_name="qwen2.5-3b-viquad-qlora",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        args=sft_config,
    )

    print("Bắt đầu huấn luyện QLoRA...")
    trainer.train()

    os.makedirs(settings.LORA_OUTPUT_DIR, exist_ok=True)
    trainer.model.save_pretrained(settings.LORA_OUTPUT_DIR)
    tokenizer.save_pretrained(settings.LORA_OUTPUT_DIR)
    print(f"Đã lưu LoRA Adapter hoàn chỉnh tại: {settings.LORA_OUTPUT_DIR}")


if __name__ == "__main__":
    train_lora()