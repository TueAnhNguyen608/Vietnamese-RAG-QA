import json
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from src.configs.settings import settings
from src.ingestion.qa_dataset import prepare_train_features


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ViQuADDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features["input_ids"])

    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.features.items()}


def train():
    set_seed(42)

    train_path = os.path.join(settings.DATA_RAW_PATH, "train.json")
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    print(f"Tổng số mẫu train gốc: {len(train_data)}")

    print(f"Đang tải mô hình {settings.PHOBERT_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(settings.PHOBERT_MODEL)
    model = AutoModelForQuestionAnswering.from_pretrained(settings.PHOBERT_MODEL)

    print("Đang tách từ & tokenize toàn bộ dữ liệu với Sliding Window...")
    train_dict = {k: [item[k] for item in train_data] for k in train_data[0].keys() if k != "id"}
    train_features = prepare_train_features(train_dict, tokenizer)
    train_dataset = ViQuADDataset(train_features)
    print(f"Tổng số feature chunks sau khi tokenize: {len(train_dataset)}")

    report_target = "wandb" if os.environ.get("WANDB_API_KEY") else "none"

    training_args = TrainingArguments(
        output_dir="./models/phobert-viquad-checkpoints",
        eval_strategy="no",
        learning_rate=3e-5,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        weight_decay=0.01,
        warmup_steps=300,
        max_grad_norm=1.0,
        save_strategy="epoch",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to=report_target,
        run_name="phobert-viquad2-segmented",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )

    print("Bắt đầu huấn luyện PhoBERT...")
    trainer.train()

    os.makedirs(settings.PHOBERT_OUTPUT_DIR, exist_ok=True)
    trainer.save_model(settings.PHOBERT_OUTPUT_DIR)
    tokenizer.save_pretrained(settings.PHOBERT_OUTPUT_DIR)
    print(f"Đã lưu mô hình và tokenizer hoàn chỉnh tại: {settings.PHOBERT_OUTPUT_DIR}")


if __name__ == "__main__":
    train()