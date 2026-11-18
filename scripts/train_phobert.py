import json
import os
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from src.ingestion.qa_dataset import prepare_train_features
from src.configs.settings import settings


class ViQuADDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features["input_ids"])

    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx]) for k, v in self.features.items()}


def train():
    # 1. Load toàn bộ dữ liệu huấn luyện (28,454 mẫu)
    with open(os.path.join(settings.DATA_RAW_PATH, "train.json"), "r", encoding="utf-8") as f:
        train_data = json.load(f)
    print(f"Tổng số mẫu train gốc: {len(train_data)}")

    # 2. Load Tokenizer và Model
    print("Đang tải mô hình PhoBERT...")
    tokenizer = AutoTokenizer.from_pretrained(settings.PHOBERT_MODEL)
    model = AutoModelForQuestionAnswering.from_pretrained(settings.PHOBERT_MODEL)

    # 3. Tiền xử lý dữ liệu
    print("Đang tokenize toàn bộ dữ liệu...")
    train_dict = {k: [item[k] for item in train_data] for k in train_data[0].keys() if k != "id"}
    train_features = prepare_train_features(train_dict, tokenizer)
    train_dataset = ViQuADDataset(train_features)
    print(f"Tổng số feature chunks sau khi tokenize: {len(train_dataset)}")

    # Tự động bật W&B nếu đã cấu hình WANDB_API_KEY
    report_target = "wandb" if os.environ.get("WANDB_API_KEY") else "none"

    # 4. Cấu hình huấn luyện
    training_args = TrainingArguments(
        output_dir="./models/phobert-viquad",
        eval_strategy="no",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        warmup_ratio=0.1,
        save_strategy="epoch",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to=report_target,
        run_name="phobert-viquad2-full",
    )

    # 5. Khởi tạo Trainer và Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=default_data_collator,
    )

    print("Bắt đầu huấn luyện...")
    trainer.train()

    # 6. Lưu mô hình và tokenizer
    trainer.save_model("./models/phobert-viquad-final")
    tokenizer.save_pretrained("./models/phobert-viquad-final")
    print("Đã lưu mô hình và tokenizer tại ./models/phobert-viquad-final")


if __name__ == "__main__":
    train()