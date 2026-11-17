import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, Trainer, TrainingArguments, default_data_collator
from src.ingestion.qa_dataset import prepare_train_features
from src.configs.settings import settings
import os

class ViQuADDataset(Dataset):
    def __init__(self, features):
        self.features = features
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx]) for k, v in self.features.items()}

def train():
    # 1. Load data
    with open(os.path.join(settings.DATA_RAW_PATH, "train.json"), "r", encoding="utf-8") as f:
        train_data = json.load(f)
    
    # Lấy 2000 mẫu để chạy thử trước cho nhanh (khi nào chạy mượt thì xóa dòng này đi)
    train_data = train_data[:2000] 

    # 2. Load Tokenizer và Model
    print("Đang tải mô hình PhoBERT...")
    tokenizer = AutoTokenizer.from_pretrained(settings.PHOBERT_MODEL)
    model = AutoModelForQuestionAnswering.from_pretrained(settings.PHOBERT_MODEL)

    # 3. Tiền xử lý
    print("Đang tokenize dữ liệu...")
    # Chuyển list dict thành dict of lists để tokenizer xử lý
    train_dict = {k: [item[k] for item in train_data] for k in train_data[0].keys() if k != 'id'}
    train_features = prepare_train_features(train_dict, tokenizer)
    train_dataset = ViQuADDataset(train_features)

    # 4. Cấu hình huấn luyện
    training_args = TrainingArguments(
        output_dir="./models/phobert-viquad",
        eval_strategy="no",  # Sửa từ evaluation_strategy thành eval_strategy cho transformers mới
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        save_strategy="epoch",
        fp16=torch.cuda.is_available(), # Dùng GPU nếu có
        logging_steps=100,
        report_to="none" # Tắt báo cáo W&B để đỡ rườm rà
    )

    # 5. Khởi tạo Trainer và Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer, # Sửa từ tokenizer thành processing_class cho transformers mới
        data_collator=default_data_collator,
    )

    print("Bắt đầu huấn luyện...")
    trainer.train()
    
    # 6. Lưu mô hình
    trainer.save_model("./models/phobert-viquad-final")
    print("Đã lưu mô hình tại ./models/phobert-viquad-final")

if __name__ == "__main__":
    train()