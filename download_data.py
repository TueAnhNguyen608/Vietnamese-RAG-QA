from datasets import load_dataset
import pandas as pd
import os

print("Đang tải UIT-ViQuAD 2.0...")
dataset = load_dataset("taidng/UIT-ViQuAD2.0")
os.makedirs("data/raw", exist_ok=True)

for split in ['train', 'validation', 'test']:
    if split in dataset:
        df = pd.DataFrame(dataset[split])
        df.to_json(f"data/raw/{split}.json", orient="records", force_ascii=False, indent=2)
        print(f"Đã lưu {split}.json với {len(df)} mẫu.")