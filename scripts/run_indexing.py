import json
import os
from src.configs.settings import settings

def load_viquad_data(split="train"):
    file_path = os.path.join(settings.DATA_RAW_PATH, f"{split}.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

if __name__ == "__main__":
    data = load_viquad_data("train")
    print(f"Đã tải {len(data)} mẫu train.")
    print("Câu hỏi mẫu:", data[0]["question"])
    print("Ngữ cảnh mẫu:", data[0]["context"][:100], "...")