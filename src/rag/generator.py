import os
import re
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from src.configs.settings import settings
from src.rag.prompt import build_rag_messages


class QwenRAGGenerator:
    """Local LLM Generator sử dụng Qwen2.5 (4-bit) + tùy chọn nạp LoRA Adapter."""

    def __init__(self, model_name: str | None = None, lora_path: str | None = None):
        model_name = model_name or settings.LLM_MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            device_map="auto",
        )

        if lora_path and os.path.exists(lora_path):
            print(f"Đang gắn LoRA Adapter từ: {lora_path}")
            self.model = PeftModel.from_pretrained(base_model, lora_path)
            self.is_lora = True
        else:
            self.model = base_model
            self.is_lora = False

        self.model.eval()

    @staticmethod
    def postprocess_answer(raw_text: str) -> str:
        text = raw_text.strip()
        upper = text.upper()
        abstention_keywords = (
            "XIN LỖI",
            "KHÔNG CÓ TRONG NGỮ CẢNH",
            "KHÔNG CÓ THÔNG TIN",
            "KHÔNG ĐƯỢC ĐỀ CẬP",
            "KHÔNG TÌM THẤY THÔNG TIN",
            "NGỮ CẢNH KHÔNG CUNG CẤP",
        )
        if any(kw in upper for kw in abstention_keywords):
            return ""

        text = re.sub(
            r"^(Trả lời|Đáp án|Câu trả lời là|Đáp án là|Theo ngữ cảnh,?)\s*:?\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()
        return text.rstrip(".")

    def generate(self, question: str, contexts: list[str], max_new_tokens: int = 48) -> str:
        messages = build_rag_messages(question, contexts)
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
        raw_answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return self.postprocess_answer(raw_answer)