import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from src.rag.prompt import build_rag_messages


class QwenRAGGenerator:
    """Local LLM Generator sử dụng Qwen2.5-7B-Instruct lượng tử hóa 4-bit tối ưu VRAM T4."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
        )
        self.model.eval()

    @staticmethod
    def postprocess_answer(raw_text: str) -> str:
        text = raw_text.strip()
        # Chuẩn hóa câu từ chối về chuỗi rỗng "" để khớp chuẩn chấm điểm SQuAD/ViQuAD 2.0
        upper = text.upper()
        if (
            "KHÔNG CÓ THÔNG TIN" in upper
            or "KHÔNG ĐƯỢC ĐỀ CẬP" in upper
            or "KHÔNG TÌM THẤY THÔNG TIN" in upper
            or "NGỮ CẢNH KHÔNG CUNG CẤP" in upper
        ):
            return ""
        text = re.sub(r"^(Trả lời|Đáp án)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
        return text

    def generate(self, question: str, contexts: list[str], max_new_tokens: int = 64) -> str:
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