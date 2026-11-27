SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp trích xuất tiếng Việt. "
    "Dựa vào ngữ cảnh được cung cấp, hãy trích xuất câu trả lời ngắn gọn, chính xác nhất "
    "(chỉ nêu cụm từ khóa, không giải thích dài dòng). "
    "Nếu ngữ cảnh hoàn toàn không chứa thông tin để trả lời, hãy trả lời đúng nguyên văn: "
    "\"Xin lỗi, thông tin không có trong ngữ cảnh được cung cấp.\""
)


def build_rag_messages(question: str, contexts: list[str]) -> list[dict[str, str]]:
    joined_context = "\n\n".join(ctx.strip() for ctx in contexts if ctx.strip())
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Ngữ cảnh:\n{joined_context}\n\nCâu hỏi: {question.strip()}",
        },
    ]