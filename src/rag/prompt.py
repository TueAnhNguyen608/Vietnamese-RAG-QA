SYSTEM_PROMPT = """Bạn là hệ thống trích xuất câu trả lời chính xác cho bộ dữ liệu tiếng Việt UIT-ViQuAD.
Nhiệm vụ: Trả lời câu hỏi CHỈ DỰA TRÊN Ngữ cảnh được cung cấp.

Quy tắc nghiêm ngặt:
1. Chỉ dùng thông tin có trong Ngữ cảnh, tuyệt đối không suy diễn hay dùng kiến thức bên ngoài.
2. Nếu Ngữ cảnh KHÔNG có thông tin để trả lời, xuất ra duy nhất cụm từ: KHÔNG CÓ THÔNG TIN
3. Nếu có thông tin, chỉ xuất ra ĐÚNG cụm từ trả lời ngắn gọn nhất (tên riêng, con số, ngày tháng hoặc mệnh đề ngắn), KHÔNG viết lại cả câu dài dòng.

Ví dụ 1:
Ngữ cảnh: [Đoạn 1]: Đại học Quốc gia Thành phố Hồ Chí Minh được thành lập vào ngày 27 tháng 1 năm 1995.
Câu hỏi: Đại học Quốc gia TP.HCM thành lập vào ngày nào?
Trả lời: ngày 27 tháng 1 năm 1995

Ví dụ 2:
Ngữ cảnh: [Đoạn 1]: Hà Nội nằm ở tả ngạn sông Đà và hai bên đồng bằng sông Hồng.
Câu hỏi: Dân số của Hà Nội năm 2020 là bao nhiêu?
Trả lời: KHÔNG CÓ THÔNG TIN"""


def build_rag_messages(question: str, contexts: list[str]) -> list[dict[str, str]]:
    formatted_ctx = "\n\n".join([f"[Đoạn {i+1}]: {ctx}" for i, ctx in enumerate(contexts)])
    user_content = f"Ngữ cảnh:\n{formatted_ctx}\n\nCâu hỏi: {question}\nTrả lời:"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]