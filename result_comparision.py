import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)

# --- Biểu đồ (a): Hiệu năng Truy hồi trên 3.814 mẫu Validation ---
methods = ["BM25\n(Sparse)", "BGE-M3\n(Dense)", "Hybrid\n(RRF)", "Hybrid +\nReranker"]
r1 = [71.55, 70.45, 76.59, 87.89]
r3 = [85.74, 86.94, 90.90, 95.60]

x1 = np.arange(len(methods))
w1 = 0.35
b1 = ax1.bar(x1 - w1/2, r1, w1, label="Recall@1", color="#6baed6")
b2 = ax1.bar(x1 + w1/2, r3, w1, label="Recall@3", color="#2171b5")

ax1.set_title("(a) Hiệu năng Truy hồi (UIT-ViQuAD 2.0)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Tỷ lệ (%)", fontsize=10)
ax1.set_xticks(x1)
ax1.set_xticklabels(methods, fontsize=9)
ax1.set_ylim(0, 108)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(frameon=False, loc="upper left")

for bar in b1 + b2:
    h = bar.get_height()
    ax1.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h),
                 ha="center", va="bottom", fontsize=8)

# --- Biểu đồ (b): So sánh Chất lượng QA & Tỷ lệ Ảo giác ---
metrics = ["Overall\nEM", "Overall\nF1", "Abstention\nAcc (Unans.)", "Hallucination\nRate (↓)"]
zero_shot = [28.00, 50.19, 27.45, 72.55]
qlora = [49.60, 62.88, 69.28, 30.72]
phobert = [47.25, 57.88, 36.69, 63.31]  # 100 - 36.69 unanswerable_em

x2 = np.arange(len(metrics))
w2 = 0.26
b3 = ax2.bar(x2 - w2, zero_shot, w2, label="Qwen2.5-3B (Zero-shot)", color="#fc9272")
b4 = ax2.bar(x2, phobert, w2, label="PhoBERT-base (Extractive)", color="#9e9ac8")
b5 = ax2.bar(x2 + w2, qlora, w2, label="Qwen2.5-3B + QLoRA (RAG)", color="#238b45")

ax2.set_title("(b) So sánh Mô hình QA & Giảm Ảo giác", fontsize=11, fontweight="bold")
ax2.set_xticks(x2)
ax2.set_xticklabels(metrics, fontsize=8.5)
ax2.set_ylim(0, 88)
ax2.grid(axis="y", linestyle="--", alpha=0.4)
ax2.legend(frameon=False, loc="upper left", fontsize=8.5)

for bar in b3 + b4 + b5:
    h = bar.get_height()
    ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width()/2, h),
                 ha="center", va="bottom", fontsize=7.2)

plt.tight_layout()
plt.savefig("results_comparison.png", dpi=300, bbox_inches="tight")
print("Đã xuất xong tệp results_comparison.png!")