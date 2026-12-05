# Augment kết hợp Temporal K, Soft Top K và Multi K

Module chạy đúng sáu tổ hợp: `tail26` hoặc `repeat05` kết hợp với `temporal`,
`soft` hoặc `multi`. Không có run baseline hoặc top-k đơn lẻ trong CLI/notebook.

Notebook chính: **`code/train_augment_topk_kaggle.ipynb`**. File khoảng 105 KB,
chứa đủ sáu tổ hợp và toàn bộ code thí nghiệm ở dạng văn bản, theo cấu trúc
notebook repeat trước đây. Không cần ZIP/code dataset hoặc push module mới.
Dependency gốc được lấy từ commit khóa e8aa527 và kiểm tra checksum.
`support_provenance.json` lưu checksum dependency để builder dùng độc lập.
Dataset đánh giá được đóng gói trong `evaluation_dataset.py`; không phụ thuộc
phần dọn dẹp các trainer prototype trong workspace cục bộ.

Mặc định `RUNS_THIS_SESSION=['tail26_temporal','repeat05_temporal']`. Phiên
Soft chọn `['tail26_soft','repeat05_soft']`; phiên Multi chọn
`['tail26_multi','repeat05_multi']`. Có thể chọn một run hoặc cả sáu.

Import lên Kaggle, bật GPU/Internet, Add Input feature UCF-Crime rồi Run All.
Notebook dưới 1 MB. Tokenizer đi cùng dependency gốc được lấy từ commit khóa.
Có thể giữ một phần tử trong `RUNS_THIS_SESSION` để tách phiên.
`FEATURE_OVERRIDE=None` tự tìm thư mục bằng đường dẫn CSV; đặt đường dẫn cụ
thể nếu có nhiều bản feature trong Input.

Mặc định: seed 234, 10 epoch, AdamW LR 2e-5, batch 64 mỗi loader,
MultiStepLR `[4,8]` × 0.1, AMP tắt, CLIP ViT-B/16 đóng băng và phần VadCLIP
khởi tạo mới. Hai view chung model, loss C/A trung bình hai view, text loss
một lần, consistency bằng 0. Đánh giá giữ nguyên evaluator hiện tại.

Console giữ format cũ `epoch: ... | step: ... | loss1: ... | loss2: ... |
loss3: ...`, trong đó step là số mẫu trong epoch theo i×batch×2. Loss1=C,
loss2=A (đều trung bình hai view), loss3=text. Temporal thêm loss_smooth_a
và weighted_smooth_a. Evaluator in AUC1/AP1, AUC2/AP2, mAP như trước; không
in lặp các dictionary [train]/[evaluation]. CSV/JSON vẫn giữ tên metric đầy đủ.

| Pooling | C | A | TV A |
|---|---|---|---|
| temporal | Hard top-k gốc | Segment dài k trên logits qua kernel 3 | 0.05, chỉ view gốc |
| soft | Soft top-k, nhiệt độ 1 | Soft top-k từng lớp, nhiệt độ 1 | 0 |
| multi | Mean top-k tại 1/5/10/20% | Cùng các mức, riêng từng lớp | 0 |

`topk_pooling.py` và `temporal_smoothness.py` giữ nguyên nội dung chuẩn hóa LF
từ Belldenchoi/VadCLIP, commit `e10e1a1a5745ff3f4cacfd781c72b26d7e0aaa57`.
Checksum và nguồn nằm trong `upstream_provenance.json`.

Kiểm tra trên môi trường có PyTorch:

```powershell
python -B -m unittest discover -s VadCLIP/augment_topk/tests -v
python code/build_augment_topk_single_notebook.py
python -B code/verify_augment_topk_single_notebook.py
```

Notebook chạy smoke hai bước với CLIPVAD thật trước mỗi run khi
`RUN_SMOKE_TEST=True`. Smoke không thay thế huấn luyện/đánh giá UCF-Crime.

Mỗi run giữ `model_selected.pth`, `model_final.pth`, CSV metric, config,
metric chấm lại selected/final và completion manifest. Best được chọn từ AUC C
giữa epoch; cuối epoch nạp lại model best, giữ optimizer đang chạy. Final được
lưu trước lần rewind cuối. Run dở không tự resume; đổi EXPERIMENT_LABEL để
chạy lại. Notebook không ghi đè output cũ và chỉ bỏ qua artifact hoàn chỉnh,
khớp cấu hình cùng checksum.

Báo cáo triển khai chi tiết: [docs/AugmentTopK_Implementation_Report.md](../../docs/AugmentTopK_Implementation_Report.md).
