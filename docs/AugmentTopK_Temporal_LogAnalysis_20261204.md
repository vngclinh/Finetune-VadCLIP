# Kết quả ghép augment với Temporal A ngày 04 tháng 12 năm 2026

Hai run tail26_temporal và repeat05_temporal đã hoàn tất 10 epoch. Cấu hình
Temporal-A hiện tại chưa cho AUC C vượt hai cấu hình augment lịch sử: selected
AUC lần lượt 87,6303% và 87,5013%, thấp hơn khoảng 0,54–0,55 điểm phần trăm.
Đối chiếu này là với run lịch sử, chưa phải đối chứng cùng phiên.

## Kiểm tra log và giao thức

- Đủ 260 lần đánh giá trong train: 120 lần giữa epoch và 10 lần cuối epoch
  cho mỗi run. Đủ hai lần chấm lại selected/final cho mỗi run.
- AUC/AP của cả hai nhánh từ bốn lượt chấm lại trùng các điểm train tương
  ứng. mAP chấm lại khớp đến độ chính xác hai chữ số được in.
- Seed 234, 10 epoch, batch 64 mỗi loader, LR 2e-5, MultiStepLR [4,8] ×0,1,
  AMP tắt, AdamW weight decay 0,01. C giữ hard top-k; A segment/kernel 3;
  TV A=0,05 trên view gốc; consistency bằng 0. Độ dài lưới 256.
- Torch 2.11.0+cu130, Python 3.13.16, NumPy 2.1.3, GPU Tesla T4. Dữ liệu:
  16.100 crop train, 290 video test; GT có 1.109.888 frame, 84.160 positive.
- 16 test trước train đều qua. Log có artifact completed.json, summary.json,
  selected/final weights cho cả hai run; xuất notebook/HTML hoàn tất. Không
  có traceback trong file đã nhận. Các warning debugger/mistune/nbconvert
  không làm dừng hai run.
- Thời gian train được in: 2,908 giờ và 2,828 giờ. Toàn log khoảng 5,80 giờ.

Runtime b910c5d82d83 dùng logger dictionary trước lần sửa hiển thị. Đây là
đúng bản người dùng tiếp tục chạy sau khi phản ánh form log. Nội dung số vẫn
được đọc từ metric có tên nhánh rõ ràng.

## Kết quả checkpoint

Đơn vị %. Selected chọn theo AUC C giữa epoch; final là cuối epoch 10 trước
lần rewind cuối. AP, AUC A và mAP trong mỗi dòng thuộc cùng checkpoint.

| Run | Điểm | Epoch / optimizer step | AUC C | AP C | AUC A | AP A | avg mAP |
|---|---|---|---:|---:|---:|---:|---:|
| Tail26 + Temporal-A | selected | 9 / 1011 | 87,6303 | 35,2269 | 85,6379 | 25,8280 | 6,1659 |
| Tail26 + Temporal-A | final | 10 / 1250 | 87,5883 | 35,1774 | 85,6336 | 25,8234 | 6,1772 |
| Repeat 5%, g4, cắt cuối + Temporal-A | selected | 5 / 521 | 87,5013 | 32,5194 | 86,5182 | 28,7715 | 8,5304 |
| Repeat 5%, g4, cắt cuối + Temporal-A | final | 10 / 1250 | 87,4491 | 32,7330 | 85,9563 | 27,9430 | 8,0688 |

Tail26 đứng trên repeat về AUC C và AP C. Repeat có AUC/AP A và mAP cao hơn.
Đây là khác biệt về mục tiêu; không có tổ hợp thắng mọi metric.

## So với augment chưa ghép Temporal A

Các mốc tail26 lịch sử được in ba chữ số thập phân. Mốc repeat có AUC/AP
độ chính xác đầy đủ trong CSV, mAP chỉ in hai chữ số.

| Cấu hình | AUC C selected cũ | AUC C selected mới | Chênh lệch điểm phần trăm |
|---|---:|---:|---:|
| Tail26 | 88,1740 | 87,6303 | -0,5437 |
| Repeat 5%, g4, cắt cuối | 88,0518 | 87,5013 | -0,5505 |

So đúng final với final:

| Cấu hình | Δ AUC C | Δ AP C | Δ avg mAP |
|---|---:|---:|---:|
| Tail26 + Temporal-A trừ tail26 cũ | -0,5017 | +1,1224 | -0,7658 |
| Repeat + Temporal-A trừ repeat cũ | -0,5559 | -0,0121 | -0,5912 |

Ở tail26, AP final tăng nhưng AUC và mAP final giảm. Ở repeat, AP final gần
như giữ nguyên, AUC giảm khoảng 0,556 điểm và mAP giảm khoảng 0,591 điểm.
Selected repeat có mAP 8,5304 so với 8,58 cũ, tức gần ngang theo độ chính xác
log; chưa có tín hiệu lợi ích định vị đủ để bù mức giảm AUC.

Selected AP/mAP của tail26 lịch sử không có trong bảng nguồn đang dùng;
không lấy AP/mAP final cũ để ghép vào so sánh selected.

## Diễn biến cuối epoch

| Epoch | Tail26 AUC C | Tail26 mAP | Repeat AUC C | Repeat mAP |
|---:|---:|---:|---:|---:|
| 1 | 86,1651 | 4,4305 | 86,3257 | 4,8662 |
| 2 | 87,1672 | 4,7215 | 87,0207 | 7,3440 |
| 3 | 87,3355 | 5,9012 | 86,8953 | 7,0866 |
| 4 | 87,4244 | 8,0914 | 86,6628 | 7,9317 |
| 5 | 87,5271 | 6,4631 | 87,3474 | 8,0395 |
| 6 | 87,5191 | 6,3321 | 87,3890 | 8,1269 |
| 7 | 87,4861 | 6,4639 | 87,2304 | 8,1171 |
| 8 | 87,5766 | 6,2688 | 87,2608 | 8,1903 |
| 9 | 87,5713 | 6,2459 | 87,4527 | 8,0702 |
| 10 | 87,5883 | 6,1772 | 87,4491 | 8,0688 |

Cuối mỗi epoch đều nạp lại model best, giữ optimizer. Vì vậy không diễn giải
chuỗi này như một quá trình train liên tục đơn thuần. Tail26 selected ở
epoch 9; repeat selected ở epoch 5. Không có bằng chứng từ log hiện tại rằng
chỉ tăng số epoch sẽ khắc phục mức giảm AUC.

## Đỉnh mAP nằm ở điểm khác

| Run | Max mAP quan sát | Epoch / step | AUC C cùng điểm | mAP tại selected |
|---|---:|---|---:|---:|
| Tail26 + Temporal-A | 8,0914 | 4 / 500, cuối epoch | 87,4244 | 6,1659 |
| Repeat + Temporal-A | 9,1850 | 3 / 271, giữa epoch | 86,8732 | 8,5304 |

Không ghép AUC selected với max mAP thành kết quả của một model. Luật hiện
tại chỉ lưu selected theo AUC C và final, không bảo đảm giữ checkpoint tại
đỉnh mAP hoặc cuối epoch 4. Mốc 8,0914 của tail26 nằm ở epoch-end, không tham
gia chọn best AUC.

## Hướng chạy tiếp theo

Giữ nguyên kết quả hai run này và chuyển sang nhóm Soft theo kế hoạch:

```python
RUNS_THIS_SESSION = ['tail26_soft', 'repeat05_soft']
```

Giữ seed, batch, epoch và lịch LR. Soft chạy trên C/A với nhiệt độ 1,
không segment, smoothing hoặc TV. Sau Soft mới chạy Multi 1/5/10/20%.
Không lặp Temporal cùng cấu hình để tìm một kết quả khác; nếu cần phân tích
nguyên nhân về sau, phải tách segment, kernel 3 và TV bằng ablation.

Kết quả hiện tại chưa chứng minh Temporal-A làm giảm AUC trong mọi điều kiện:
chỉ có một seed và mốc so lịch sử, đồng thời gói Temporal-A thay đổi ba
thành phần. Log không đủ để quy nguyên nhân chắc chắn cho TV, chọn cửa sổ
liên tục hoặc overfitting. Các run baseline được bỏ theo yêu cầu người dùng.

## Dữ liệu và nguồn đối chiếu

- [Checkpoint CSV](../results/results/augment_topk_temporal_analysis_20261204/checkpoint_summary.csv)
- [Metric 260 lượt chấm](../results/results/augment_topk_temporal_analysis_20261204/training_evaluations.csv)
- [Chênh lệch với augment cũ](../results/results/augment_topk_temporal_analysis_20261204/delta_vs_historical_augment.csv)
- [Phân tích JSON](../results/results/augment_topk_temporal_analysis_20261204/analysis.json)
- [Log đã nhận](../results/results/augment_topk_temporal_analysis_20261204/received_kaggle_log.txt)

Mốc repeat:
`results/results/frame_repeat_tail_g4_analysis_20261116/checkpoint_summary_from_log.csv`.
Mốc tail26: bảng kết quả trong
`docs/BaoCao_TongHop_ShiftAugment_va_AdaptiveRescale_2709.docx`.

Script trích xuất: `code/analyze_augment_topk_temporal_log.py`.
