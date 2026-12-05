# Báo cáo triển khai augment kết hợp top k cho VadCLIP

Cập nhật ngày 04/12/2026. Phạm vi gồm hai augment đã chọn — tail26 và lặp
5%, gap 4, cắt cuối — ghép riêng với Temporal K, Soft Top-K và Multi-K.
Người dùng tự chạy notebook trên Kaggle. Không gửi job qua API/CLI và không
thực hiện các run baseline.

## Notebook chính theo cấu trúc notebook cũ

File bàn giao chính hiện tại là `code/train_augment_topk_kaggle.ipynb`, khoảng
105 KB. Một notebook chứa đủ sáu tổ hợp, với RUN_CONFIGS và RUNS_THIS_SESSION.
Mặc định chạy hai tổ hợp Temporal; chọn hai tên Soft hoặc Multi để chạy các
phiên tiếp theo. Không cần ZIP hoặc dataset chứa code, không có base64.

Notebook lấy dependency VadCLIP gốc từ commit e8aa527 như notebook repeat
trước đây và xác minh checksum. Toàn bộ module thí nghiệm mới, helper dataset
repeat và dataset test được đặt trực tiếp trong các cell dạng văn bản rồi
ghi ra runtime. Không yêu cầu push code mới lên GitHub. Các phần lần lượt:
cấu hình, dependency, source module, ghi runtime, kiểm tra dữ liệu/GT,
unit tests, train các run đã chọn và tổng hợp selected/final.

Builder: `code/build_augment_topk_single_notebook.py`. Kiểm tra thực thi các
cell ghi source, CLI và test runtime bằng
`code/verify_augment_topk_single_notebook.py`; kết quả lưu ở
`results/results/augment_topk_single_notebook_verification/`.

Các notebook nhúng nén và launcher ZIP mô tả bên dưới là phương án đóng gói
trước đó; không cần dùng chúng cho cách chạy một notebook chính này.

## Sáu cấu hình đã triển khai

| Pooling | Tail26 | Lặp 5%, gap 4, cắt cuối |
|---|---|---|
| Temporal-A | tail26_temporal_e10_s234 | repeat05_temporal_e10_s234 |
| Soft Top-K | tail26_soft_e10_s234 | repeat05_soft_e10_s234 |
| Multi-K | tail26_multi_e10_s234 | repeat05_multi_e10_s234 |

CLI chỉ nhận `--augmentation tail26/repeat05` và
`--pooling temporal/soft/multi`. Mean pooling có trong module để kiểm tra
tương đương loss cũ, không được mở thành một cấu hình huấn luyện.

## Luồng dữ liệu và cách ghép

Feature CLIP được xử lý bằng `tools.process_feat` hiện có: video dài nén về
256 vị trí; video ngắn giữ độ dài hợp lệ và padding zero phía sau. Dataset tạo
view gốc và một view augment. Hai view được ghép theo chiều batch, đưa qua
cùng CLIPVAD trong một forward, rồi tách logits C/A để tính loss riêng.

`dataset_adapters.py` tái sử dụng trực tiếp `UCFAugmentDataset` và
`TemporalFrameRepeatDataset`. Hình học augment được giữ từ code hiện có.

Tail26 dùng offset có dấu -26: thêm zero ở đầu, bỏ phần vượt cuối lưới.
Độ dài pooling là min(L+26,256), bao gồm zero ở đầu theo đúng cấu hình lịch sử.
View gốc và view dịch tự tính k theo độ dài riêng. Ví dụ L=100 có k=7;
view dịch dài 126 có k=8.

Repeat05 tính số bản sao floor(0.05L+0.5). Vị trí được chọn trong tiền tố hợp
lệ, cách nhau ít nhất 4 theo tọa độ chuỗi gốc; mỗi vị trí chèn một bản sao
ngay sau nó. Chuỗi sau chèn bị cắt cuối về L rồi padding về 256. Hai view có
cùng L, nên cùng k khi dùng Temporal/Soft. Generator riêng và quy tắc chọn vị
trí được giữ từ module repeat hiện tại; padding không phải ứng viên để lặp.

Mỗi run dùng một loại augment. Không nối tail và repeat, không thêm view thứ
ba, không thêm ràng buộc hai view phải chọn cùng chỉ số thời gian.

## Pooling và loss

Console đã được đưa về format trainer augment cũ: `epoch | step | loss1 |
loss2 | loss3`. Step trong dòng train dùng số mẫu i×batch_size×2 của epoch;
step lưu trong CSV/JSON chọn checkpoint vẫn là global optimizer step.
Loss1 tương ứng C trung bình hai view; loss2 tương ứng A trung bình hai
view; loss3 là text regularization. Nhóm Temporal in thêm loss_smooth_a và
weighted_smooth_a. Evaluator cũ tiếp tục in AUC1/AP1, AUC2/AP2 và mAP;
loại dòng dictionary [evaluation] trùng lặp và dòng dictionary [train].
Việc đổi console không đổi objective, nhịp đánh giá hay chọn checkpoint.

Mean/Soft/Temporal dùng k=min(L,floor(L/16)+1). C dùng sigmoid của logits;
A dùng logits từng lớp trước softmax, với lựa chọn vị trí độc lập theo lớp.

Temporal giữ C hard top-k gốc. A làm mượt logits bằng fixed mean Conv1D
kernel 3, replicate padding ở biên, rồi chọn cửa sổ liên tiếp dài k có trung
bình cao nhất riêng từng lớp. Giá trị pooled là trung bình logits đã làm
mượt trong cửa sổ. Bật từ epoch 1, thêm TV A=0.05 trên view gốc. TV lấy trung
bình |p[t+1]-p[t]| với p=1-P(Normal) từ logits A gốc; padding phía sau bị loại.
Đây là cấu hình Temporal-A gồm segment, kernel 3 và TV; kết quả đo cả gói.

Soft vẫn chọn hard top-k, sau đó dùng softmax(score/temperature) làm trọng số
trong tập đã chọn. Mặc định nhiệt độ C/A đều bằng 1 và không thay đổi theo
epoch. Có cờ CLI để đổi nhiệt độ khi chủ động thiết kế một thí nghiệm khác.
Không bật segment, convolution smoothing hoặc TV ở nhóm này.

Multi tính mean top-k tại 1%, 5%, 10%, 20%, k dùng phép làm tròn lên. Với
L=256, k là 3,13,26,52. Các k trùng nhau ở video ngắn được gộp, đúng code
upstream. Lấy trung bình các kết quả pooling trước khi tính BCE hoặc CE;
không lấy trung bình loss của bốn thang. C/A đều dùng Multi, không TV/segment.

Loss tổng:

```text
L_C = 0.5 * (L_C_original + L_C_augmented)
L_A = 0.5 * (L_A_original + L_A_augmented)
L_total = L_C + L_A + L_text + lambda_TV * TV_A_original
lambda_TV = 0.05 với Temporal; 0 với Soft/Multi
```

Text regularization tính một lần. Không có consistency, rescale, EWC, AIS,
Dual-K hoặc ranking loss. Probability BCE của C giữ như code lịch sử, không
thêm clamp mới. Chế độ mean được kiểm tra cả giá trị loss và gradient với
hai hàm CLAS2/CLASM lấy trực tiếp từ AST của trainer cũ.

## Các file mới và trách nhiệm

| File trong VadCLIP/augment_topk | Trách nhiệm |
|---|---|
| bootstrap.py | Thiết lập đường dẫn đến dependency src/repeat hiện có |
| assets.py | Tải/khôi phục tokenizer từ cache hoặc Input, xác minh SHA256 |
| dataset_adapters.py | Chuẩn hóa tuple của hai dataset augment |
| topk_pooling.py | Pooling giữ nguyên từ upstream đã khóa commit |
| temporal_smoothness.py | TV theo độ dài hợp lệ, giữ nguyên từ upstream |
| losses.py | C/A pooling, text loss, objective hai view |
| options.py | CLI giới hạn sáu tổ hợp, kiểm tra tham số |
| train.py | Khởi tạo, train, log, checkpoint, chấm lại selected/final |
| kaggle_runtime.py | Tìm dataset, kiểm tra input, chạy subprocess, tổng hợp |
| tests/test_augment_topk.py | Test giá trị/gradient, dữ liệu, optimizer và artifact |
| upstream_provenance.json | Nguồn và SHA256 của hai module pooling/TV |
| notebook_build.json | SHA256, kích thước và số file trong bundle notebook |

Các file hỗ trợ trong code/:

- `build_augment_topk_notebooks.py`: đóng gói runtime và sinh ba notebook.
- `verify_augment_topk.py`: kiểm tra notebook, giải nén bản nhúng, chạy test
  độc lập; có lựa chọn smoke thật bằng CLIPVAD trên GPU.

Trainer/model/dataset cũ được tái sử dụng và giữ nguyên trên đĩa. Mã nguồn
pooling từ Belldenchoi/VadCLIP được khóa tại commit
`e10e1a1a5745ff3f4cacfd781c72b26d7e0aaa57`.

## Cấu hình huấn luyện mặc định

| Tham số | Giá trị |
|---|---|
| Seed | 234 |
| Epoch | 10 |
| Batch mỗi loader | 64 Normal; 64 Abnormal |
| Batch forward khi augment | 256 view: 128 gốc + 128 augment |
| Optimizer | AdamW, weight decay mặc định 0.01 |
| Learning rate | 2e-5 |
| Scheduler | MultiStepLR [4,8], gamma=0.1 |
| LR epoch 1–4 / 5–8 / 9–10 | 2e-5 / 2e-6 / 2e-7 |
| Workers | 4, persistent khi có workers |
| AMP | Tắt |
| Khởi tạo | VadCLIP học từ đầu, CLIP ViT-B/16 tiền huấn luyện đóng băng |
| Đánh giá | Evaluator hiện tại, feature gốc, không pooling/augment khi test |

Nhịp đánh giá giữa epoch giữ phép tính i*batch_size*2 modulo 1280 của trainer
cũ. Với 125 batch/epoch có 12 lần chấm giữa epoch và một lần chấm cuối epoch.
Chỉ AUC C giữa epoch tham gia chọn best. Cuối epoch nạp lại trọng số model
best nhưng giữ optimizer hiện tại. Epoch-end metric chỉ để log.

Final được lưu trước lần rewind cuối. Sau train, nạp lần lượt file selected
và final để chấm lại và xuất JSON. Không ghép đỉnh AP/mAP từ checkpoint khác
vào dòng selected. AUC/AP trong metrics.csv là tỷ lệ 0–1; CSV tổng hợp đổi
sang %. mAP vốn là %, được giữ nguyên khi tổng hợp.

## Ba notebook Kaggle

Bổ sung launcher nhẹ khi bản nhúng tiếp tục gặp lỗi commit trên Kaggle:

- `code/train_augment_temporal_topk_kaggle_lite.ipynb`
- `code/train_augment_soft_topk_kaggle_lite.ipynb`
- `code/train_augment_multi_topk_kaggle_lite.ipynb`

Mỗi file khoảng 9,5 KB, không nhúng base64. Upload file
`code/vadclip_augment_topk_runtime.zip` thành Kaggle Dataset rồi gắn qua Input
cùng feature dataset. ZIP chứa code và dữ liệu tokenizer, được xác minh
checksum. Launcher hỗ trợ cả archive lẫn thư mục Input đã giải nén. Cách
đóng gói thay đổi; loss/model/cấu hình thí nghiệm giữ nguyên.

Text các cell người dùng gửi lại có 183.602 byte và checksum bundle khớp bản
nhúng đã giảm kích thước. Text này không chứa output hoặc metadata của file
ipynb, nên chưa đủ để xác định thành phần cụ thể trong dữ liệu commit bị
Kaggle từ chối. Không quy nguyên nhân lỗi lặp lại cho bản source cũ.

1. `code/train_augment_temporal_topk_kaggle.ipynb`
2. `code/train_augment_soft_topk_kaggle.ipynb`
3. `code/train_augment_multi_topk_kaggle.ipynb`

Mỗi notebook nhúng cùng bundle source ZIP/base64 với checksum SHA256; cell
giải nén kiểm tra từng file. Không phụ thuộc GitHub clone hoặc commit mới
được push. Bundle có mã runtime, code tokenizer CLIP, evaluator, danh sách
CSV, annotations và GT generator; không nhúng feature hoặc trọng số model.
Dữ liệu tokenizer `bpe_simple_vocab_16e6.txt.gz` (1.356.917 byte) được tải
riêng từ URL khóa commit, xác minh SHA256 trước khi cài vào runtime. Có thể
dùng file khớp checksum trong Input hoặc cache. Cách đóng gói này giữ mỗi
notebook dưới giới hạn kernel source 1 MB của Kaggle; bộ sinh và bộ kiểm tra
đều từ chối notebook từ 1.000.000 byte trở lên.

Bản CLIP trong bundle đổi duy nhất câu import `pkg_resources.packaging`
thành `packaging` để tương thích setuptools mới. Model và phép tính giữ
nguyên. Nếu thiếu ftfy/regex/packaging, notebook cài các package này; không
thay phiên bản Torch/CUDA/NumPy của Kaggle.

Cách chạy:

1. Import notebook Temporal lên Kaggle, bật GPU và Internet.
2. Add Input dataset feature UCF-Crime, với các thư mục lớp như Abuse/,
   Arrest/… khớp đường dẫn CSV. Notebook tự tìm root hoặc nhận FEATURE_ROOT.
3. Giữ mặc định hai run, hoặc chọn một phần tử trong RUNS_THIS_SESSION.
4. Run All. Notebook kiểm tra input, sinh GT, chạy unit tests, smoke hai bước
   optimizer với model thật rồi mới chạy dài từng tổ hợp.
5. Save Version với Output. Tiếp tục notebook Soft rồi Multi ở phiên khác.

CLIP ViT-B/16 được tải chính thức khi khởi tạo hoặc lấy từ Input nếu có file
ViT-B-16.pt khớp checksum. Không cần nhập Kaggle API key trong notebook.

Đầu vào được kiểm tra đủ 16.100 crop train, 290 video test, 8.000 Normal crop
và 8.100 Abnormal crop. Kiểm tra đường dẫn cho toàn bộ CSV, lấy mẫu kiểm tra
shape [L,512], tạo GT theo đúng thứ tự CSV và đối chiếu tổng frame.
Nhận dạng feature gồm inventory tên/kích thước và hash một số file mẫu;
đây không phải checksum đầy đủ của toàn bộ dataset.

## Artifact và chạy lại

Mỗi run lưu:

```text
config.json
metrics.csv
model_selected.pth
selected.json
model_final.pth
selected_evaluation.json
final_evaluation.json
summary.json
completed.json
```

Thư mục kết quả chung giữ environment_and_data.json, log unit/smoke/train,
make_gt.log và ranked_results_percent.csv. Run hoàn tất chỉ được bỏ qua khi
chữ ký code/data/environment/config và hash artifact còn khớp. Output dở hoặc
khác config gây lỗi rõ ràng; chọn RESULT_ROOT mới để chạy lại từ đầu.
Không hỗ trợ resume giữa epoch trong phiên bản này.

## Kiểm tra và giới hạn kết quả

Các kiểm tra được chạy từ bản source thực sự nhúng trong notebook, ở thư mục
tạm độc lập. Chi tiết thực thi và trạng thái nằm trong
`results/results/augment_topk_verification/verification.json`; log test và
log smoke từng tổ hợp nằm cùng thư mục.

Kết quả kiểm tra ngày 04/12/2026: 13 unit/integration test đều qua; ba
notebook hợp lệ theo nbformat, mỗi notebook 14 cell, kiểm tra cú pháp toàn
bộ code cell và checksum của 30 file nhúng. Cả sáu tổ hợp đều qua một bước
optimizer với CLIPVAD thật và feature tổng hợp. Môi trường kiểm tra model
thật: Python 3.12.7, Torch 2.7.1+cu118, NumPy 1.26.4, NVIDIA RTX 4060 Laptop
GPU. Đây khác môi trường Kaggle; notebook sẽ ghi lại môi trường thực tế.

Bundle source ở lần kiểm tra model thật đầu tiên có SHA256
`454fc30558f5bf2116cbd10b66cd33179ec7e8e6ae13634a7e70c9b20ced571d`.
Lần đóng gói đầu khoảng 2,17 MB mỗi notebook đã vượt giới hạn commit của
Kaggle. Bản sửa tách dữ liệu tokenizer ra ngoài, giảm mỗi notebook còn khoảng
0,20 MB. SHA256 và kích thước chính xác của bản hiện hành nằm trong
`VadCLIP/augment_topk/notebook_build.json`. Phép tính train không đổi.

Test bao phủ mean loss/gradient khớp code cũ, bỏ padding, Soft giá trị và
gradient, Temporal pooling, các mức Multi, loss hai view và TV scope, hình
học dataset, optimizer updates, chọn checkpoint chỉ ở giữa epoch, rewind,
final trước rewind, đơn vị bảng tổng hợp, phát hiện artifact thay đổi và
không có run baseline trong CLI.

Smoke model thật dùng feature tổng hợp và một bước optimizer cho từng tổ
hợp, với CLIP chính thức đã cache. Nó kiểm tra khả năng tích hợp forward,
backward và dependency thực tế; không thay thế phép chạy UCF-Crime đầy đủ.

Chưa có AUC/AP/mAP mới của sáu tổ hợp trên UCF-Crime. Người dùng đã yêu cầu
bỏ baseline, vì vậy bảng mới xếp hạng hiệu năng của các tổ hợp. Chỉ so số
với run lịch sử chưa tách được tác động nhân quả của từng thành phần.
Việc chọn checkpoint theo test giữ giao thức cũ và kết quả thuộc giai đoạn
thăm dò; cần validation và nhiều seed để xác nhận kết luận cuối cùng.
