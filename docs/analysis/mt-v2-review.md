# Mean Teacher và mức sẵn sàng submit BHSD v2

Ngày 13/12/2026 · Git `c1b580f` · [Manifest](../agent/official_runs_manifest.json) · [Tracker](../agent/official_runs_tracker.md) · [Giao thức](../guides/benchmark-protocol.md)

**Có thể bắt đầu Wave 1. Mean Teacher binary sẵn sàng ở mức cấu hình và kiểm thử cục bộ cho Wave 2.** Chạy mới SupOnly 8L và 31L để có đối chứng cùng backbone. MT cũ dùng V-Net Plain, Batch Dice và quy trình lấy patch khác. Không resume checkpoint cũ hoặc khởi tạo từ trọng số 154L. Chưa submit hay sửa trạng thái chính thức.

## 1. Kết quả đọc trực tiếp từ W&B

[60 mốc validation MT binary](mt-v2-history.csv) · [Đối chiếu cấu hình 17 run](mt-v2-config.csv). CSV cấu hình so sánh các trường huấn luyện, mô hình, dữ liệu và validation trong W&B với cấu hình gộp theo method, YAML, số nhãn và ngân sách trong manifest. Dấu — là trường vắng mặt. Các mặc định suy ra từ mã nguồn được giải thích bên dưới. Loại đường dẫn, tên phiên chạy, DDP phụ thuộc GPU và phần lớn thiết lập lưu trữ.

Mọi chỉ số dưới đây tính theo %. DSC binary là trung bình theo ca trên 38 ca validation Fold 0, gồm cả ca âm tính. P/R là precision và recall micro. Best lấy theo val/mDice của EMA. Mỗi run có 30 mốc cách nhau 500 bước, cực đại khớp summary. TB5 tính từ 13.000 đến 15.000. Theo giao thức, test.list trùng val.list.

| Run | Git | Nhãn | Best @ bước | P/R tại best | Final 15k | P/R tại final | TB5 |
|---|---|---|---|---|---|---|---|
| [yzdw5mfg][mt8] | cbef102 | 8L + 146U | 43,51 @ 5.000 | 47,55 / 65,01 | 41,79 | 45,57 / 62,96 | 41,98 |
| [q9k5ig5e][mt31] | 4d82bea | 31L + 123U | 53,78 @ 14.000 | 66,03 / 68,05 | 53,27 | 65,50 / 68,00 | 53,59 |

- Tracker W1-01 ghép best DSC với P/R final. Nếu bảng yêu cầu cùng checkpoint, dùng 47,55 / 65,01. W3-03 lịch sử còn trống dù có run 31L hoàn tất. Cả hai ID thuộc cấu hình cũ.
- Hai run khớp chính xác cả fingerprint train/val và toàn bộ labeled_indices trong binary_v2_reference. YAML dùng stratified, cần xác nhận lại giá trị resolved sau khi chạy mới.
- SupOnly Plain có best 48,58 (xlgxzpzw, 8L) và 55,59 (0tce9gg3, 31L). MT thấp hơn tương ứng 5,06 và 1,81 điểm theo số gốc. Đây là chênh lệch lịch sử giữa các cấu hình, chưa đo được tác động riêng của SSL v2.

## 2. Cùng tên fsl_aligned, khác thí nghiệm

Đối chiếu [preset binary](../../configs/experiments/bhsd_mt_vnet5_fsl_aligned_fold0.yaml), [Kaggle](../../configs/kaggle/notebook_presets.json), [Mean Teacher](../../methods/mean_teacher.py), [dataloader](../../data/dataloader_factory.py) và mặc định VNet ở đúng commit của từng run. Không dùng nhãn Plain trong mô tả cũ để suy ra cấu hình. Riêng YAML tại 5f7306a đã bật overlap và outer_convs=2 trước commit mới nhất.

| Thành phần | W&B binary 8L và 31L | V2 binary |
|---|---|---|
| V-Net 5 tầng nf16 | Plain, overlap_downsample=false, outer_convs=1 | 5+ Overlap, true, 2 như fkhmrszp |
| Tham số mỗi mạng, dựng từ spec | 9.911.442 | 10.707.154, tăng 8,03% |
| Batch Dice | Bật | Tắt, tính theo mẫu cho Dice giám sát và phần Dice trong hybrid |
| deterministic | false | true, tắt cuDNN benchmark |
| nnunet mở rộng | RandomPaddedPreCrop → flip/rot → xoay trục → scale → CenterCrop | flip/rot → xoay trục → scale → RandomCrop với p_fg=0,5 |
| val_surface_metrics | 8L tắt, 31L bật | Bật từ base.yaml |
| CE / Dice giám sát | 0,5 / 0,5 theo core/constants.py | Ghi rõ 0,5 / 0,5 |
| Kernel, activation, skip | Anisotropic, LeakyReLU, concat theo mặc định VNet | Ghi rõ cùng giá trị |

**Giữ nguyên ở hai mức nhãn**

- Fold 0, bhsd-fold0-optimal, seed 1337, AMP, InstanceNorm3d, không dropout, residual hoặc deep supervision. Patch 32×256×256, 64 batch/epoch theo cấu hình, batch 8 gồm 4L + 4U. Hai GPU chia mỗi GPU 2L + 2U. Không lật Z, foreground_prob 0,5.
- SGD Nesterov, LR 0,01, momentum 0,99, weight decay 0,00003, clip norm 12, poly 0,9 trên 15.000 bước.
- EMA cosine 0,999. Hybrid consistency 0,1, tăng trong 2.500 bước, giảm từ 11.000 xuống 0,025 ở 15.000. Trọng số nền 0,05, ngưỡng 0. Teacher nhận ảnh sạch sau augmentation chung. Student thêm noise std 0,02 và thay đổi cường độ ±5%.
- Validation EMA mỗi 500 bước, lưu mỗi 1.000, preprocessed, Gaussian, AMP, step 0,5, TTA tắt. Dự án BHSD_MeanTeacher. Dùng ID và commit để phân biệt phiên bản. Preset default của notebook MT trỏ sang nnU-Net multiclass 12k.

## 3. Các phương pháp còn lại

Các giá trị là best DSC lịch sử, chỉ dùng để nhận diện run. Không xếp hạng chéo những cấu hình này. Wave 1–2 binary dùng V-Net 5+ nf16, Dice từng mẫu và khởi tạo mới cho cả 8L lẫn 31L.

| Nhóm | W&B cũ | Điều cần kiểm tra ở v2 |
|---|---|---|
| SupOnly | Hai run Plain ở mục 1, Batch Dice bật | Wave 1, batch 4L, validation net. Đối chiếu fingerprint và nhãn trước khi tính chênh lệch |
| CPS | qge411lq 50,80 ở 192², d2aetgi5 49,65 ở 256², cùng 8L | Hai mạng, patch 256², validation net thứ nhất. Đo VRAM với backbone mới |
| UA-MT | skifv276 45,18 và sqnhj1ov 43,38 ở 8L | Dropout 0,5, T=8, EMA 0,99, validation ema_net |
| BCP | 6sc8wkq6 43,27 và fbahlb6i 44,17 ở 8L | 3.000 pretrain + 12.000 self-train, kiểm tra chuyển pha, lấy EMA self-train |
| LeFeD | x36t5i6a, ifvx447r, s0dpayyy chỉ 5k, 3uvpmdaz dừng ở 190 | Wave 3, dual decoder, vẫn batch_dice=true, cần đủ 15k |
| SWDL | txon996g 43,89 ở 8L 192², o3zjydi2 51,06 ở 31L 256² | Wave 3, dual decoder, 256², momentum 0,9 → 0,99, tắt Batch Dice, đo VRAM |

## 4. Mean Teacher multiclass

| Run | Cấu hình | Kết quả hoặc mục tiêu |
|---|---|---|
| [5i9jspgj][mc1] | nnU-Net 6 tầng, BatchNorm, DS, batch 2L+4U, Dice consistency 0,2, rampup 2.000 | Hoàn thành 12k, best mDice 45,12 |
| [9tvq8qld][mc2] | nnU-Net 7 tầng, BatchNorm, DS, batch 2L+2U, hybrid 0,05, rampup 8.000 | Crashed ở 16.250/30.000, best mDice 46,26 |
| [W2-01](../../configs/experiments/bhsd_mt_vnet5_plus_mc_fold0.yaml) | V-Net 5+ nf24, 24.086.814 tham số, InstanceNorm, DS tắt, 4L+4U, hybrid 0,1, rampup 2.500 | 15k, macro_positive_dice, dự án BHSD_Multiclass_SSL |

Hai run cũ dùng bhsd-fold0 và patch 32×192². Preset mc_vnet5_plus dùng bhsd-fold0-optimal, 32×256², 5 subtype + nền, batch_dice=true và deterministic=false. Không so trực tiếp best mDice cũ với macro_positive_dice mới. Với cả W2-01 và W2-02, max_samples=2.200 là trần. Dataloader lấy min với độ dài tập train. Chỉ khi có 2.132 ca thực dùng mới đúng 154L + 1.978U. Kiểm tra 154 ca đầu là có nhãn vì sampling=first.

## 5. Phạm vi kiểm tra và thứ tự chạy

- HEAD trùng origin/main tại thời điểm kiểm tra. Cả 16 build_cmd pending thành công, gồm 14 binary và 2 multiclass. CLI liệt kê 8 tài khoản, acc2 dựa vào môi trường hoặc cấu hình toàn cục. Chưa xác minh quota, quyền dataset và khả năng cấp 2 T4.
- 31 test ở test_binary_benchmark, test_kaggle_resume, test_phase1_contracts và test_batching đạt. 54 test mở rộng đạt, gồm 53 test ở lượt đầu và một test W&B offline được bật chạy riêng. SimpleITK và h5py cài vào thư mục tạm.
- Kiểm tra độc lập từng cấu hình MT 8L, 31L và multiclass với batch giả 8 ảnh 16×32×32 trên CPU. Forward, backward, bước optimizer và cập nhật EMA thành công, loss và gradient hữu hạn. Bỏ qua dataloader và logging trong phép thử này. Driver cục bộ không tương thích CUDA của PyTorch.
- Chạy SupOnly 8L và 31L trước. Sau đó MT, CPS, UA-MT, BCP theo hai mức nhãn. Đo bộ nhớ và thời gian trên Kaggle với patch thật, đặc biệt CPS và SWDL. Ghi nhận cả best và final, chi phí GPU, P/R cùng bước và chênh lệch so với SupOnly cùng mức nhãn. Khi cần so cùng nguồn trọng số, đánh giá thêm student theo giao thức. LeFeD và SWDL báo cáo riêng.

[mt8]: https://wandb.ai/thanhnguyen2005243-ho-chi-minh-city-university-of-technology/BHSD_MeanTeacher/runs/yzdw5mfg
[mt31]: https://wandb.ai/thanhnguyen2005243-ho-chi-minh-city-university-of-technology/BHSD_MeanTeacher/runs/q9k5ig5e
[mc1]: https://wandb.ai/thanhnguyen2005243-ho-chi-minh-city-university-of-technology/BHSD_MeanTeacher/runs/5i9jspgj
[mc2]: https://wandb.ai/thanhnguyen2005243-ho-chi-minh-city-university-of-technology/BHSD_MeanTeacher/runs/9tvq8qld
