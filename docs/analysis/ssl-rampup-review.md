# Rà soát ramp-up SSL trên BHSD Fold 0

**Ngày 13/12/2026 · Đang chờ phản biện.** Bản rà soát dựa trên commit `0104298` cùng các thay đổi cục bộ chưa commit trong `configs/` và `methods/uamt.py`. Khi đối chiếu trên máy khác, kiểm tra các giá trị dưới đây với nhánh đang review.

**Ưu tiên trước benchmark binary v2** là xác nhận mẫu số MSE của UA-MT và cấu hình thực tế sau khi gộp YAML. URPC là đề xuất thử nghiệm multiclass riêng, chưa có kết quả xác nhận và nằm ngoài danh sách binary trong [manifest](../agent/official_runs_manifest.json). Tài liệu này chưa thay đổi [giao thức benchmark](../guides/benchmark-protocol.md) hay trạng thái chạy.

## Bảng theo dõi

Người review cập nhật từng dòng và ghi lý do vào nhật ký cuối tài liệu. Có thể dùng các trạng thái *Chờ duyệt*, *Cần thêm dữ liệu*, *Đồng ý*, *Giữ nguyên* và *Đã kiểm chứng*.

| Mã | Việc cần quyết định | Ưu tiên | Trạng thái | Người phụ trách | PR, test hoặc run |
|---|---|---|---|---|---|
| A | Chuẩn hóa MSE trên từng phần tử hợp lệ của UA-MT | Cao | Chờ duyệt | — | — |
| B | So sánh trọng số và thời gian ramp-up URPC | Thực nghiệm | Chờ duyệt | — | — |
| C1 | Thống nhất giá trị mặc định, giữ khả năng tái hiện preset cũ | Cao | Chờ duyệt | — | — |
| C2 | Ghi cấu hình thực tế và mức đóng góp của loss SSL | Trung bình | Chờ duyệt | — | — |

## Cách đọc lịch huấn luyện

Trong [utils/ramps.py](../../utils/ramps.py), **R** là số bước để trọng số SSL đạt mức tối đa **λ**. Với R dương, hệ số tại bước t là `exp(-5 × (1 - clip(t/R, 0, 1))²)`. Với R bằng 0, dùng ngay toàn bộ λ. Ramp-down là giai đoạn giảm trọng số về cuối, giá trị `consistency_rampdown_start: 0` tắt giai đoạn này.

Ví dụ với R = 2.500 và λ = 0,1, trọng số thực tế ở bước 1.000 là 0,0165, ở bước 2.000 là 0,0819 và từ bước 2.500 là 0,1 nếu tắt ramp-down. Trọng số này nhân với loss SSL trước khi cộng vào loss có giám sát. Hai phương pháp có cùng λ vẫn có thể tạo ra gradient rất khác nhau.

## A. UA-MT đang chia đôi MSE sau khi mở rộng mask

**Điểm cần kiểm tra.** [UA-MT trong BHSD](../../methods/uamt.py#L135-L148) mở rộng mask từ một giá trị cho mỗi voxel thành một giá trị cho mỗi cặp voxel và lớp. Mẫu số sau đó nhân thêm 2. Trong mã tham chiếu binary, mask ở mẫu số vẫn chỉ đếm voxel nên tác giả nhân 2 để tính cả hai lớp.

**Ví dụ.** Teacher đủ tin cậy tại 3 voxel. Mỗi voxel có hai xác suất nền và xuất huyết. Tổng bình phương sai số trên 6 phần tử là 0,28. Voxel bị loại không đóng góp vào tổng hoặc mẫu số.

| Cách tính | Mẫu số | MSE | Đóng góp vào tổng loss khi λ = 0,1 |
|---|---:|---:|---:|
| UA-MT gốc, mask chưa mở rộng | 2 × 3 = 6 | 0,04667 | 0,004667 |
| BHSD hiện tại, mask đã mở rộng | 2 × 6 = 12 | 0,02333 | 0,002333 |
| Đề xuất, mask đã mở rộng | 6 | 0,04667 | 0,004667 |

**Đề xuất.** Giữ cách mở rộng mask, chia cho số phần tử hợp lệ đúng một lần. Cộng dồn ở FP32 để tránh tràn khi patch lớn và dùng mẫu số tối thiểu bằng 1 khi mask rỗng.

```python
mask_expanded = reliable_mask.expand_as(diff_sq)
numerator = (diff_sq * mask_expanded).sum(dtype=torch.float32)
denominator = mask_expanded.sum(dtype=torch.float32).clamp_min(1)
loss_consistency = numerator / denominator
```

Thay đổi này tăng gấp đôi thành phần consistency với cùng đầu vào và mask có phần tử hợp lệ. Giữ λ = 0,1 cho [binary](../../configs/experiments/bhsd_uamt_vnet5_fsl_aligned_fold0.yaml) để đối chiếu công thức gốc. [Multiclass](../../configs/experiments/bhsd_uamt_fold0.yaml) dùng λ = 1,0 nên cần đánh giá riêng. Với 6 lớp, chia cho 6N là phép mở rộng theo trung bình từng phần tử, trong đó N là số voxel hợp lệ.

**Giữ hai lịch độc lập.** Trọng số đạt tối đa ở bước 2.500. Ngưỡng entropy tăng trong 15.000 bước. Ở bước 2.500, ngưỡng mới khoảng 75,78% của ln(C), với C là số lớp. Lịch cũ đã đạt 100%, khiến gần như mọi voxel đi qua bộ lọc. Đo thêm `reliable_mask_ratio` để biết tỷ lệ thực tế.

**Tiêu chí kiểm chứng**

- [ ] Test ví dụ trên cho MSE xấp xỉ 0,04667. Thay đổi dự đoán ở voxel bị loại không làm đổi loss.
- [ ] Mask rỗng cho loss 0 và gradient hữu hạn. Mask đủ cho kết quả khớp `diff_sq.mean()` với 2 và 6 lớp.
- [ ] Kiểm tra riêng trọng số và ngưỡng entropy ở bước 2.500 và 15.000. Ghi lại λ, tỷ lệ mask và loss sau khi nhân trọng số.

Tham chiếu cục bộ tại `~/SSL_method/UA-MT`, commit `88ed29a`, file `code/train_LA_meanteacher_certainty.py` dòng 167–173 và hàm `softmax_mse_loss` trong `code/utils/losses.py`.

## B. URPC có đang buộc các dự đoán đồng thuận quá sớm?

[URPC](../../methods/urpc.py#L93-L121) so sánh dự đoán ở nhiều độ phân giải và giảm ảnh hưởng của vùng bất đồng. Ví dụ, cùng một voxel nằm trên tổn thương nhỏ có thể nhận xác suất 80%, 40%, 10% và 5% ở bốn đầu ra. Trung bình chỉ là 33,75%. Nếu đầu ra chi tiết nhận diện đúng, ép các đầu ra đồng thuận quá sớm có thể làm yếu tín hiệu này. Đây là giả thuyết cần đo trên dữ liệu, vì URPC còn điều chỉnh theo độ bất định.

Mã SSL4MIS dùng λ = 0,1 và `sigmoid_rampup(iter_num // 150, 400)` trên 60.000 bước. Quy đổi theo tỷ lệ sang ngân sách 15.000 bước cho R = 15.000. Lịch quy đổi liên tục chỉ xấp xỉ lịch bậc thang của tác giả.

| Phương án | λ | R (iter) | Trọng số ở bước 2.500 | Câu hỏi cần trả lời |
|---|---:|---:|---:|---|
| B0 · [Preset hiện tại](../../configs/experiments/bhsd_urpc_fold0.yaml) | 1,0 | 2.500 | 1,0000 | Mốc đối chứng hiện tại đạt kết quả nào? |
| B1 · Chỉ giảm λ | 0,1 | 2.500 | 0,1000 | Giảm λ có giúp cải thiện so với B0? |
| B2 · Đề xuất thử | 0,1 | 5.000 | 0,0287 | Tăng R có giúp cải thiện so với B1? |
| B3 · Theo tỷ lệ gốc | 0,1 | 15.000 | 0,0031 | Lịch dài hơn có lợi so với B2? |

**Cách ra quyết định.** So sánh B0 với B1, rồi B1 với B2 để tách tác động của từng tham số. Nếu chỉ chạy B0 và B2, chỉ kết luận về thay đổi kết hợp. B3 là đối chứng bổ sung. Giữ cùng fold, danh sách nhãn, backbone, patch, augmentation, ngân sách 15.000 bước, seed 1337 và cách chọn checkpoint theo giao thức.

- [ ] Ghi ID run, macro Positive DSC, Positive DSC và FPV từng lớp, đặc biệt IVH và SDH. Báo cáo cả checkpoint tốt nhất và cuối cùng.
- [ ] So sánh loss SSL đã nhân trọng số với loss có giám sát tại cùng mốc. Không suy ra tỷ lệ gradient chỉ từ λ.
- [ ] Ghi quyết định và bằng chứng trước khi đổi [YAML mặc định](../../configs/methods/urpc.yaml), YAML thí nghiệm và giá trị dự phòng Python.

Tham chiếu cục bộ tại `~/SSL_method/SSL4MIS`, commit `06df604`, file `code/train_uncertainty_rectified_pyramid_consistency_3D.py` dòng 39, 61–70, 179 và 203.

## C. Cùng tên phương pháp có thể nhận lịch khác nhau

### C1. Kiểm tra cấu hình sau khi gộp

[Trình đọc cấu hình](../../core/config_parser.py#L791-L801) áp dụng YAML thí nghiệm rồi đến tham số dòng lệnh. Khi trường còn thiếu, phương pháp có thể dùng giá trị dự phòng trong Python. Vì vậy, chỉ xem một file YAML chưa đủ để xác định lịch của một lần chạy.

| Nguồn | Giá trị thấy khi rà soát | Đề xuất |
|---|---|---|
| [MT mặc định](../../configs/methods/mean_teacher.yaml) và [MT binary v2](../../configs/experiments/bhsd_mt_vnet5_fsl_aligned_fold0.yaml) | Mặc định multiclass 12k, λ 0,05, R 4k, giảm từ 7.800. Binary v2 15k, λ 0,1, R 2.500, tắt giảm | Khai báo rõ từng preset theo task. Lưu cấu hình lịch sử trước khi đổi mặc định |
| [MT Python](../../methods/mean_teacher.py#L47-L69) | Thiếu mốc giảm có thể tự bật ở 65% ngân sách, tức bước 9.750 nếu chạy 15k | Đề xuất mặc định tắt. Test cả trường thiếu, 0 và mốc dương |
| [CPS multiclass](../../configs/experiments/bhsd_cps_fold0.yaml) và [CPS binary](../../configs/experiments/bhsd_cps_vnet5_fsl_aligned_fold0.yaml) | Multiclass 12k, binary chính thức 15k | Dùng 15k cho preset tham gia benchmark. Đánh dấu rõ preset lịch sử 12k |
| [CPS](../../methods/cps.py), [LeFeD](../../methods/lefed.py), [SWDL](../../methods/swdl.py), [URPC](../../methods/urpc.py), [FixMatch](../../methods/fixmatch.py) | Python còn R = 40 hoặc 4.000 khi thiếu YAML | Khai báo đơn vị iter rõ ràng. Đồng bộ R theo preset đã duyệt hoặc báo lỗi khi thiếu trường bắt buộc |

Ví dụ với [DataLoader](../../data/dataloader_factory.py#L493-L511), 40 epoch có thể là 2.560 bước khi mỗi epoch có 64 batch, hoặc 280 bước với 7 batch. Chuyển sang iter giúp lịch độc lập với số batch. Khi tái hiện cấu hình cũ, vẫn cần hỗ trợ `epoch` nếu khai báo rõ.

### C2. Bằng chứng cần lưu cho mỗi lần chạy

- [ ] Đối chiếu file trong manifest với cấu hình sau khi gộp và lệnh thực tế. Ghi task, số nhãn, ngân sách, λ, R, đơn vị, ramp-down và lịch uncertainty nếu có.
- [ ] Ghi trọng số, loss có giám sát, loss SSL thô và sau khi nhân trọng số. Với BCP, ghi riêng 3.000 bước pretrain và 12.000 bước self-training.
- [ ] Sau khi sửa code, thêm test cho các trường hợp trên và chạy bộ kiểm tra của repository từ thư mục gốc.

```bash
python3 -m unittest tests.test_kaggle_resume tests.test_phase1_contracts tests.test_batching
```

**Bằng chứng lịch sử.** Theo [CSV validation MT](mt-v2-history.csv) và [cấu hình W&B đã xuất](mt-v2-config.csv), MT 8L `yzdw5mfg` đạt 43,51% DSC ở bước 5.000 rồi còn 41,71% ở bước 11.000 khi bắt đầu ramp-down. MT 31L `q9k5ig5e` đạt đỉnh 53,78% ở bước 14.000. Hai run khác số nhãn và đều có ramp-down. Chưa thể kết luận tắt ramp-down sẽ cải thiện DSC. Xem [đối chiếu với v2](mt-v2-review.md) trước khi so sánh.

## Nhật ký phản biện

Thêm một dòng cho mỗi nhận xét. Khi đổi quyết định, giữ dòng cũ để người sau thấy bằng chứng nào đã làm thay đổi kết luận.

| Ngày | Người review | Mã | Nhận xét hoặc phản ví dụ | Bằng chứng, commit hoặc run ID | Quyết định và bước tiếp theo |
|---|---|---|---|---|---|
| — | — | — | — | — | — |
