# Đánh giá V-Net 5+ cho benchmark SSL nhị phân BHSD

Ngày 13/12/2026 · Repo `5f7306a` · [Dữ liệu W&B và liên kết 21 run](fkhmrszp-wandb.csv) · [Giao thức](../guides/benchmark-protocol.md) · [Manifest](../agent/official_runs_manifest.json)

**Khuyến nghị chọn V-Net 5+ nf16 của `fkhmrszp` làm kiến trúc chuẩn cho nhánh nhị phân. Chưa nên công bố bảng so sánh SSL cùng backbone dựa trên các run hiện có.** Ưu tiên tạo đối chứng ít nhãn cùng cấu hình trước khi mở rộng số phương pháp. Chỉ kế thừa kiến trúc và công thức huấn luyện. Khởi tạo mới cho mỗi run vì checkpoint 154L đã học cả các nhãn mà thí nghiệm SSL cần giấu.

## 1. Dữ liệu và giới hạn bằng chứng

Đọc config, model_spec, resolved, commit và summary từ W&B. Với 11 run FSL 154L trong CSV, lấy đủ 30 mốc validation mỗi run, kiểm tra max trùng best_mDice. Best là DSC trung bình theo ca trên 38 ca validation. Final là mốc 15k. TB5 là trung bình 5 mốc cuối (13k–15k), dùng mô tả độ duy trì kết quả. P/R là precision và recall micro tại cùng mốc best. Đơn vị %. Ô trống trong CSV là trường không ghi trực tiếp hoặc không trích xuất. Các trường hậu tố logged phản ánh config gốc, để trống không mặc định có nghĩa false.

| Run 154L | Khác biệt chính | Best @ bước | Final | TB5 | P / R |
|---|---|---:|---:|---:|---:|
| fkhmrszp | 5+ nf16 concat | **61,28 @ 13k** | 59,52 | 59,25 | 74,37 / 68,10 |
| b6ddcq54 | 5 Plain nf16 | 58,51 @ 13k | 57,81 | 57,38 | 70,54 / 68,04 |
| d3z1xavi | 5+ DS, Batch Dice, lật Z | 57,29 @ 15k | 57,29 | 56,23 | 65,18 / 71,25 |
| ny5odbhs | 5+ nf24 | 60,95 @ 14,5k | 60,70 | 60,39 | 73,80 / 70,05 |
| 2ujla91l | 5+ residual và dropout 0,2 | 60,08 @ 7,5k | 59,61 | 59,84 | 73,65 / 67,59 |
| 8735s926 | 5+ pipeline pre-crop, deterministic=false | 57,68 @ 7,5k | 57,40 | 56,18 | 73,35 / 67,19 |
| tax6t8n8 | 5+ skip add, pipeline pre-crop, deterministic=true | 59,93 @ 12k | 56,46 | 55,01 | 74,47 / 66,73 |
| x3kjf1lh | nnU-Net 5 tầng nf24 | 61,46 @ 14k | 61,32 | 61,00 | 73,64 / 69,95 |
| kqp0f9ij | nnU-Net, warmup 500 | 61,20 @ 15k | 61,20 | 59,96 | 71,81 / 71,53 |
| mkeuv3tw | nnU-Net, Batch Dice, không DS | 59,43 @ 15k | 59,43 | 56,94 | 70,19 / 71,49 |
| jp4a9712 | nnU-Net, Batch Dice, có DS | 59,03 @ 15k | 59,03 | 57,33 | 69,50 / 71,12 |

### Cách diễn giải để khóa thiết kế

- **Giữ nf16.** So với nf24, số tham số giảm 55,5% (10,71 so với 24,09 triệu), thuận lợi khi phải nuôi hai mạng. Best cao hơn 0,33 điểm nhưng final thấp hơn 1,18 và TB5 thấp hơn 1,14 điểm. nf24 có recall cao hơn. Chọn nf16 vì chi phí và khả năng dùng chung, chưa đủ bằng chứng để gọi là chính xác hơn.
- **Giữ overlap, outer_convs=2, concat, không residual, không DS, không dropout mặc định, Dice từng mẫu và tắt mirror Z.** Đây là gói cấu hình tham chiếu. Chênh +2,77 điểm với Plain đi cùng thay đổi loss, augmentation và phiên bản code. Cặp cùng commit 455d977 với d3z1xavi chênh +3,98 điểm nhưng thay đổi cả DS, Batch Dice và mirror Z. Cặp nnU-Net có/không DS chỉ lệch 0,40 điểm best và đổi chiều ở TB5. Không tách tác dụng từng thành phần từ các so sánh này.
- **Không cần thêm residual kèm dropout, skip add hay warmup vào mặc định.** Residual và dropout thay đổi cùng lúc. Hai run e3eb28f khác cả skip lẫn deterministic. Warmup chỉ có bằng chứng gián tiếp trên nnU-Net. Chưa cần mở lưới tìm kiếm nếu mục tiêu là đo lợi ích của SSL.
- **Không chọn lại backbone theo từng method.** nnU-Net nhỉnh hơn 0,18 điểm best và 1,80 điểm final. Đây là đối chứng FSL mạnh. Dữ liệu chưa chứng minh V-Net tối ưu toàn cục hay hai mô hình tương đương thống kê.
- **Khóa cả commit.** 455d977 dùng xoay/lật, biến đổi hình học rồi RandomCrop. e3eb28f dùng RandomPaddedPreCrop rồi CenterCrop. b544f0d phục hồi thứ tự chính của 455d977. Cache, worker, biến đổi ảnh U và mã huấn luyện có thay đổi. Mức giảm 3,60 điểm ở 8735s926 chưa thể quy riêng cho crop. Run f2hjqelf trên b544f0d còn chạy khi lấy dữ liệu nên bị loại khỏi bảng. Tên run ghi plain nhưng model_spec đã bật overlap và hai conv ngoài.

## 2. Đối chiếu triển khai

Dùng load_config, model_spec_from_config và build_model_from_spec như đường dựng model của train.py. Đếm tham số trên CPU, so sánh tên và kích thước toàn bộ tensor state_dict với model_spec của fkhmrszp, kiểm tra riêng cờ dropout vì nó không làm đổi số tham số. Không thấy thay đổi mã V-Net giữa 455d977 và 5f7306a. Chưa xác minh VRAM, tốc độ hoặc hội tụ trên GPU của cấu hình mới.

Chuẩn nhị phân có 1 kênh vào, 2 lớp, 5 tầng, nf16, InstanceNorm3d, kernel bất đẳng hướng, LeakyReLU, skip concat. Dùng 0,5 CE + 0,5 Dice cho phần có giám sát cơ bản, SGD Nesterov 0,01, momentum 0,99, weight decay 0,00003, clip norm 12, Poly 0,9. Một số giá trị được suy từ mặc định code của commit gốc. Batch toàn cục 4L cho SupOnly, 4L+4U cho SSL một pha. Dùng bhsd-fold0-optimal, Fold 0, lưới theo giao thức 2,715 × 0,488 × 0,488 mm, seed 1337, deterministic=true, AMP, nnunet mở rộng, p_fg=0,5, tắt mirror Z, 15.000 bước. Validation mỗi 500 bước trên lưới tiền xử lý, step 0,5, Gaussian, AMP, không TTA.

| Preset hiện tại | Tham số mỗi mạng | Đánh giá và hành động |
|---|---:|---|
| MT | 10.707.154 | Khớp, patch 32×256². Báo cáo là biến thể hybrid, perturb student, EMA cosine 0,999, consistency 0,1, ramp 2.500 và giảm từ 11k. |
| UA-MT | 10.707.154 | Khớp kích thước, bật Dropout3d p=0,5 cho MC T=8. EMA 0,99. Giữ ngoại lệ và công bố. Nếu muốn quy lợi ích cho uncertainty, bổ sung MT cùng dropout, EMA, nhiễu và lịch loss. |
| CPS | 10.707.154 × 2 | Hai mạng học độc lập, hai optimizer, trọng số CPS 1,5. Đổi patch 192 sang 256 để vào bảng chính. Nếu thiếu VRAM, dùng bảng 192 với SupOnly 192 riêng. |
| BCP | 10.707.154 | Patch 256. Giữ 3k copy-paste có nhãn + 12k self-training, mask 2/3, trọng số U 0,5. Kiểm tra log nạp checkpoint giai đoạn 1. Poly theo pha khi không ép lr_max_iteration. Báo cáo quy tắc lấy best giai đoạn 1 và best giai đoạn 2. |
| SWDL | 12.345.502 | swdl_net, hai decoder, patch 192, momentum 0,9, dropout. Tách bảng hệ thống hoặc bổ sung đối chứng kiến trúc riêng. |
| LeFeD | 13.287.326 | lefed_net, hai decoder, patch 256, Batch Dice bật, DS, dropout 0,15, deterministic=false. Tách bảng hệ thống, công bố feedback và loss phụ. |
| SupOnly vnet5_plain | 9.911.442 | YAML hiện tại mặc định 9.500 bước, Batch Dice bật sau merge. Cần preset SupOnly 5+ nf16 riêng. Không dùng preset này nguyên trạng cho đối chứng mới. |

MT và UA-MT đánh giá EMA, BCP đánh giá EMA ở pha self, CPS dùng mạng thứ nhất. Nếu giữ nguồn trọng số theo thuật toán thì kết luận ở mức toàn phương pháp. Để so sánh nghiêm ngặt cùng nguồn theo giao thức, báo cáo thêm student/net1 cùng quy tắc chọn checkpoint, hoặc bổ sung đối chứng EMA tương ứng. Không lấy max giữa student, teacher và ensemble sau khi xem validation.

## 3. Các run SSL lịch sử

| Nhãn | Run | Patch ngang | Best (%) | Chênh với SupOnly cũ (điểm) |
|---|---|---:|---:|---:|
| 8L | SupOnly xlgxzpzw | 256 | 48,58 | — |
| 8L | MT yzdw5mfg | 256 | 43,51 | −5,06 |
| 8L | UA-MT skifv276 | 256 | 45,18 | −3,40 |
| 8L | CPS qge411lq | 192 | 50,80 | +2,22 |
| 8L | CPS d2aetgi5 | 256 | 49,65 | +1,07 |
| 8L | BCP 6sc8wkq6 | 256 | 43,27 | −5,31 |
| 8L | SWDL txon996g | 192 | 43,89 | −4,69 |
| 31L | SupOnly 0tce9gg3 | 256 | 55,59 | — |
| 31L | MT q9k5ig5e | 256 | 53,78 | −1,81 |
| 31L | SWDL o3zjydi2 | 256 | 51,06 | −4,54 |

Chênh lệch tính trước khi làm tròn. Dùng best_mDice theo summary, riêng SWDL cần kiểm tra thêm chuỗi resume nếu đưa vào bảng chính vì val/mDice.max lệch best_mDice. Chọn run lịch sử theo tracker và bổ sung CPS 256, MT 31L từ W&B. Các run cùng cấu hình lặp lại cần truy vết để phân biệt resume với thử nghiệm độc lập trước khi tổng hợp.

Tất cả 21 run có cùng fingerprint train/val. Các nhóm ít nhãn khớp chính xác labeled_indices theo ngân sách, 8L là tập con của 31L. SupOnly cũ dùng mirror Z theo mặc định commit 0388211. MT, UA-MT, CPS, BCP cũ dùng V-Net Plain, Batch Dice bật, deterministic=false và pipeline khác SupOnly. Từ c7201a2, cấu hình đã đổi. Không trộn kết quả hai thế hệ. CPS 256 đáng ưu tiên xác nhận vì vẫn nhỉnh hơn SupOnly cũ dù dùng cùng patch. Chênh 1,15 điểm giữa hai CPS không đủ để chọn patch 192. Cửa sổ 192 chỉ có 56,25% số voxel của 256 và thay đổi cả ngữ cảnh inference.

## 4. Thứ tự triển khai và báo cáo

1. Khóa tên phiên bản, commit, config sau override và danh sách ID. Mã chọn stratified đọc mask toàn bộ pool để cân bằng thể tích và lớp trước khi ẩn nhãn U. Đây là mô phỏng ít nhãn có phân tầng hồi cứu. Không suy rộng thành chọn ngẫu nhiên 8 ca khi chưa biết nhãn của 146 ca còn lại. Dùng cùng danh sách cố định và kiểm tra nhãn U được ẩn trước crop.
2. Tạo hai đối chứng mới SupOnly 5+ 8L và 31L, mỗi run chỉ học phần có nhãn, 4L/bước. Giữ nguyên L1–L5 và S4 lịch sử. Kiểm tra trước trên 8L với MT và CPS 256, sau đó UA-MT và BCP, lặp ma trận ở 31L. Nếu tài nguyên hạn chế, hoàn tất cùng một tập phương pháp ở cả hai mức nhãn. Không chọn thêm phương pháp ở 31L chỉ vì nó thắng ở 8L.
3. Metric chính là chênh DSC theo ca so với SupOnly tương ứng. Cùng mốc validation, cùng quy tắc best, báo thêm final, P/R micro và chi phí GPU, VRAM, số mạng, số optimizer updates. 15k vòng lặp không bảo đảm cùng FLOPs. Ghi rõ quy ước ca rỗng. Cả 38 ca đều dương tính nhị phân nên không ước lượng được khả năng tránh báo giả trên ca hoàn toàn âm tính.
4. Fold 0 có test.list trùng val.list theo giao thức. Gọi đây là validation benchmark. Khi có dự đoán từng ca, bootstrap ghép cặp 38 ca để mô tả bất định theo ca, độc lập với bất định do seed và tập nhãn. Không dùng 30 checkpoint làm 30 lần lặp độc lập. Nếu mở rộng ngoài giao thức khóa, đăng ký riêng nhiều seed, nhiều tập nhãn hoặc fold mới. Không khẳng định ý nghĩa thống kê chỉ từ best của một seed.
5. Tách đa lớp. Preset mc_vnet5_plus hiện dùng nf24, Batch Dice bật. W&B BHSD_Supervised_Multiclass cho macro-positive DSC cao nhất 45,41% ở y8zmcp58 (theo mẫu) và 40,10% ở t9r692oe (theo batch). Nếu giữ Batch Dice, dùng đúng t9r692oe để đối chiếu. Nếu khóa theo mẫu, đổi đồng bộ cả MT và BCP rồi kiểm tra lại pipeline và tiêu chí chọn checkpoint. Không suy diễn kết quả nhị phân sang đa lớp.
6. Đồng bộ tài liệu trước khi xuất bảng. Manifest ghi S4 cho fkhmrszp, phụ lục hiện ghi S2 và nf24. Tracker có mục CPS 256 chưa đánh dấu và MT 31L còn chờ dù W&B đã có run lịch sử. Kiểm tra trước khi cấp ID mới. Không ghi đè trạng thái thí nghiệm cũ bằng cấu hình mới.

Đã chạy 37 kiểm thử thuộc test_kaggle_resume, test_phase1_contracts, test_batching và test_nnunet_alignment trên CPU, tất cả qua sau khi bổ sung SimpleITK trong thư mục tạm. Đánh giá này không sửa code, cấu hình, tracker hay luận văn và không gửi job.
