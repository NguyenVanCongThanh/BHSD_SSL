# DyCON-BHSD trên Fold 0

Bản điều chỉnh cho phân đoạn xuất huyết nhị phân dựa trên [Assefa et al., CVPR 2025, công thức 1–7](https://openaccess.thecvf.com/content/CVPR2025/papers/Assefa_DyCON_Dynamic_Uncertainty-aware_Consistency_and_Contrastive_Learning_for_Semi-supervised_Medical_CVPR_2025_paper.pdf). Khi báo cáo kết quả, ghi tên **DyCON-BHSD (EMA pseudo-labels)** và nêu các khác biệt dưới đây. Preset này chưa thuộc danh sách chạy chính thức.

## Chạy

Dùng dữ liệu `bhsd-fold0-optimal` qua `MEDSSL_DATA_ROOT`. Mỗi lệnh dùng thư mục kết quả riêng.

```bash
PRESET=configs/experiments/bhsd_dycon_vnet5_fsl_aligned_fold0.yaml
torchrun --nproc_per_node=2 train.py --ddp --config "$PRESET" --labelnum 8 --exp dycon_fold0_8L
torchrun --nproc_per_node=2 train.py --ddp --config "$PRESET" --labelnum 31 --exp dycon_fold0_31L
```

Kaggle dùng notebook `dycon`, setting `fsl_aligned`, task `binary`, labelnum 8 hoặc 31. Notebook clone repo từ xa nên chỉ dùng sau khi thay đổi đã có trên nhánh được clone. Resume cần giữ world size và cấu hình nguồn.

## So sánh với Mean Teacher binary v2

- Cùng V-Net 5+ Overlap nf16, InstanceNorm3d, patch 32×256×256, augment nnU-Net, không mirror Z, foreground_prob 0.5, seed 1337 và AMP. Batch toàn cục gồm 4L + 4U, mỗi rank có 2L + 2U khi chạy DDP hai GPU.
- Dùng cùng split phân tầng trong 154 ca, 15.000 bước SGD poly, CE/Dice 0.5/0.5 trên L, perturbation student và validation EMA. Đối chiếu labeled indices, fingerprint và số cập nhật thành công trước khi tổng hợp.
- Mỗi mạng có 10.707.154 tham số phân đoạn và 263.680 tham số projection. Inference bỏ qua projection. Checkpoint lưu cả student lẫn EMA. Khi dùng evaluate.py với checkpoint, chọn `--task binary --model vnet` để khớp tên trong config. Model spec sẽ khôi phục đúng lớp DyCONVNet.

## Những điều chỉnh so với mã DyCON c2fe911

- Thay U-Net 3D bằng V-Net. Hai convolution 1×1×1 và InstanceNorm3d chiếu bottleneck thành embedding 256 chiều ngay trên lưới 8×16×16. Không phóng to lưới.
- Chỉ dùng U cho UnCL và FeCL. Hai script gốc tạo mask FeCL từ label_batch của U. Ở đây chỉ dùng xác suất EMA đã tách gradient. Mỗi ô lấy xác suất xuất huyết lớn nhất để giữ ổ nhỏ. Từ 0.8 trở lên là foreground, tối đa 0.2 là background, còn lại bỏ qua. Một voxel dự đoán sai với độ tin cậy cao có thể làm sai cả ô.
- Lấy ngẫu nhiên tối đa 512 ô mỗi lớp trong mỗi volume, không bù bằng lớp kia. Mỗi anchor cần ít nhất một positive khác chính nó và một negative. Volume thiếu cặp đóng góp 0 vào trung bình batch và vẫn giữ đường gradient đến projection cho DDP.
- FeCL dùng cosine scale theo nhiệt độ 0.6 trong logits, đưa cosine về [0,1] cho hai trọng số focal với gamma 2. Dùng entropy student chuẩn hóa tách gradient (T=1) cho positive và tối đa 8 hard negative từ teacher trong mẫu số. Không dùng auxiliary cross loss riêng của code gốc.
- UnCL dùng beta giảm theo iteration từ 5 đến 0.5. Tổng loss bằng supervised + 0.1 × sigmoid ramp-up 2.500 bước × (UnCL + FeCL). Không cộng thêm MSE riêng. Hai loss SSL chạy FP32 trong vùng AMP.
- Các giá trị khởi điểm ở [configs/methods/dycon.yaml](../../configs/methods/dycon.yaml) chưa được tối ưu trên BHSD. Dùng `--method.fecl_weight 0` hoặc `--method.uncl_weight 0` để tách từng thành phần.

## Kiểm tra

Chạy `OMP_NUM_THREADS=1 python3 -m unittest tests.test_dycon`. Trước khi chạy đủ ngân sách trên T4, đo peak VRAM và thời gian mỗi bước, theo dõi `train/fecl_skipped`, `train/fecl_valid_anchors`, `train/fecl_fg_fraction`, entropy và gradient hữu hạn. Các log FeCL là số liệu cục bộ trên rank 0. Nếu liên tục thiếu cặp sau ramp-up thì kiểm tra độ tin cậy và phân bố pseudo-label trước khi diễn giải DSC.
