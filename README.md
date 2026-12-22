# Netflix Prize Rating Prediction — Research Benchmark

Dự án nghiên cứu và so sánh có hệ thống **5 họ mô hình gợi ý (Rating Prediction: 1–5 sao, RMSE & MAE)** + **Ablation Study** + **Meta-Ensembling** trên trọn bộ dữ liệu **Netflix Prize (100,480,507 lượt đánh giá)**.

Thiết kế tối ưu cho quy trình: **Tiền xử lý & Smoke-test ở máy local (CPU) → Đóng gói `.zip` → Huấn luyện toàn bộ trên Kaggle GPU (T4 / P100)**.

## Danh sách mô hình
1. `bias_baseline`: Regularized Statistical Bias ($\hat{r}_{ui} = \mu + b_u + b_i$)
2. `biased_mf`: Classic Matrix Factorization / FunkSVD ($\mu + b_u + b_i + \mathbf{p}_u^\top \mathbf{q}_i$)
3. `timemf` / `svdpp` / `timesvdpp`: Ablation Study cho Temporal Dynamics & Implicit Feedback (Koren, KDD 2008/2009)
4. `deep_autorec`: Deep User-based SELU AutoEncoder + Masked MSE + Dense Re-feeding (NVIDIA, 2017)
5. `seq_transformer`: Causal Rating Transformer (SASRec-Rating với causal mask nghiêm ngặt)
6. `ensemble`: Meta-Blending trên tập `val` → đánh giá mù trên `probe` (Ridge, NNLS, LightGBM Meta-Blender)

## Quy trình chạy từng bước

### 1. Tiền xử lý và kiểm tra dữ liệu (Local CPU)
```bash
PYTHONPATH=. python3 -m src.data.preprocess
PYTHONPATH=. python3 -m src.data.verify_data
PYTHONPATH=. python3 -m src.data.verify_data --sample
```

### 2. Kiểm thử toàn bộ pipeline trên CPU local (Smoke Test)
```bash
PYTHONPATH=. python3 scripts/smoke_test_local.py
```

### 3. Đóng gói ZIP upload lên Kaggle
```bash
PYTHONPATH=. python3 scripts/package_for_kaggle.py --mode both
```
Lệnh trên tạo 2 gói trong `dist/`:
- `dist/netflix_rcm_full.zip`: Trọn bộ code + dữ liệu đã tiền xử lý (`data/processed/`). Upload 1 lần thành Private Kaggle Dataset.
- `dist/netflix_rcm_code.zip`: Chỉ chứa mã nguồn (< 100 KB), dùng khi cần cập nhật code/hyperparameter mà không cần upload lại dữ liệu.

### 4. Huấn luyện trên Kaggle GPU
1. Upload `dist/netflix_rcm_full.zip` thành Kaggle Dataset (ví dụ `netflix-rcm-bundle`).
2. Import `notebooks/kaggle_train_all.ipynb` vào Kaggle Notebook.
3. Chọn **Accelerator: GPU T4 x2 (hoặc P100)**, gắn dataset vừa upload rồi bấm **Run All**.
4. Tải về `/kaggle/working/netflix_research_reports.zip` chứa toàn bộ bảng kết quả Markdown/CSV và biểu đồ PNG 300 DPI.

## Giao thức đánh giá (chống leakage)
- `probe` (1,408,395 rating chính thức) được tách khỏi train ngay lúc parse, **không bao giờ** được dùng để fit, early stopping, chọn hyperparameter hay fit blender.
- `val` = k rating gần nhất của mỗi user trong phần còn lại (k = số rating probe của user đó). `verify_data` kiểm tra thứ tự thời gian **train ≤ val ≤ probe** cho từng user và không có cặp (user, movie) nào trùng giữa các split.
- Base model fit trên `train`, early stopping trên `val`. Dự đoán `val` luôn chỉ dùng history từ `train`.
- Khi chấm `probe`, các model dựa trên history (`svdpp`, `timesvdpp`, `deep_autorec`, `seq_transformer`) dùng history train ∪ val (`training.probe_context_with_val`). Cách này causal vì mọi rating val đều xảy ra trước probe.
- `--refit-full` (hoặc `training.refit_on_train_val: true`): sau khi chọn `best_epoch` trên val, fit lại từ đầu trên train ∪ val với đúng số epoch đó rồi chấm probe (giao thức BellKor). Thời gian train tăng khoảng 2 lần. Blender vẫn fit trên dự đoán val của model train-only.
- Với blender, số liệu `val_metrics` là in-sample (lạc quan). Ridge có thêm `val_cv_rmse` (5-fold OOF) là con số val trung thực.
