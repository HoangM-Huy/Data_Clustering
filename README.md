# SSRSC - Scaled Simplex Representation for Subspace Clustering

Project cài đặt và tái hiện phương pháp **SSRSC** cho bài toán subspace clustering. Mã nguồn gồm thuật toán ADMM giải biểu diễn hệ số $Z$, ma trận tương đồng $A$, phân cụm phổ và các thí nghiệm trên Extended Yale B, ORL, Fashion-MNIST và UCI Wine.

Phương pháp gốc dựa trên bài báo trong [`paper/Scaled Simplex Representation for Subspace Clustering.pdf`](paper/Scaled%20Simplex%20Representation%20for%20Subspace%20Clustering.pdf).

## Chỉ mục

1. [Thành viên](#thành-viên)
2. [Phân công](#phân-công)
3. [Cấu trúc project](#cấu-trúc-project)
4. [Hướng dẫn chạy](#hướng-dẫn-chạy)
5. [Ánh xạ Notebook - Google Colab - W&B](#ánh-xạ-notebook---google-colab---wb)
6. [Dữ liệu và kết quả](#dữ-liệu-và-kết-quả)

## Thành viên

| Thành viên | MSSV | GitHub | Vai trò chính |
|---|---|---|---|
| Hoàng Minh Huy | 24127278 | [HoangM-Huy](https://github.com/HoangM-Huy) | Mã nguồn lõi, ablation study |
| Lê Nguyễn Quốc Bảo | 24127329 | [QBBs24](https://github.com/QBBs24) | Notebook thực nghiệm, bổ sung tập dữ liệu mới |

## Phân công

| Nội dung | Thành viên phụ trách |
|---|---|
| Cài đặt simplex projection, ADMM SSRSC, phân cụm phổ và độ đo | Hoàng Minh Huy |
| Notebook `01_main_experiments.ipynb`: Extended Yale B và ORL | Lê Nguyễn Quốc Bảo |
| Notebook `02_ablation_study.ipynb`: s, đường chéo, $K$, tiền xử lý và Woodbury | Hoàng Minh Huy |
| Notebook `03_new_dataset.ipynb`: Fashion-MNIST và UCI Wine | Lê Nguyễn Quốc Bảo |
| Ghi log W&B, lưu bảng kết quả và hình biểu đồ | Cả hai thành viên |

## Cấu trúc project

```text
Data_Clustering/
├── src/
│   ├── model.py       # SSRSC, ADMM, simplex projection, clustering
│   ├── metrics.py     # ACC, NMI, ARI và các độ đo bổ sung
│   └── utils.py       # dữ liệu, tiền xử lý, seed, W&B
├── notebooks/
│   ├── 01_main_experiments.ipynb
│   ├── 02_ablation_study.ipynb
│   ├── 03_new_dataset.ipynb
│   └── wandb/
├── data/              # Yale B, ORL/OpenML và dữ liệu cache
├── results/           # CSV kết quả thí nghiệm
├── figures/           # PDF hình biểu đồ
├── wandb/             # Log W&B chạy offline/local
└── requirements.txt
```

## Hướng dẫn chạy

### Chạy local

Yêu cầu Python 3.10 trở lên.

```bash
git clone https://github.com/HoangM-Huy/Data_Clustering.git
cd Data_Clustering

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Mở notebook trong thư mục `notebooks/` theo thứ tự từ `01` đến `03`. Chạy lại toàn bộ bằng **Restart Kernel and Run All Cells**.

### Chạy trên Google Colab

1. Mở đúng link Colab trong bảng [ánh xạ Notebook - Google Colab - W&B](#ánh-xạ-notebook---google-colab---wb).
2. Cho Colab clone project về `/content/Data_Clustering`.
3. Các notebook đã tự:
   - cài dependency từ `requirements.txt`;
   - chuyển vào thư mục project;
   - tạo thư mục `data`, `figures` và `results`.
4. Kết quả được lưu trong project hoặc tải xuống lại sau khi chạy.

### Cấu hình W&B

Tạo khóa API tại W&B hoặc dùng Colab Secrets:

- `WANDB_API_KEY`: bắt buộc để ghi run;
- `WANDB_ENTITY`: tùy chọn;
- `WANDB_BASE_URL`: tùy chọn cho W&B server nội bộ.

Local có thể tạo file `.env` ở thư mục gốc:

```env
WANDB_API_KEY=your_api_key
WANDB_ENTITY=your_entity
# WANDB_BASE_URL=https://api.wandb.ai
```

Không commit khóa API. Các notebook mặc định dùng project W&B:

```text
ssrsc-subspace-clustering
```

## Ánh xạ Notebook - Google Colab - W&B

| Notebook | Google Colab | Thực nghiệm | W&B project | W&B group | Tên run/prefix |
|---|---|---|---|---|---|
| [`01_main_experiments.ipynb`](notebooks/01_main_experiments.ipynb) | [Colab 01](https://colab.research.google.com/drive/1xzJaHuOcy_pT1SvDUwrg9V0ufHUkLS70?usp=sharing) | SSRSC trên Extended Yale B và ORL | `ssrsc-subspace-clustering` | `main_yaleb`, `main_orl` | `yaleb_<cấu_hình>_<biến_thể>_n<N>`; `orl_s<S>_lam<L>_<biến_thể>` |
| [`02_ablation_study.ipynb`](notebooks/02_ablation_study.ipynb) | [Colab 02](https://colab.research.google.com/drive/1eVafDsWndQ6Ul-io2qrOVLXGWKwp2rGH?usp=sharing) | Ablation: $s$, đường chéo, $K$, tiền xử lý, Woodbury | `ssrsc-subspace-clustering` | `ablation_study` | `ab1a_s<S>_zd<0/1>`; `ab1b_lam<L>_K<K>_zd<0/1>`; `ab2_<cấu_hình>_zd<0/1>`; `ab3_woodbury_N<N>` |
| [`03_new_dataset.ipynb`](notebooks/03_new_dataset.ipynb) | [Colab 03](https://colab.research.google.com/drive/1o-Ly4bUdpKD6YKApK-5K-4VwU0FNoO_b?usp=sharing) | Fashion-MNIST và UCI Wine | `ssrsc-subspace-clustering` | `new_dataset` | `new_<dataset>_<cfg_id>` |

Ví dụ đối chiếu nhanh:

- Notebook 01: [`main_yaleb`](https://forge.coreweave.com/wandb/hmhuy2428-tr-ng-i-h-c-khoa-h-c-t-nhi-n-hqg-hcm/ssrsc-subspace-clustering) và `main_orl`
- Notebook 02: group `ablation_study`
- Notebook 03: group `new_dataset`

Log chạy local có thể được lưu trong thư mục `wandb/` và notebook `02` còn có bản sao log trong `notebooks/wandb/`.

## Dữ liệu và kết quả

- `data/YaleBCrop025.mat`: Extended Yale B.
- `data/olivetti_py3.pkz`: ORL/Olivetti.
- `data/openml/`: dữ liệu cache, gồm Fashion-MNIST.
- `results/`: bảng kết quả Fashion-MNIST và UCI Wine.
- `figures/`: hình ablation, hội tụ, Fashion-MNIST và Wine.

### Kiểm tra nhanh cài đặt

Chạy lệnh sau tại thư mục gốc để kiểm tra simplex projection, ADMM và công thức Woodbury:

```bash
python -c "import numpy as np; from src.model import ssr_admm, ssrsc; from src.utils import set_seed, preprocess; set_seed(0); X_list=[np.random.rand(50,3)@np.random.rand(3,30) for _ in range(3)]; X=preprocess(np.hstack(X_list), dim=None, normalize=True); C,Z,hist=ssr_admm(X,s=.5,lam=.5,rho=2,K=100,tol=1e-4); print('Min Z:',Z.min(),'Max column sum deviation:',np.max(np.abs(Z.sum(axis=0)-.5)),'Iterations:',len(hist))"
```
