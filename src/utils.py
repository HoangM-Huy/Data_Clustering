"""Nap, tai tu dong, tien xu ly du lieu, tinh do lech va ghi log W&B."""
from __future__ import annotations

import hashlib
import os
import random
import sys
import urllib.request
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat
from sklearn.datasets import (
    fetch_olivetti_faces,
    fetch_openml,
    load_digits,
    load_wine,
)

try:
    import wandb
except ImportError:  # cho phep chay notebook khi chua cai wandb
    wandb = None


def set_seed(seed: int = 0) -> None:
    """Co dinh hat giong ngau nhien cho Python va NumPy de tai lap ket qua.

    Args:
        seed (int): Gia tri hat giong.
    """
    random.seed(seed)
    np.random.seed(seed)


def _sha256_file(path: str) -> str:
    """Tinh ma bam SHA-256 cua mot tap tin."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_wandb(env_path: str | Path = ".env") -> bool:
    """Nap WANDB_API_KEY tu file .env (hoac Colab Secrets) va dang nhap Weights & Biases.

    Args:
        env_path (str | Path): Duong dan toi file .env chua bien WANDB_API_KEY.

    Returns:
        bool: True neu dang nhap W&B thanh cong, False neu chuyen sang che do disabled.
    """
    if wandb is None:
        return False
    env_file = Path(env_path)
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)

    api_key = os.environ.get("WANDB_API_KEY", "").strip()

    if not api_key and "google.colab" in sys.modules:
        try:
            from google.colab import userdata
            api_key = (userdata.get("WANDB_API_KEY") or "").strip()
        except Exception:
            api_key = ""

    if api_key:
        os.environ["WANDB_API_KEY"] = api_key
        wandb.login(key=api_key, relogin=True)
        return True

    os.environ["WANDB_MODE"] = "disabled"
    return False


def ensure_file(path: str, url: str | None = None, expected_sha256: str | None = None) -> str:
    """Dam bao tap tin ton tai cuc bo; tu dong tai neu thieu va kiem tra SHA-256 neu co.

    Args:
        path (str): Duong dan luu tap tin cuc bo.
        url (str | None): Duong dan tai ve neu tap tin chua ton tai.
        expected_sha256 (str | None): Ma SHA-256 ky vong de doi chieu toan ven.

    Returns:
        str: Duong dan hop le toi tap tin.
    """
    if not os.path.exists(path):
        if not url:
            raise FileNotFoundError(
                f"Khong tim thay '{path}' va khong co URL de tai tu dong."
            )
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, path)

    if expected_sha256 is not None:
        actual = _sha256_file(path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 khong khop cho '{path}': {actual} != {expected_sha256}"
            )
    return path


def load_yaleb(
    path: str = "data/YaleBCrop025.mat",
    url: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Doc du lieu Extended Yale B (YaleBCrop025.mat), bien Y kich thuoc (2016, 64, 38).

    Args:
        path (str): Duong dan toi file .mat.
        url (str | None): URL du phong (vi du Hugging Face/Kaggle) de tu dong tai tren Colab.
        expected_sha256 (str | None): Ma bam SHA-256 kiem tra tinh toan ven file.

    Returns:
        tuple[np.ndarray, np.ndarray]: Ma tran dac trung X (2016, 2432) va nhan y (2432,).
    """
    ensure_file(path, url=url, expected_sha256=expected_sha256)
    Y = loadmat(path)["Y"].astype(np.float64)
    assert Y.shape == (2016, 64, 38), f"Kich thuoc khong dung: {Y.shape}"
    X = np.concatenate([Y[:, :, i] for i in range(38)], axis=1)
    y = np.repeat(np.arange(38), 64)
    return X, y


def load_orl(
    data_home: str = "data", size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Nap tap khuon mat ORL / AT&T (40 nguoi x 10 anh) tu scikit-learn va thu nho anh.

    scikit-learn cung cap anh 64x64; bai bao dung anh 32x32. Anh duoc thu nho bang trung binh
    khoi (average pooling) khi size la uoc cua 64.

    Args:
        data_home (str): Thu muc luu cache du lieu.
        size (int): Canh anh sau khi thu nho (64 de giu nguyen, 32 de khop bai bao).

    Returns:
        tuple[np.ndarray, np.ndarray]: Ma tran X (size*size, 400) va nhan y (400,).
    """
    dataset = fetch_olivetti_faces(data_home=data_home, shuffle=False, download_if_missing=True)
    imgs = dataset.images.astype(np.float64)  # (400, 64, 64)
    if size != imgs.shape[1]:
        f = imgs.shape[1] // size
        if imgs.shape[1] % size != 0:
            raise ValueError(f"size={size} khong chia het {imgs.shape[1]}.")
        imgs = imgs.reshape(len(imgs), size, f, size, f).mean(axis=(2, 4))
    X = imgs.reshape(len(imgs), -1).T
    return X, dataset.target.astype(int)


def load_openml_subset(
    dataset_name: str = "mnist_784",
    n_per_class: int = 100,
    classes: list[int] | None = None,
    seed: int = 0,
    data_home: str = "data",
) -> tuple[np.ndarray, np.ndarray]:
    """Tai tap anh OpenML (mnist_784 hoac Fashion-MNIST) va lay mau can bang theo lop.

    Args:
        dataset_name (str): Ten tap OpenML ('mnist_784' hoac 'Fashion-MNIST').
        n_per_class (int): So mau lay ngau nhien moi lop.
        classes (list[int] | None): Danh sach nhan lop can giu; None se lay toan bo.
        seed (int): Hat giong lay mau.
        data_home (str): Thu muc luu cache du lieu.

    Returns:
        tuple[np.ndarray, np.ndarray]: Ma tran X (784, N) da chia 255 va nhan y (N,).
    """
    raw = fetch_openml(
        dataset_name, version=1, as_frame=False, data_home=data_home, parser="auto"
    )
    X_all = raw.data.astype(np.float64)
    if X_all.max() > 1.0:
        X_all /= 255.0
    y_all = raw.target.astype(int)

    selected_classes = sorted(np.unique(y_all)) if classes is None else classes
    rng = np.random.default_rng(seed)
    indices = []
    for c in selected_classes:
        cls_idx = np.where(y_all == c)[0]
        chosen = rng.choice(cls_idx, size=min(n_per_class, len(cls_idx)), replace=False)
        indices.append(chosen)
    idx = np.concatenate(indices)
    return X_all[idx].T, y_all[idx]


def load_tabular_dataset(name: str = "digits") -> tuple[np.ndarray, np.ndarray]:
    """Nap tap du lieu nho tich hop san trong scikit-learn cho thu nghiem du lieu moi.

    Args:
        name (str): Ten tap du lieu ('digits' hoac 'wine').

    Returns:
        tuple[np.ndarray, np.ndarray]: Ma tran dac trung X (D, N) va nhan y (N,).
    """
    loaders = {"digits": load_digits, "wine": load_wine}
    if name not in loaders:
        raise ValueError(f"Chi ho tro {list(loaders.keys())}, nhan duoc '{name}'.")
    ds = loaders[name](return_X_y=False)
    return ds.data.T.astype(np.float64), ds.target.astype(int)


def sample_subjects(
    X: np.ndarray, y: np.ndarray, n_subjects: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Lay ngau nhien n_subjects lop tu tap du lieu.

    Args:
        X (np.ndarray): Ma tran du lieu (D, N).
        y (np.ndarray): Mang nhan (N,).
        n_subjects (int): So lop can chon.
        seed (int): Hat giong ngau nhien.

    Returns:
        tuple[np.ndarray, np.ndarray]: Ma tran con X_sub va nhan y_sub da danh lai tu 0.
    """
    rng = np.random.default_rng(seed)
    chosen_cls = rng.choice(np.unique(y), size=n_subjects, replace=False)
    return subset_by_labels(X, y, chosen_cls)


def subset_by_labels(
    X: np.ndarray, y: np.ndarray, labels: tuple[int, ...] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lay cac mau thuoc tap lop cho truoc, danh lai nhan tu 0.

    Args:
        X (np.ndarray): Ma tran du lieu (D, N).
        y (np.ndarray): Mang nhan (N,).
        labels (Sequence[int]): Cac lop can giu.

    Returns:
        tuple[np.ndarray, np.ndarray]: Ma tran con X_sub (D, M) va nhan y_sub (M,) tu 0.
    """
    mask = np.isin(y, np.asarray(labels))
    _, y_remapped = np.unique(y[mask], return_inverse=True)
    return X[:, mask], y_remapped


def yaleb_subsets(n: int) -> list[tuple[int, ...]]:
    """Liet ke moi tap con n nguoi theo giao thuc SSC cho Extended Yale B.

    38 nguoi chia thanh 4 nhom lien tiep (1-10, 11-20, 21-30, 31-38); moi tap con la mot to hop
    n nguoi nam trong cung mot nhom. So tap con: n=2: 163, n=3: 416, n=5: 812, n=8: 136, n=10: 3.

    Args:
        n (int): So nguoi trong moi tap con.

    Returns:
        list[tuple[int, ...]]: Danh sach cac tap chi so nguoi (tu 0).
    """
    groups = [range(0, 10), range(10, 20), range(20, 30), range(30, 38)]
    return [c for g in groups for c in combinations(g, n)]


def preprocess(
    X: np.ndarray,
    dim: int | None = None,
    center: bool = False,
    normalize: bool = True,
) -> np.ndarray:
    """Giam chieu bang SVD (mac dinh khong tru trung binh) va chuan hoa cot theo L2.

    Args:
        X (np.ndarray): Ma tran du lieu kich thuoc (D, N), moi cot la mot mau.
        dim (int | None): So chieu giu lai sau SVD. Bo qua neu None hoac >= D.
        center (bool): Neu True, tru trung binh theo tung hang truoc SVD.
        normalize (bool): Neu True, chuan hoa moi cot ve chuan L2 bang 1.

    Returns:
        np.ndarray: Ma tran du lieu sau tien xu ly kich thuoc (d, N).
    """
    P = np.asarray(X, dtype=np.float64).copy()
    if center:
        P = P - P.mean(axis=1, keepdims=True)
    if dim is not None and dim < P.shape[0]:
        U, _, _ = np.linalg.svd(P, full_matrices=False)
        P = U[:, :dim].T @ P
    if normalize:
        P = P / (np.linalg.norm(P, axis=0, keepdims=True) + 1e-12)
    return P


def relative_deviation(ours: float, paper: float) -> float:
    """Tinh do lech tuong doi (%) giua ket qua cua nhom va so lieu bai bao.

    Args:
        ours (float): Gia tri nhom do duoc.
        paper (float): Gia tri bao cao trong bai bao goc.

    Returns:
        float: Do lech tuong doi tinh theo phan tram (%).
    """
    if paper == 0:
        return float("inf") if ours != 0 else 0.0
    return float((ours - paper) / abs(paper) * 100.0)


def log_wandb_run(
    project: str,
    run_name: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    group: str | None = None,
) -> str:
    """Ghi mot luot chay thuc nghiem len Weights & Biases va dong run an toan.

    Args:
        project (str): Ten project public tren wandb.ai.
        run_name (str): Ten dinh danh cua run (khop voi bang anh xa trong README).
        config (dict[str, Any]): Cau hinh sieu tham so, tap du lieu, seed, tien xu ly.
        metrics (dict[str, Any]): Cac do do ket qua (acc, error, nmi, ari, runtime...).
        group (str | None): Ten nhom run (vi du 'main_yaleb', 'ablation', 'new_dataset').

    Returns:
        str: URL cong khai cua run, hoac chuoi rong neu W&B khong kha dung.
    """
    if wandb is None:
        return ""
    run = wandb.init(project=project, name=run_name, config=config, group=group, reinit=True)
    try:
        run.log(metrics)
        url = run.url or ""
    finally:
        run.finish()
    return url