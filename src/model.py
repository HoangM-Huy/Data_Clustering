"""SSRSC (Xu et al., arXiv:1807.09930), cai dat tu mo ta trong bai bao."""
import numpy as np
from sklearn.cluster import KMeans


def project_simplex(U: np.ndarray, s: float) -> np.ndarray:
    """Chieu tung cot cua ma tran U len scaled simplex {z >= 0, sum(z) = s} (Algorithm 1).

    Args:
        U (np.ndarray): Mang dau vao kich thuoc (N, M) hoac vector (N,).
        s (float): Tong muc tieu cua moi cot, bat buoc lon hon 0.

    Returns:
        np.ndarray: Mang da chieu cung kich thuoc voi U.
    """
    if s <= 0:
        raise ValueError(f"Tham so s phai lon hon 0, nhan duoc s={s}.")
    U = np.asarray(U, dtype=np.float64)
    was_1d = U.ndim == 1
    if was_1d:
        U = U[:, None]

    N, M = U.shape
    W = -np.sort(-U, axis=0)
    css = np.cumsum(W, axis=0)
    j = np.arange(1, N + 1)[:, None]
    alpha = np.sum(W + (s - css) / j > 0, axis=0)
    beta = (s - css[alpha - 1, np.arange(M)]) / alpha
    Z = np.maximum(U + beta, 0.0)
    return Z[:, 0] if was_1d else Z


def ssr_admm(
    X: np.ndarray,
    s: float = 0.5,
    lam: float = 0.005,
    rho: float = 0.5,
    K: int = 50,
    tol: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
    """Giai bai toan toi uu SSRSC (10) bang thuat toan ADMM (Algorithm 2).

    Args:
        X (np.ndarray): Ma tran du lieu kich thuoc (D, N), moi cot la mot mau.
        s (float): Tong he so tren moi cot cua scaled simplex (thuong nam trong (0, 1)).
        lam (float): Trong so dieu chuan L2 (lambda) cua ma tran he so.
        rho (float): Tham so phat (penalty) cua ham Lagrange tang cuong.
        K (int): So vong lap ADMM toi da.
        tol (float): Nguong sai so Frobenius de dung som.

    Returns:
        tuple[np.ndarray, np.ndarray, list[tuple[float, float, float]]]:
            - C (np.ndarray): Ma tran he so trung gian kich thuoc (N, N).
            - Z (np.ndarray): Ma tran he so thoa rang buoc simplex kich thuoc (N, N).
            - history (list): Danh sach (||C-Z||_F, ||C_k-C_{k-1}||_F, ||Z_k-Z_{k-1}||_F) qua tung buoc.
    """
    X = np.asarray(X, dtype=np.float64)
    D, N = X.shape
    G = X.T @ X
    if D < N:
        t = 2.0 / rho
        inv = t * np.eye(N) - (t**2) * (
            X.T @ np.linalg.solve(np.eye(D) + t * (X @ X.T), X)
        )
    else:
        inv = np.linalg.inv(G + (rho / 2.0) * np.eye(N))

    C = np.zeros((N, N), dtype=np.float64)
    Z = np.zeros((N, N), dtype=np.float64)
    Delta = np.zeros((N, N), dtype=np.float64)
    history: list[tuple[float, float, float]] = []

    for _ in range(K):
        C_new = inv @ (G + (rho / 2.0) * Z + Delta / 2.0)
        Z_new = project_simplex((rho / (2.0 * lam + rho)) * (C_new - Delta / rho), s)
        Delta = Delta + rho * (Z_new - C_new)
        err = (
            float(np.linalg.norm(C_new - Z_new)),
            float(np.linalg.norm(C_new - C)),
            float(np.linalg.norm(Z_new - Z)),
        )
        C, Z = C_new, Z_new
        history.append(err)
        if max(err) <= tol:
            break
    return C, Z, history


def spectral_clustering(A: np.ndarray, n_clusters: int, seed: int = 0) -> np.ndarray:
    """Phan cum pho chuan hoa (Ng-Jordan-Weiss) tren ma tran tuong dong A.

    Args:
        A (np.ndarray): Ma tran tuong dong doi xung, khong am kich thuoc (N, N).
        n_clusters (int): So cum muc tieu.
        seed (int): Hat giong ngau nhien co dinh cho KMeans.

    Returns:
        np.ndarray: Mang nhan cum du doan kich thuoc (N,).
    """
    A = np.asarray(A, dtype=np.float64)
    A = (A + A.T) / 2.0
    d = 1.0 / np.sqrt(np.maximum(A.sum(axis=1), 0.0) + 1e-12)
    M = d[:, None] * A * d[None, :]
    M = (M + M.T) / 2.0
    _, vecs = np.linalg.eigh(M)
    V = vecs[:, -n_clusters:]
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    return KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(V)


def ssrsc(
    X: np.ndarray,
    n_clusters: int,
    seed: int = 0,
    zero_diag: bool = False,
    return_details: bool = False,
    **params,
):
    """Chay quy trinh SSRSC day du (Algorithm 3): ADMM -> ma tran tuong dong -> Spectral Clustering.

    Args:
        X (np.ndarray): Ma tran du lieu kich thuoc (D, N), moi cot la mot mau.
        n_clusters (int): So cum can phan chia.
        seed (int): Hat giong ngau nhien cho buoc phan cum pho.
        zero_diag (bool): Neu True, dua duong cheo chinh cua A ve 0 (dung cho ablation study).
        return_details (bool): Neu True, tra them ma tran tuong dong A va lich su hoi tu.
        **params: Cac sieu tham so truyen cho ssr_admm (s, lam, rho, K, tol).

    Returns:
        np.ndarray | tuple: Nhan du doan (N,), hoac (labels, A, history) neu return_details=True.
    """
    _, Z, history = ssr_admm(X, **params)
    A = (Z + Z.T) / 2.0
    if zero_diag:
        np.fill_diagonal(A, 0.0)
    labels = spectral_clustering(A, n_clusters, seed=seed)
    if return_details:
        return labels, A, history
    return labels