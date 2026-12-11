# Sanity check for model.py:

python -c "
import numpy as np
from src.model import ssrsc, ssr_admm
from src.metrics import evaluate
from src.utils import preprocess, set_seed

set_seed(0)
# 1. Sinh 3 khong gian con khong am (giong tinh chat anh >= 0) trong R^50
X_list = [np.random.rand(50, 3) @ np.random.rand(3, 30) for _ in range(3)]
X = preprocess(np.hstack(X_list), dim=None, normalize=True)
y = np.repeat(np.arange(3), 30)

# 2. Kiem tra voi lam=0.5, rho=2.0 (tranh sup do ve duong cheo sI va hoi tu nhanh)
C, Z, hist = ssr_admm(X, s=0.5, lam=0.5, rho=2.0, K=100, tol=1e-4)
print('Min Z:', Z.min(), 'Max |colsum - s|:', np.max(np.abs(Z.sum(axis=0) - 0.5)))
print('So vong lap:', len(hist), 'Sai so cuoi:', hist[-1])
print('Trung binh duong cheo Z:', np.diag(Z).mean())

labels, A, _ = ssrsc(X, n_clusters=3, seed=0, return_details=True, s=0.5, lam=0.5, rho=2.0, K=100, tol=1e-4)
print('Metrics (lam=0.5):', evaluate(y, labels, X=X))

# 3. Kiem tra Woodbury == nghich dao truc tiep
rho = 2.0
t = 2.0 / rho
inv_woodbury = t * np.eye(X.shape[1]) - (t**2) * (X.T @ np.linalg.solve(np.eye(X.shape[0]) + t * (X @ X.T), X))
inv_direct = np.linalg.inv(X.T @ X + (rho / 2.0) * np.eye(X.shape[1]))
print('Sai lech Woodbury vs Direct:', np.max(np.abs(inv_woodbury - inv_direct)))
"

# WANDB groups

main_yaleb
main_orl
ablation_study
new_dataset