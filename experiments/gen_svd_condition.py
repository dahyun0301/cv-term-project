# experiments/gen_svd_condition.py
# tests/compare_svd_vs_ata.py 와 같은 계산을 수행하고 결과를 CSV로 저장.
# 실행: python experiments/gen_svd_condition.py
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.pano.homography import normalize_points

OUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'results', 'extra', 'svd_condition.csv')

rng = np.random.default_rng(42)

H_true = np.array([[1.2,    0.1,   30.0],
                   [0.05,   1.3,  -20.0],
                   [3e-4,   1e-4,   1.0]])

src_raw = rng.uniform(0, 500, (20, 2))
src_h   = np.c_[src_raw, np.ones(20)]
dst_h   = (H_true @ src_h.T).T
dst_exact = dst_h[:, :2] / dst_h[:, 2:3]


def build_A(src, dst):
    N = len(src)
    A = np.zeros((2 * N, 9))
    for i, ((xs, ys), (xd, yd)) in enumerate(zip(src, dst)):
        A[2*i]   = [-xs, -ys, -1,  0,  0,  0, xd*xs, xd*ys, xd]
        A[2*i+1] = [  0,  0,   0,-xs,-ys, -1, yd*xs, yd*ys, yd]
    return A


def solve_svd(A, T_s=None, T_d=None):
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if T_s is not None:
        H = np.linalg.inv(T_d) @ H @ T_s
    H /= H[2, 2]
    return H


def solve_ata(A, T_s=None, T_d=None):
    eigvals, eigvecs = np.linalg.eigh(A.T @ A)
    H = eigvecs[:, 0].reshape(3, 3)
    if H[0, 0] < 0:
        H = -H
    if T_s is not None:
        H = np.linalg.inv(T_d) @ H @ T_s
    H /= H[2, 2]
    return H


def effective_cond(A):
    sv = np.linalg.svd(A, compute_uv=False)
    return float(sv[0] / sv[-2]) if sv[-2] > 0 else float('inf')


def reproj_px(H, src, dst):
    ph = (H @ np.c_[src, np.ones(len(src))].T).T
    proj = ph[:, :2] / ph[:, 2:3]
    return float(np.linalg.norm(proj - dst, axis=1).mean())


noise_cases = [
    ("no_noise", 0.0),
    ("noise_s0.5", 0.5),
    ("noise_s1.0", 1.0),
]

rows = []
for normalize in (False, True):
    for noise_tag, noise_sigma in noise_cases:
        rng_n = np.random.default_rng(42)
        noise = rng_n.normal(0, noise_sigma, dst_exact.shape) if noise_sigma > 0 \
                else np.zeros_like(dst_exact)
        dst = dst_exact + noise

        if normalize:
            src_n, T_s = normalize_points(src_raw)
            dst_n, T_d = normalize_points(dst)
            A = build_A(src_n, dst_n)
            H_svd = solve_svd(A, T_s, T_d)
            H_ata = solve_ata(A, T_s, T_d)
        else:
            A = build_A(src_raw, dst)
            H_svd = solve_svd(A)
            H_ata = solve_ata(A)

        eff_c     = effective_cond(A)
        svd_htrue = float(np.abs(H_svd - H_true).max())
        ata_htrue = float(np.abs(H_ata - H_true).max())
        svd_rep   = reproj_px(H_svd, src_raw, dst)
        ata_rep   = reproj_px(H_ata, src_raw, dst)
        mut_diff  = float(np.abs(H_svd - H_ata).max())

        rows.append({
            'normalize': normalize,
            'noise': noise_tag,
            'noise_sigma': noise_sigma,
            's1_s8': f'{eff_c:.4e}',
            'svd_vs_htrue': f'{svd_htrue:.4e}',
            'svd_reproj_px': f'{svd_rep:.4e}',
            'ata_vs_htrue': f'{ata_htrue:.4e}',
            'ata_reproj_px': f'{ata_rep:.4e}',
            'svd_vs_ata': f'{mut_diff:.4e}',
        })
        print(f"normalize={normalize}, {noise_tag}: s1/s8={eff_c:.4e}, SVD reproj={svd_rep:.4e}px")

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, 'w', newline='') as f:
    fields = ['normalize', 'noise', 'noise_sigma', 's1_s8',
              'svd_vs_htrue', 'svd_reproj_px', 'ata_vs_htrue', 'ata_reproj_px', 'svd_vs_ata']
    wr = csv.DictWriter(f, fieldnames=fields)
    wr.writeheader()
    wr.writerows(rows)

print(f'\n저장: {OUT_PATH}')
