# tests/compare_svd_vs_ata.py
# 재현 스크립트: SVD vs AᵀA 고유벡터로 DLT null space를 구할 때의 수치 오차 비교.
#
# 강의 슬라이드: AᵀA의 최소 고유값 고유벡터를 사용.
# 코드:         A의 SVD에서 최소 특이값의 우 특이벡터를 사용.
#
# 조건 열(cond 지표):
#   cond(A) 대신 s1/s8 를 사용.
#   A(2n×9)의 특이값은 9개(σ₁≥…≥σ₉). 노이즈 없는 데이터에서 σ₉≈0 (null space).
#   s1/s9 = ∞이므로 의미 없음. s1/s8 = "null space 방향을 제외한 유효 조건수".
#
# 오차 지표:
#   "vs H_true": np.abs(H_est - H_true).max()  — H 행렬 원소 최대 절댓값 차이, 무차원.
#     H[2,2]=1 로 정규화했으나 h00~h22 원소는 픽셀 스케일을 포함(h02, h12 는 픽셀 단위
#     이동, h00~h11 은 무차원 선형 계수 ~1, h20~h21 은 1/px 단위). 단위가 혼재하므로
#     절대값 비교보다는 같은 조건 내에서 SVD vs ATA 상대 비교에만 쓸 것.
#   "reproj px": np.linalg.norm(H_est @ src_h - dst, axis=1).mean()
#     src 20점을 H_est로 투영했을 때 dst와의 평균 픽셀 거리. 단위 명확(px).
#     노이즈 없는 경우 H_true와의 불일치가 reproj에 반영됨.
#     노이즈 있는 경우 H_true로 만든 dst에 노이즈가 더해졌으므로 reproj는 fitting 잔차.
#
# 비교 조건:
#   normalize OFF / ON  x  노이즈 없음 / s=0.5px / s=1.0px  → 6조건
#
# 실행: python tests/compare_svd_vs_ata.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.pano.homography import normalize_points

# 재현 가능한 임의 데이터
rng = np.random.default_rng(42)

H_true = np.array([[1.2,    0.1,   30.0],
                   [0.05,   1.3,  -20.0],
                   [3e-4,   1e-4,   1.0]])

src_raw = rng.uniform(0, 500, (20, 2))
src_h   = np.c_[src_raw, np.ones(20)]
dst_h   = (H_true @ src_h.T).T
dst_exact = dst_h[:, :2] / dst_h[:, 2:3]   # 노이즈 없는 대응점


def build_A(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """강의 기준 DLT 행렬 A (2n×9)."""
    N = len(src)
    A = np.zeros((2 * N, 9))
    for i, ((xs, ys), (xd, yd)) in enumerate(zip(src, dst)):
        A[2*i]   = [-xs, -ys, -1,  0,  0,  0, xd*xs, xd*ys, xd]
        A[2*i+1] = [  0,  0,   0,-xs,-ys, -1, yd*xs, yd*ys, yd]
    return A


def solve_svd(A: np.ndarray, T_s=None, T_d=None) -> np.ndarray:
    """코드 방식: SVD → Vt[-1]."""
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if T_s is not None:
        H = np.linalg.inv(T_d) @ H @ T_s
    H /= H[2, 2]
    return H


def solve_ata(A: np.ndarray, T_s=None, T_d=None) -> np.ndarray:
    """강의 방식: AᵀA 고유벡터 (최소 고유값)."""
    eigvals, eigvecs = np.linalg.eigh(A.T @ A)
    H = eigvecs[:, 0].reshape(3, 3)
    if H[0, 0] < 0:
        H = -H
    if T_s is not None:
        H = np.linalg.inv(T_d) @ H @ T_s
    H /= H[2, 2]
    return H


def effective_cond(A: np.ndarray) -> float:
    """s1/s8: null space 방향(s9~=0)을 제외한 유효 조건수."""
    sv = np.linalg.svd(A, compute_uv=False)   # 내림차순 정렬
    return float(sv[0] / sv[-2]) if sv[-2] > 0 else float('inf')


def reproj_px(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> float:
    """src 점을 H로 투영했을 때 dst와의 평균 픽셀 거리 (px)."""
    ph = (H @ np.c_[src, np.ones(len(src))].T).T   # (N, 3) 동차
    proj = ph[:, :2] / ph[:, 2:3]
    return float(np.linalg.norm(proj - dst, axis=1).mean())


# 비교 실행
noise_cases = [
    ("no noise   ", 0.0),
    ("noise s=0.5", 0.5),
    ("noise s=1.0", 1.0),
]

print("=" * 95)
print("SVD vs ATA eigenvector - DLT null space numerical comparison")
print("20pts, seed=42  |  cond metric: s1/s8 (excludes null-space sv s9~=0)")
print("'vs H_true': max|H_est - H_true| elem diff (dimensionless, mixed units)")
print("'reproj px': mean reprojection error of 20 src pts through H_est onto dst (px)")
print("=" * 95)

for normalize in (False, True):
    norm_tag = "normalize=ON " if normalize else "normalize=OFF"
    print(f"\n[{norm_tag}]")
    print(f"  {'noise':.<18} {'s1/s8':>10} "
          f"{'SVD/H_true':>11} {'SVD reproj':>11} "
          f"{'ATA/H_true':>11} {'ATA reproj':>11} "
          f"{'SVD vs ATA':>11}")
    print("  " + "-" * 86)

    for noise_tag, noise_sigma in noise_cases:
        rng_n = np.random.default_rng(42)   # 노이즈도 재현 가능하게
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

        eff_c      = effective_cond(A)
        svd_htrue  = np.abs(H_svd - H_true).max()
        ata_htrue  = np.abs(H_ata - H_true).max()
        svd_rep    = reproj_px(H_svd, src_raw, dst)
        ata_rep    = reproj_px(H_ata, src_raw, dst)
        mut_diff   = np.abs(H_svd - H_ata).max()

        print(f"  {noise_tag:<18} {eff_c:>10.2e} "
              f"{svd_htrue:>11.2e} {svd_rep:>10.2e}px "
              f"{ata_htrue:>11.2e} {ata_rep:>10.2e}px "
              f"{mut_diff:>11.2e}")

print()
print("결론:")
print("  vs H_true: H 원소 차이(무차원/단위 혼재) -- 같은 조건 내 SVD vs ATA 상대 비교용")
print("  reproj px: 픽셀 단위 재투영 오차 -- 단위 명확, 절대값 비교 가능")
print("  normalize=OFF: s1/s8 크고 ATA reproj가 SVD보다 큼 (sigma=0에서 ~1e4배 차이)")
print("  normalize=ON : s1/s8 작아 두 방법 reproj 거의 동일 -- 노이즈가 주 오차 원인")
print("  노이즈 있으면 reproj는 fitting 잔차(노이즈 크기 비례), H_true 오차와 다른 의미")
