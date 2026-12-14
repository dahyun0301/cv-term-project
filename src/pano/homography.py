# homography.py — 점 정규화, DLT, RANSAC, 재적합, 재투영 오차
import numpy as np


def normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    이소트로픽 정규화 (Hartley 1997).

    목적: DLT 행렬 A의 조건수를 줄여 수치 안정성 확보.
    방법: 무게중심 → 원점 이동, 평균 거리 → √2 스케일링.

    Returns
    -------
    pts_n : (N, 2) float64  — 정규화된 점
    T     : (3, 3) float64  — 정규화 변환 행렬  (pts_n = (T @ [pts|1].T).T[:,:2])
    """
    pts = np.asarray(pts, dtype=np.float64)
    centroid = pts.mean(axis=0)                        # 무게중심
    shifted  = pts - centroid
    mean_dist = np.linalg.norm(shifted, axis=1).mean() + 1e-12
    scale = np.sqrt(2.0) / mean_dist                   # 평균 거리를 √2로
    T = np.array([[scale,     0, -scale * centroid[0]],
                  [    0, scale, -scale * centroid[1]],
                  [    0,     0,                  1.0]])
    pts_n = (T @ np.c_[pts, np.ones(len(pts))].T).T[:, :2]
    return pts_n, T


def dlt(src: np.ndarray, dst: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Direct Linear Transform 으로 호모그래피 추정 (최소 4점).

    각 대응점 (x,y) → (x',y') 에서 2개의 선형 방정식:
      [-x -y -1  0  0  0  x'x x'y x'] h = 0
      [ 0  0  0 -x -y -1  y'x y'y y'] h = 0
    2N×9 행렬 A를 쌓아 SVD → 최소 특이값의 우 특이벡터 h = H.ravel().

    normalize=True : 정규화(normalize_points) 적용 후 역정규화 (Hartley 1997, 강의 외)
    normalize=False: 정규화 없음 — 강의 슬라이드 기준과 동일

    Returns
    -------
    H : (3, 3) float64  — src → dst 호모그래피 (H[2,2] == 1 로 정규화)
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert len(src) >= 4, "DLT 최소 4개 대응점 필요"

    if normalize:
        src_n, T_s = normalize_points(src)
        dst_n, T_d = normalize_points(dst)
    else:
        src_n, dst_n = src, dst

    N = len(src_n)
    A = np.zeros((2 * N, 9))
    for i, ((xs, ys), (xd, yd)) in enumerate(zip(src_n, dst_n)):
        A[2*i]   = [-xs, -ys, -1,   0,   0,  0, xd*xs, xd*ys, xd]
        A[2*i+1] = [  0,   0,  0, -xs, -ys, -1, yd*xs, yd*ys, yd]

    # SVD: h는 A의 영공간 → 가장 작은 특이값의 우 특이벡터
    # 강의: AᵀA 최소 고유값의 고유벡터 — 수학적으로 동일, SVD가 수치적으로 더 안정
    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)

    if normalize:
        # 역정규화: H = T_d^{-1} @ H_n @ T_s
        H = np.linalg.inv(T_d) @ H_n @ T_s
    else:
        H = H_n

    H /= H[2, 2]   # H[2,2] = 1 로 정규화 (스케일 모호성 제거)
    return H


def reproj_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    각 대응점의 재투영 오차(픽셀 거리) 반환.

    H @ [x,y,1]^T → 동차 좌표 → 비동차로 변환 후 dst와 비교.

    Returns
    -------
    errors : (N,) float64
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    h    = np.c_[src, np.ones(len(src))] @ H.T    # (N, 3)
    w    = h[:, 2].copy()
    safe = np.abs(w) > 1e-10
    w[~safe] = 1.0                                 # 0 대신 1로 채워 나눗셈 회피
    proj = h[:, :2] / w[:, None]
    proj[~safe] = 1e9                              # 사후에 무한대 처리
    return np.linalg.norm(proj - dst, axis=1)


def ransac(
    src: np.ndarray,
    dst: np.ndarray,
    n_iter: int = 500,
    tau: float = 3.0,
    seed: int = 0,
    normalize: bool = True,
    refit: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    RANSAC 으로 강건한 호모그래피 추정.

    알고리즘 (강의 기준):
    1. 무작위로 4개 대응점 선택
    2. DLT 로 H 추정
    3. 재투영 오차 < tau 인 점 → 인라이어
    4. n_iter 반복 후 인라이어가 가장 많은 H 반환

    normalize=False, refit=False 이면 위 강의 기준과 정확히 동일하게 동작.
    normalize=True : DLT 에 Hartley 정규화 적용 (강의 외)
    refit=True     : 최적 인라이어 전체로 DLT 재추정 (강의 외)

    fallback (best_count < 4):
      전체 점으로 dlt(src, dst, normalize=normalize) — normalize 인자를 그대로 전달.
      inliers = all-False 반환.

    Returns
    -------
    H       : (3, 3) float64  — 최선 호모그래피
    inliers : (K,)  bool     — 인라이어 마스크
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    assert n >= 4, "RANSAC 최소 4개 대응점 필요"

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_count   = 0
    best_H       = None   # 가장 많은 인라이어를 낸 H (refit=False 시 최종 반환)

    for _ in range(n_iter):
        idx = rng.choice(n, 4, replace=False)
        try:
            H_cand = dlt(src[idx], dst[idx], normalize=normalize)
        except Exception:
            continue

        errs = reproj_error(H_cand, src, dst)
        mask = errs < tau

        if mask.sum() > best_count:
            best_count   = int(mask.sum())
            best_inliers = mask
            best_H       = H_cand

    if refit and best_count >= 4:
        # 강의 외: 인라이어 전체로 재적합 후 마스크 갱신
        H_final = dlt(src[best_inliers], dst[best_inliers], normalize=normalize)
        best_inliers = reproj_error(H_final, src, dst) < tau
    elif best_count >= 4:
        H_final = best_H   # 강의 기준: 그대로 반환
    else:
        # fallback: n_iter 번 시도했으나 4개 이상 inlier를 내는 sample이 없음.
        # 반환값:
        #   H       = dlt(src_all, dst_all, normalize)  — normalize 인자 그대로 전달
        #   inliers = np.zeros(n, bool)                 — 인라이어 없음(all-False)
        import warnings
        warnings.warn(
            f"RANSAC fallback: {n_iter}회 시도 후 inlier >= 4인 sample 없음 "
            f"(best_count={best_count}). 전체 {n}개 대응점으로 DLT.",
            stacklevel=2,
        )
        H_final = dlt(src, dst, normalize=normalize)
        # best_inliers는 초기값 np.zeros(n, bool) 그대로 — all-False

    return H_final, best_inliers


def refit_inliers(
    src: np.ndarray,
    dst: np.ndarray,
    inliers: np.ndarray,
) -> np.ndarray:
    """인라이어 전체로 DLT 재적합."""
    return dlt(src[inliers], dst[inliers])
