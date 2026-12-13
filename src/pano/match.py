# match.py — 비율 테스트 기반 매칭 (NumPy only)
import numpy as np


def ratio_test_match(
    desc_a: np.ndarray,
    desc_b: np.ndarray,
    ratio: float = 0.75,
) -> np.ndarray:
    """
    Lowe 비율 테스트(ratio test)로 매칭.

    알고리즘:
    1. 브루트포스 L2 거리 행렬 D[i,j] = ||desc_a[i] - desc_b[j]||
    2. 각 desc_a[i]에 대해 가장 가까운 2개 후보 선택
    3. d_1st < ratio * d_2nd → 1등이 압도적으로 가까운 경우만 매칭 허용
       비율 테스트 의미: 2등과 거리 차이가 충분해야만 모호하지 않은 매칭

    브루트포스를 쓰는 이유: 구현 단순성 + NumPy 벡터화로 실용적 속도
    메모리: (N,M,128) 중간 텐서 대신 (N,M) 거리 행렬만 생성

    Parameters
    ----------
    desc_a : (N, 128) float32
    desc_b : (M, 128) float32
    ratio  : Lowe 비율 (0.6~0.8 권장; 낮을수록 엄격)

    Returns
    -------
    matches : (K, 2) int  — (i into A, j into B) 인덱스 쌍
    """
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.zeros((0, 2), dtype=int)

    a = desc_a.astype(np.float64)
    b = desc_b.astype(np.float64)

    # (N, M) 거리 행렬: ||a_i - b_j||^2 = ||a_i||^2 + ||b_j||^2 - 2 a_i·b_j
    # 완전 전개로 sqrt 없이 비교 가능하지만, 정확도를 위해 sqrt 사용
    # 메모리 절약: (N,M,128) 대신 직접 계산
    # D[i,j] = sqrt(sum((a[i]-b[j])^2))
    # = sqrt(||a[i]||^2 + ||b[j]||^2 - 2*a[i]@b[j])
    aa = np.sum(a ** 2, axis=1, keepdims=True)   # (N,1)
    bb = np.sum(b ** 2, axis=1, keepdims=True)   # (M,1)
    D = np.sqrt(np.maximum(aa + bb.T - 2.0 * (a @ b.T), 0.0))  # (N,M)

    if D.shape[1] < 2:
        # 후보가 1개뿐이면 비율 테스트 불가 → 빈 결과
        return np.zeros((0, 2), dtype=int)

    # 각 행에서 가장 작은 2개 거리의 인덱스
    idx = np.argsort(D, axis=1)[:, :2]   # (N, 2)
    rows = np.arange(len(a))
    d1 = D[rows, idx[:, 0]]
    d2 = D[rows, idx[:, 1]]

    keep = d1 < ratio * d2
    matches = np.column_stack([rows[keep], idx[keep, 0]]).astype(int)
    return matches
