# chain.py — 인접 프레임 호모그래피를 참조 프레임으로 체인 연결
import numpy as np


def chain_to_reference(homographies, ref_idx=0):
    """
    H_list[i] = H_{i→i+1} 가 주어졌을 때,
    각 프레임을 참조 프레임(ref_idx) 좌표계로 변환하는 호모그래피 목록을 반환.

    유도:
      k < ref: chain[k] = chain[k+1] @ H[k]
                          (k→k+1→...→ref 순서로 합성)
      k = ref: chain[k] = I
      k > ref: chain[k] = chain[k-1] @ inv(H[k-1])
                          (ref→...→k 의 역행렬로 k→ref 변환)

    Parameters
    ----------
    homographies : list of (3, 3) float64  — H_{i→i+1}, len == n_frames - 1
    ref_idx      : int — 참조 프레임 인덱스 (0 = 첫 프레임, -1 → 마지막 프레임)

    Returns
    -------
    chain : list of (3, 3) float64  — len == len(homographies) + 1
            chain[k] @ p_k ≈ p_ref  (동차 좌표)
    """
    n = len(homographies) + 1

    if ref_idx < 0:
        ref_idx = n + ref_idx

    chain = [None] * n
    chain[ref_idx] = np.eye(3, dtype=np.float64)

    # ref 왼쪽 프레임: chain[k] = chain[k+1] @ H[k]
    for k in range(ref_idx - 1, -1, -1):
        chain[k] = chain[k + 1] @ homographies[k]

    # ref 오른쪽 프레임: chain[k] = chain[k-1] @ inv(H[k-1])
    for k in range(ref_idx + 1, n):
        chain[k] = chain[k - 1] @ np.linalg.inv(homographies[k - 1])

    return chain
