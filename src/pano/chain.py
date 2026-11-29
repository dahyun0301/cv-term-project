# chain.py — 인접 프레임 호모그래피를 참조 프레임으로 체인 연결
import numpy as np


def chain_to_reference(
    homographies: list[np.ndarray],
    ref_idx: int = 0,
) -> list[np.ndarray]:
    """
    H_list[i] = H_{i→i+1} 가 주어졌을 때,
    각 프레임을 참조 프레임(ref_idx) 좌표계로 변환하는 호모그래피 목록을 반환.

    Returns
    -------
    chain : list of (3, 3) float64  — len == len(homographies) + 1
    """
    raise NotImplementedError
