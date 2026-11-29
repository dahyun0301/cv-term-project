# match.py — 비율 테스트 기반 매칭
import numpy as np


def ratio_test_match(
    desc_a: np.ndarray,
    desc_b: np.ndarray,
    ratio: float = 0.75,
) -> np.ndarray:
    """
    Lowe 비율 테스트로 매칭.

    Parameters
    ----------
    desc_a : (N, 128) float32
    desc_b : (M, 128) float32

    Returns
    -------
    matches : (K, 2) int  — (i into A, j into B) 인덱스 쌍
    """
    raise NotImplementedError
