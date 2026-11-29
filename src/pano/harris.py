# harris.py — Harris 코너 검출
import numpy as np


def detect_harris(
    img: np.ndarray,
    sigma: float = 1.0,
    k: float = 0.05,
    threshold: float = 1e-6,
    nms_radius: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Harris 코너 검출.

    Returns
    -------
    xy   : (N, 2) float64  — (x, y) = (col, row) 순서
    desc : (N, 128) float32 — 더미 기술자 (SIFT 구현 전 placeholder)
    """
    raise NotImplementedError
