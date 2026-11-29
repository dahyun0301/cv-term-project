# sift_desc.py — 방향 추정 (36-bin), 128-dim 기술자
import numpy as np


def assign_orientations(
    img: np.ndarray,
    xy: np.ndarray,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    각 키포인트에 주 방향을 할당.

    Returns
    -------
    xy_out    : (M, 2) float64  — 방향별로 분리된 키포인트 (x, y)
    angles    : (M,)  float64  — 라디안 단위 방향각
    """
    raise NotImplementedError


def describe(
    img: np.ndarray,
    xy: np.ndarray,
    angles: np.ndarray,
    patch_size: int = 16,
) -> np.ndarray:
    """
    각 키포인트에 128-dim SIFT 기술자 계산.

    Returns
    -------
    desc : (N, 128) float32  — L2 정규화된 기술자
    """
    raise NotImplementedError
