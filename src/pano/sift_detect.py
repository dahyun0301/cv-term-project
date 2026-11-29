# sift_detect.py — 스케일 공간, DoG, 극값 탐색
import numpy as np


def build_scale_space(
    img: np.ndarray,
    n_octaves: int = 4,
    n_scales: int = 5,
    sigma0: float = 1.6,
) -> list[list[np.ndarray]]:
    """각 옥타브별 가우시안 블러 이미지 리스트 반환."""
    raise NotImplementedError


def dog(scale_space: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    """인접 스케일 간 차이(DoG) 반환."""
    raise NotImplementedError


def find_extrema(
    dogs: list[list[np.ndarray]],
    contrast_thresh: float = 0.03,
    edge_thresh: float = 10.0,
) -> np.ndarray:
    """
    DoG 극값(키포인트) 탐색.

    Returns
    -------
    xy : (N, 2) float64  — (x, y) = (col, row) 순서
    """
    raise NotImplementedError
