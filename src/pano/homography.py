# homography.py — 점 정규화, DLT, RANSAC, 재적합, 재투영 오차
import numpy as np


def normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    이소트로픽 정규화.

    Returns
    -------
    pts_n : (N, 2) float64  — 정규화된 점
    T     : (3, 3) float64  — 정규화 변환 행렬
    """
    raise NotImplementedError


def dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Direct Linear Transform 으로 호모그래피 추정 (최소 4점, 정규화 포함).

    Returns
    -------
    H : (3, 3) float64  — src → dst 호모그래피 (H[2,2] == 1 로 정규화)
    """
    raise NotImplementedError


def reproj_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    각 대응점의 재투영 오차(픽셀 거리) 반환.

    Returns
    -------
    errors : (N,) float64
    """
    raise NotImplementedError


def ransac(
    src: np.ndarray,
    dst: np.ndarray,
    n_iter: int = 500,
    tau: float = 3.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    RANSAC 으로 강건한 호모그래피 추정.

    Returns
    -------
    H       : (3, 3) float64  — 최선 호모그래피
    inliers : (K,)  bool     — 인라이어 마스크
    """
    raise NotImplementedError


def refit_inliers(
    src: np.ndarray,
    dst: np.ndarray,
    inliers: np.ndarray,
) -> np.ndarray:
    """인라이어 전체로 DLT 재적합."""
    raise NotImplementedError
