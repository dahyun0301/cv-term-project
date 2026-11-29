# warp.py — 역방향 왜핑 (최근접/쌍선형), 순방향 왜핑
import numpy as np


def inverse_warp(
    src: np.ndarray,
    H: np.ndarray,
    out_shape: tuple[int, int],
    mode: str = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    """
    역방향 매핑으로 src 를 H 에 따라 왜핑.

    Parameters
    ----------
    src       : (H_s, W_s, 3) uint8
    H         : (3, 3) float64  — src → dst 호모그래피
    out_shape : (H_out, W_out)
    mode      : 'nearest' | 'bilinear'

    Returns
    -------
    warped : (H_out, W_out, 3) uint8
    mask   : (H_out, W_out)   bool   — 유효 픽셀 마스크
    """
    raise NotImplementedError


def forward_warp(
    src: np.ndarray,
    H: np.ndarray,
    out_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    순방향 매핑 (홀 발생 가능).

    Returns
    -------
    warped : (H_out, W_out, 3) uint8
    mask   : (H_out, W_out)   bool
    """
    raise NotImplementedError
