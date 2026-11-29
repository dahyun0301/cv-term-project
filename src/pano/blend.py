# blend.py — 알파 블렌딩 (선형 램프 밴드)
import numpy as np


def alpha_blend(
    img_a: np.ndarray,
    mask_a: np.ndarray,
    img_b: np.ndarray,
    mask_b: np.ndarray,
    band_width: int = 50,
) -> np.ndarray:
    """
    두 왜핑 이미지를 겹치는 영역에서 선형 알파 블렌딩.

    Parameters
    ----------
    img_a, img_b   : (H, W, 3) uint8
    mask_a, mask_b : (H, W)   bool
    band_width     : 블렌딩 경계 폭 (픽셀). 0 이면 단순 덮어쓰기.

    Returns
    -------
    blended : (H, W, 3) uint8
    """
    raise NotImplementedError
