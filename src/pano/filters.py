# filters.py — 가우시안 커널, 2D 콘볼루션, x/y 그래디언트 (NumPy only)
import numpy as np


def gaussian_kernel(sigma: float, size: int | None = None) -> np.ndarray:
    """(size, size) 가우시안 커널 반환. size 미지정 시 6*sigma+1 사용."""
    raise NotImplementedError


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """그레이스케일 img 에 kernel 을 2D 콘볼루션. 경계는 reflect 패딩."""
    raise NotImplementedError


def gradient_xy(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel-유사 커널로 (Ix, Iy) 그래디언트를 float64 로 반환."""
    raise NotImplementedError
