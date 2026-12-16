# io.py — 프레임 로드 (gray / color)
# 반환: (H, W) uint8 (gray) 또는 (H, W, 3) uint8 (color, BGR)
import cv2
import numpy as np


def load_gray(path: str) -> np.ndarray:
    """그레이스케일 이미지를 (H, W) uint8 로 반환."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"파일을 읽을 수 없음: {path}"
    return img


def load_color(path: str) -> np.ndarray:
    """BGR 컬러 이미지를 (H, W, 3) uint8 로 반환."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    assert img is not None, f"파일을 읽을 수 없음: {path}"
    return img
