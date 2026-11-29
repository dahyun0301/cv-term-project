# pipeline.py — 전체 파노라마 파이프라인
from __future__ import annotations

import numpy as np


def run_panorama(
    frame_paths: list[str],
    detector: str = "sift",
    ratio: float = 0.75,
    ransac_iter: int = 500,
    ransac_tau: float = 3.0,
    warp_mode: str = "bilinear",
    blend_band: int = 50,
    ref_idx: int = 0,
    seed: int = 0,
) -> np.ndarray:
    """
    프레임 경로 목록을 받아 파노라마 이미지를 반환.

    Returns
    -------
    panorama : (H_out, W_out, 3) uint8
    """
    raise NotImplementedError
