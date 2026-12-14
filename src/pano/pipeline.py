# pipeline.py — 전체 파노라마 파이프라인
from __future__ import annotations

import os
import numpy as np
import cv2

from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match
from src.pano.homography import ransac
from src.pano.chain import chain_to_reference
from src.pano.warp import inverse_warp, canvas_shape
from src.pano.blend import alpha_blend


def run_panorama(
    frame_paths: list[str],
    sift_flags: dict | None = None,
    ratio: float = 0.75,
    ransac_iter: int = 500,
    ransac_tau: float = 3.0,
    warp_mode: str = "bilinear",
    blend_band: int | str = 50,
    ref_idx: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    프레임 경로 목록을 받아 파노라마 이미지를 반환.

    처리 순서
    ---------
    1. BGR 로드 + 그레이스케일 변환
    2. 각 프레임에 SIFT 적용
    3. 인접 쌍마다 ratio_test_match → RANSAC → H_{i→i+1}
    4. chain_to_reference 로 모든 프레임을 ref_idx 좌표계로 변환
    5. canvas_shape 으로 출력 크기 계산 → offset 행렬 적용
    6. inverse_warp 으로 각 프레임을 캔버스에 왜핑
    7. alpha_blend 로 왼쪽부터 순서대로 합성

    Parameters
    ----------
    frame_paths : 순서가 있는 프레임 경로 목록
    sift_flags  : sift() 에 전달할 플래그 dict. None → 기본값
    ratio       : ratio test 임계값
    ransac_iter : RANSAC 반복 횟수
    ransac_tau  : RANSAC inlier 허용 오차 (px)
    warp_mode   : 'nearest' | 'bilinear'
    blend_band  : alpha_blend band_width 파라미터
    ref_idx     : 참조 프레임 인덱스 (0 = 첫 프레임, -1 = 마지막)
    seed        : RANSAC 난수 시드

    Returns
    -------
    panorama  : (H_out, W_out, 3) uint8
    H_pairs   : list of (3,3) — H_{i→i+1} 목록
    """
    if sift_flags is None:
        sift_flags = {}

    n = len(frame_paths)
    if n < 2:
        raise ValueError("최소 2개 프레임이 필요합니다.")

    # 1. 로드
    frames_bgr  = []
    frames_gray = []
    for p in frame_paths:
        bgr = cv2.imread(p)
        if bgr is None:
            raise FileNotFoundError(f"프레임을 읽을 수 없음: {p}")
        frames_bgr.append(bgr)
        frames_gray.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    # 2. SIFT
    kps = [sift(g, **sift_flags) for g in frames_gray]

    # 3. 인접 쌍 매칭 + RANSAC
    H_pairs = []
    for i in range(n - 1):
        xy_a, desc_a = kps[i]
        xy_b, desc_b = kps[i + 1]
        matches = ratio_test_match(desc_a, desc_b, ratio)
        if len(matches) < 4:
            raise RuntimeError(
                f"프레임 {i}↔{i+1}: RANSAC에 필요한 대응점 부족 (매칭={len(matches)})")
        src_pts = xy_a[matches[:, 0]]
        dst_pts = xy_b[matches[:, 1]]
        H, _ = ransac(src_pts, dst_pts,
                      n_iter=ransac_iter, tau=ransac_tau,
                      seed=seed + i)
        H_pairs.append(H)

    # 4. 참조 프레임으로 체인
    ref = ref_idx if ref_idx >= 0 else n + ref_idx
    chain = chain_to_reference(H_pairs, ref_idx=ref)

    # 5. 캔버스 크기 + 오프셋 행렬
    src_hw = frames_bgr[0].shape[:2]
    out_shape, (tx, ty) = canvas_shape(chain, src_hw)
    T_off = np.array([[1, 0, tx],
                      [0, 1, ty],
                      [0, 0,  1]], dtype=np.float64)
    chain_c = [T_off @ C for C in chain]   # 캔버스 좌표계 H

    # 6. 각 프레임 왜핑
    warped_list = []
    mask_list   = []
    for frame_bgr, H_c in zip(frames_bgr, chain_c):
        w, m = inverse_warp(frame_bgr, H_c, out_shape, mode=warp_mode)
        warped_list.append(w)
        mask_list.append(m)

    # 7. 순차 블렌딩 (왼→오른)
    result      = warped_list[0].copy()
    result_mask = mask_list[0].copy()
    for i in range(1, n):
        result      = alpha_blend(result, result_mask,
                                  warped_list[i], mask_list[i],
                                  band_width=blend_band)
        result_mask = result_mask | mask_list[i]

    return result, H_pairs
