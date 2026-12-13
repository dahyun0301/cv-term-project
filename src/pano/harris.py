# harris.py — Harris 코너 검출 (NumPy only)
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from src.pano.filters import gaussian_blur, gradients


def detect_harris(
    img: np.ndarray,
    sigma: float = 1.0,
    k: float = 0.05,
    threshold: float = 1e-6,
    nms_radius: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Harris 코너 검출.

    알고리즘 흐름
    -------------
    1. 가우시안 블러로 노이즈 억제
    2. Sobel 그래디언트 Ix, Iy 계산
    3. 구조 텐서 M = [[Ix², IxIy],[IxIy, Iy²]] 를 sigma*2 블러로 평활화
       (가중치로 주변 픽셀 정보를 통합해 더 안정적인 텐서 추정)
    4. R = det(M) - k * trace(M)^2
       R>0 → 코너, R≈0 → 평탄, R<0 → 엣지 (k=0.04~0.06 권장)
    5. 임계값 필터 + 비최대 억제(NMS)로 중복 제거

    Returns
    -------
    xy   : (N, 2) float64  — (x=col, y=row) 순서
    desc : (N, 128) float32 — 더미 기술자 (SIFT 완성 전 placeholder)
    """
    gray = img.astype(np.float64)

    # 1. 블러: 노이즈로 인한 가짜 코너 억제
    blurred = gaussian_blur(gray, sigma)

    # 2. 그래디언트 (filters.gradients는 Sobel 사용)
    dx, dy, _, _ = gradients(blurred)

    # 3. 구조 텐서 요소를 가우시안으로 평활화
    #    sigma*2: 그래디언트 계산에 쓴 sigma보다 넓은 영역을 집계
    sxx = gaussian_blur(dx * dx, sigma * 2)
    sxy = gaussian_blur(dx * dy, sigma * 2)
    syy = gaussian_blur(dy * dy, sigma * 2)

    # 4. Harris 응답값 R
    det   = sxx * syy - sxy * sxy
    trace = sxx + syy
    R = det - k * trace * trace

    # 5. 임계값 + NMS (scipy 금지 → sliding_window_view 사용)
    r = nms_radius
    # reflect 패딩으로 경계 처리: 창이 가장자리에서도 완전히 채워지도록
    R_padded = np.pad(R, r, mode='reflect')
    win = sliding_window_view(R_padded, (2 * r + 1, 2 * r + 1))
    # 각 (H,W) 위치에서 창 안의 최댓값
    local_max = win.max(axis=(-2, -1))
    # 자기 자신이 창의 최댓값이고 임계값 이상인 위치만 코너로 선택
    peaks = (R == local_max) & (R > threshold)

    rows, cols = np.where(peaks)
    xy = np.column_stack([cols, rows]).astype(np.float64)  # (x=col, y=row)
    desc = np.zeros((len(xy), 128), dtype=np.float32)
    return xy, desc
