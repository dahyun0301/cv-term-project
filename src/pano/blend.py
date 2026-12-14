# blend.py — 선형 알파 램프 블렌딩
import numpy as np


def _alpha_map(mask_a, mask_b, band_width):
    """
    overlap 영역에서 img_a 쪽 알파값 맵을 계산하는 내부 함수.

    행마다 overlap 범위 [x_left, x_right]를 구하고,
    band_width에 따라 alpha_a를 1→0으로 선형 감소시킨다.
    overlap 외 픽셀은 0.

    Parameters
    ----------
    mask_a, mask_b : (H, W) bool
    band_width     : int | 'whole'
        'whole' — overlap 전체 폭에 걸쳐 1→0
        N > 0   — overlap 중심선을 기준으로 N픽셀 폭 전이 구간

    Returns
    -------
    alpha_a : (H, W) float32  — overlap 내 img_a 가중치 (overlap 외는 0)
    """
    H, W    = mask_a.shape
    overlap = mask_a & mask_b
    alpha_a = np.zeros((H, W), dtype=np.float32)
    col_idx = np.arange(W, dtype=np.float32)

    for r in range(H):
        row_ov = overlap[r]
        if not row_ov.any():
            continue
        cols = np.where(row_ov)[0]
        x_left  = float(cols[0])
        x_right = float(cols[-1])
        span    = x_right - x_left
        if span == 0:
            alpha_a[r, cols] = 0.5
            continue

        if band_width == 'whole':
            # overlap 전체 폭에 걸쳐 1→0
            t = (col_idx[cols] - x_left) / span      # 0→1
            alpha_a[r, cols] = 1.0 - t
        elif band_width == 0:
            # hard seam at midpoint: x < x_mid → img_a, x >= x_mid → img_b
            x_mid = (x_left + x_right) * 0.5
            alpha_a[r, cols[col_idx[cols] < x_mid]] = 1.0
            # x >= x_mid: alpha stays 0.0
        else:
            # overlap 중심선을 기준으로 band_width 픽셀 폭 전이
            x_mid  = (x_left + x_right) * 0.5
            half_b = band_width * 0.5
            x_lo   = x_mid - half_b
            # alpha_a: left of x_lo → 1, right of x_hi → 0, 전이 구간 선형
            t = np.clip((col_idx[cols] - x_lo) / max(band_width, 1), 0.0, 1.0)
            alpha_a[r, cols] = 1.0 - t

    return alpha_a


def compute_alpha_map(mask_a, mask_b, band_width):
    """
    overlap 영역의 img_a 알파 맵을 반환 (외부용 public 함수).

    seam visibility, ghosting 등 외부 계산에서 사용.

    Parameters
    ----------
    mask_a, mask_b : (H, W) bool
    band_width     : int | 'whole'

    Returns
    -------
    alpha_a : (H, W) float32  — overlap 내 img_a 가중치 (overlap 외는 0)
    """
    return _alpha_map(mask_a, mask_b, band_width)


def alpha_blend(img_a, mask_a, img_b, mask_b, band_width=50):
    """
    두 왜핑 이미지를 겹치는 영역에서 선형 알파 블렌딩.

    overlap의 각 행에서 img_a 쪽 경계부터 img_b 쪽 경계까지 x 좌표를 기준으로
    알파(α_a)가 1→0으로 선형 감소하는 맵을 계산한다. band_width는 전이 구간의 폭.

    Parameters
    ----------
    img_a, img_b   : (H, W, 3) uint8
    mask_a, mask_b : (H, W)   bool
    band_width     : int | 'whole'
        0       — hard seam: overlap에서 img_b가 img_a를 덮어씀
        'whole' — overlap 전체 폭에 걸쳐 선형 램프
        N > 0   — overlap 중심선을 기준으로 N픽셀 폭 전이 구간

    Returns
    -------
    blended : (H, W, 3) uint8
    """
    H, W   = img_a.shape[:2]
    out    = np.zeros_like(img_a)

    only_a  = mask_a & ~mask_b
    only_b  = ~mask_a & mask_b
    overlap = mask_a & mask_b

    out[only_a] = img_a[only_a]
    out[only_b] = img_b[only_b]

    if not overlap.any():
        return out

    # _alpha_map으로 alpha 계산 (band_width=0도 포함 — midpoint step function)
    alpha_a = _alpha_map(mask_a, mask_b, band_width)

    # 블렌딩 적용
    a  = alpha_a[overlap][..., None].astype(np.float32)
    blended = (img_a[overlap].astype(np.float32) * a +
               img_b[overlap].astype(np.float32) * (1.0 - a))
    out[overlap] = np.clip(blended, 0, 255).astype(np.uint8)
    return out
