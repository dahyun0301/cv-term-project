# warp.py — 역방향 왜핑 (최근접/쌍선형), 순방향 왜핑
import numpy as np


def canvas_shape(H_list, src_shape):
    """
    모든 프레임의 모서리를 각 H로 투영해 출력 캔버스 (H_out, W_out)과
    각 프레임의 원점 오프셋 (tx, ty)를 반환.

    Parameters
    ----------
    H_list   : list of (3,3) — chain[k]  (각 프레임 k → 캔버스 좌표계)
    src_shape: (H_s, W_s)

    Returns
    -------
    out_shape : (H_out, W_out)
    offset    : (tx, ty) float — 캔버스 원점이 src[0]의 (-tx, -ty) 에 해당
    """
    H_s, W_s = src_shape
    corners_src = np.array([[0, 0], [W_s, 0], [W_s, H_s], [0, H_s]], dtype=np.float64)

    all_pts = []
    for H in H_list:
        ph = np.c_[corners_src, np.ones(4)] @ H.T      # (4, 3)
        pts = ph[:, :2] / ph[:, 2:3]
        all_pts.append(pts)

    all_pts = np.vstack(all_pts)
    x_min, y_min = all_pts.min(axis=0)
    x_max, y_max = all_pts.max(axis=0)

    tx, ty = -x_min, -y_min
    W_out  = int(np.ceil(x_max - x_min))
    H_out  = int(np.ceil(y_max - y_min))
    return (H_out, W_out), (tx, ty)


def inverse_warp(src, H, out_shape, mode="bilinear"):
    """
    역방향 매핑으로 src 를 H 에 따라 왜핑.

    dst 픽셀 (x, y) ← src 픽셀 H_inv @ [x, y, 1]

    Parameters
    ----------
    src       : (H_s, W_s, 3) uint8
    H         : (3, 3) float64  — src → dst 호모그래피
    out_shape : (H_out, W_out)
    mode      : 'nearest' | 'bilinear'

    Returns
    -------
    warped : (H_out, W_out, 3) uint8
    mask   : (H_out, W_out)   bool
    """
    H_out, W_out = out_shape
    H_s,   W_s   = src.shape[:2]
    H_inv = np.linalg.inv(H)

    # dst 픽셀 그리드 (x, y) → src 좌표로 역변환
    xs = np.arange(W_out, dtype=np.float64)
    ys = np.arange(H_out, dtype=np.float64)
    XX, YY = np.meshgrid(xs, ys)                       # (H_out, W_out)
    flat = np.stack([XX.ravel(), YY.ravel(),
                     np.ones(H_out * W_out)])           # (3, N)

    sp = H_inv @ flat                                  # (3, N)
    sp /= sp[2:3]                                      # 동차 정규화
    sx = sp[0].reshape(H_out, W_out)
    sy = sp[1].reshape(H_out, W_out)

    valid = (sx >= 0) & (sx < W_s) & (sy >= 0) & (sy < H_s)
    warped = np.zeros((H_out, W_out, 3), dtype=np.uint8)

    if mode == 'nearest':
        xi = np.clip(np.round(sx).astype(np.int32), 0, W_s - 1)
        yi = np.clip(np.round(sy).astype(np.int32), 0, H_s - 1)
        warped[valid] = src[yi[valid], xi[valid]]

    elif mode == 'bilinear':
        x0 = np.floor(sx).astype(np.int32)
        y0 = np.floor(sy).astype(np.int32)
        wx = sx - x0.astype(np.float64)   # (H_out, W_out) 소수 부분
        wy = sy - y0.astype(np.float64)

        x0c = np.clip(x0,     0, W_s - 1)
        x1c = np.clip(x0 + 1, 0, W_s - 1)
        y0c = np.clip(y0,     0, H_s - 1)
        y1c = np.clip(y0 + 1, 0, H_s - 1)

        w00 = ((1 - wx) * (1 - wy))[..., None]   # (H, W, 1)
        w10 = (wx       * (1 - wy))[..., None]
        w01 = ((1 - wx) * wy      )[..., None]
        w11 = (wx       * wy      )[..., None]

        blended = (src[y0c, x0c].astype(np.float64) * w00 +
                   src[y0c, x1c].astype(np.float64) * w10 +
                   src[y1c, x0c].astype(np.float64) * w01 +
                   src[y1c, x1c].astype(np.float64) * w11)
        warped[valid] = np.clip(blended[valid], 0, 255).astype(np.uint8)

    else:
        raise ValueError(f"mode='{mode}' — 'nearest' 또는 'bilinear' 중 하나여야 함")

    return warped, valid


def forward_warp(src, H, out_shape):
    """
    순방향 매핑: src 픽셀을 H로 투영해 dst에 직접 기록 (홀 발생 가능).

    비교용 — inverse_warp보다 홀이 많고 품질이 낮다.

    Parameters
    ----------
    src       : (H_s, W_s, 3) uint8
    H         : (3, 3) float64  — src → dst 호모그래피
    out_shape : (H_out, W_out)

    Returns
    -------
    warped : (H_out, W_out, 3) uint8
    mask   : (H_out, W_out)   bool
    """
    H_out, W_out = out_shape
    H_s,   W_s   = src.shape[:2]

    ys_s = np.arange(H_s, dtype=np.float64)
    xs_s = np.arange(W_s, dtype=np.float64)
    XX, YY = np.meshgrid(xs_s, ys_s)              # (H_s, W_s)
    flat = np.stack([XX.ravel(), YY.ravel(),
                     np.ones(H_s * W_s)])          # (3, N)

    dp = H @ flat                                  # (3, N)
    dp /= dp[2:3]
    dx = dp[0].reshape(H_s, W_s)
    dy = dp[1].reshape(H_s, W_s)

    xi = np.round(dx).astype(np.int32)
    yi = np.round(dy).astype(np.int32)
    valid_src = (xi >= 0) & (xi < W_out) & (yi >= 0) & (yi < H_out)

    warped = np.zeros((H_out, W_out, 3), dtype=np.uint8)
    mask   = np.zeros((H_out, W_out),    dtype=bool)

    xs_v = XX.ravel().astype(np.int32)[valid_src.ravel()]
    ys_v = YY.ravel().astype(np.int32)[valid_src.ravel()]
    xd_v = xi.ravel()[valid_src.ravel()]
    yd_v = yi.ravel()[valid_src.ravel()]

    warped[yd_v, xd_v] = src[ys_v, xs_v]
    mask  [yd_v, xd_v] = True
    return warped, mask
