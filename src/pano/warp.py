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


def forward_warp_nearest(src, H, out_shape):
    """
    순방향 매핑 (최근접): src 픽셀을 H로 투영해 dst에 직접 기록 (홀 발생 가능).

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


def forward_warp_bilinear(src, H, out_shape):
    """
    순방향 매핑 (쌍선형 splatting): 각 src 픽셀을 H로 투영한 뒤
    목적지 좌표 주변 4개 이웃에 bilinear 가중치로 분산(scatter)해 기록.

    최근접 순방향보다 홀이 적고 경계가 부드럽다.
    각 dst 픽셀 값 = Σ(픽셀×가중치) / Σ(가중치)

    Parameters
    ----------
    src       : (H_s, W_s, 3) uint8
    H         : (3, 3) float64  — src → dst 호모그래피
    out_shape : (H_out, W_out)

    Returns
    -------
    warped : (H_out, W_out, 3) uint8
    mask   : (H_out, W_out)   bool  — weight_total > 0 인 픽셀
    """
    H_out, W_out = out_shape
    H_s,   W_s   = src.shape[:2]

    # src 픽셀 그리드 → dst 좌표로 순방향 투영
    ys_s = np.arange(H_s, dtype=np.float64)
    xs_s = np.arange(W_s, dtype=np.float64)
    XX, YY = np.meshgrid(xs_s, ys_s)              # (H_s, W_s)
    flat = np.stack([XX.ravel(), YY.ravel(),
                     np.ones(H_s * W_s)])          # (3, N)

    dp = H @ flat                                  # (3, N)
    dp /= dp[2:3]
    dx = dp[0].reshape(H_s, W_s)                  # dst x 좌표 (실수)
    dy = dp[1].reshape(H_s, W_s)                  # dst y 좌표 (실수)

    # 각 src 픽셀에서 bilinear 이웃 4개 계산
    x0 = np.floor(dx).astype(np.int32)            # 왼쪽 열
    y0 = np.floor(dy).astype(np.int32)            # 위쪽 행
    wx = dx - x0.astype(np.float64)               # x 소수 부분 (오른쪽 가중치)
    wy = dy - y0.astype(np.float64)               # y 소수 부분 (아래쪽 가중치)

    # 누산기: float64로 정확히 합산
    acc      = np.zeros((H_out, W_out, 3), dtype=np.float64)
    weight_t = np.zeros((H_out, W_out),    dtype=np.float64)

    src_f = src.astype(np.float64)                # (H_s, W_s, 3)

    # 4개 이웃: (x0, y0), (x0+1, y0), (x0, y0+1), (x0+1, y0+1)
    neighbors = [
        (x0,     y0,     (1 - wx) * (1 - wy)),   # 좌상
        (x0 + 1, y0,     wx       * (1 - wy)),   # 우상
        (x0,     y0 + 1, (1 - wx) * wy      ),   # 좌하
        (x0 + 1, y0 + 1, wx       * wy      ),   # 우하
    ]
    for xd, yd, w in neighbors:
        valid = (xd >= 0) & (xd < W_out) & (yd >= 0) & (yd < H_out)
        xd_v  = xd[valid]
        yd_v  = yd[valid]
        w_v   = w[valid]                           # (M,) 가중치
        pix_v = src_f[valid]                       # (M, 3) 픽셀값

        # np.add.at: 같은 dst 위치에 여러 기여가 누산될 수 있음
        np.add.at(weight_t, (yd_v, xd_v), w_v)
        np.add.at(acc,      (yd_v, xd_v, 0), w_v * pix_v[:, 0])
        np.add.at(acc,      (yd_v, xd_v, 1), w_v * pix_v[:, 1])
        np.add.at(acc,      (yd_v, xd_v, 2), w_v * pix_v[:, 2])

    mask = weight_t > 0
    warped = np.zeros((H_out, W_out, 3), dtype=np.uint8)
    # 가중 평균 → uint8
    warped[mask] = np.clip(
        acc[mask] / weight_t[mask, None], 0, 255
    ).astype(np.uint8)

    return warped, mask


def forward_warp(src, H, out_shape, mode='nearest'):
    """
    순방향 매핑 dispatcher.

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
    if mode == 'nearest':
        return forward_warp_nearest(src, H, out_shape)
    elif mode == 'bilinear':
        return forward_warp_bilinear(src, H, out_shape)
    else:
        raise ValueError(f"mode='{mode}' — 'nearest' 또는 'bilinear' 중 하나여야 함")
