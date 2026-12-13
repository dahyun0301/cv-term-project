# sift_desc.py — 방향 추정 (36-bin), 128-dim 기술자 (NumPy only)
# 참고: Lowe, D.G. (2004). IJCV 60(2).  https://doi.org/10.1023/B:VISI.0000029664.99615.94
import numpy as np
from src.pano.filters import gradients
from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info


def _get_gradients(gray):
    """그래디언트 한 번만 계산해서 재사용 — 반복 호출 방지."""
    dx, dy, mag, angle = gradients(gray.astype(np.float64))
    return mag, angle


def assign_orientations(
    img: np.ndarray,
    xy: np.ndarray,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    각 키포인트에 주 방향 할당 (36-bin 히스토그램).

    참고: 이 공개 API는 단일 sigma를 받는다. 내부 sift()는 _assign_oris_multi를 사용.

    Returns
    -------
    xy_out : (M, 2) float64
    angles : (M,)  float64  — 라디안
    """
    if len(xy) == 0:
        return np.zeros((0, 2), np.float64), np.zeros(0, np.float64)
    sigmas = np.full(len(xy), sigma)
    return _assign_oris_multi(img, xy, sigmas)


def _assign_oris_multi(
    img: np.ndarray,
    xy: np.ndarray,
    sigmas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    per-keypoint sigma를 사용한 방향 할당.

    각 키포인트마다 sigma에 비례한 반경(3*1.5*sigma)으로 창을 잡고
    36-bin 히스토그램에서 주 방향을 결정한다.
    최대값의 80% 이상 피크가 여럿이면 키포인트를 복제.

    스케일 불변성: sigma가 클수록 더 넓은 창 → 같은 물리적 영역을 포함.
    """
    gray = img.astype(np.float64)
    H, W = gray.shape
    mag_img, ang_img = _get_gradients(gray)

    n_bins = 36
    bin_w  = 2 * np.pi / n_bins

    out_xy, out_ang = [], []

    for i in range(len(xy)):
        s = float(sigmas[i])
        weight_sigma = 1.5 * s
        radius = max(int(round(3.0 * weight_sigma)), 1)
        cx, cy = xy[i, 0], xy[i, 1]
        ci, ri = int(round(cx)), int(round(cy))

        r0 = max(ri - radius, 0);  r1 = min(ri + radius + 1, H)
        c0 = max(ci - radius, 0);  c1 = min(ci + radius + 1, W)
        if r1 <= r0 or c1 <= c0:
            continue

        patch_mag = mag_img[r0:r1, c0:c1]
        patch_ang = ang_img[r0:r1, c0:c1]

        rr = np.arange(r0, r1) - ri
        cc = np.arange(c0, c1) - ci
        RR, CC = np.meshgrid(rr, cc, indexing='ij')
        gauss_w = np.exp(-(RR ** 2 + CC ** 2) / (2 * weight_sigma ** 2))

        weighted = patch_mag * gauss_w
        a = patch_ang % (2 * np.pi)
        hist = np.zeros(n_bins)
        bin_idx = (a / bin_w).astype(int) % n_bins
        np.add.at(hist, bin_idx, weighted)

        pk = hist.max()
        if pk == 0:
            continue
        for b in range(n_bins):
            if hist[b] >= 0.8 * pk:
                peak_ang = (b + 0.5) * bin_w - np.pi
                out_xy.append(xy[i])
                out_ang.append(peak_ang)

    if not out_xy:
        return np.zeros((0, 2), np.float64), np.zeros(0, np.float64)
    return np.array(out_xy, np.float64), np.array(out_ang, np.float64)


def _describe_multi(
    img: np.ndarray,
    xy: np.ndarray,
    angles: np.ndarray,
    sigmas: np.ndarray,
) -> np.ndarray:
    """
    per-keypoint sigma를 사용한 128-dim SIFT 기술자.

    스케일 불변성 핵심:
      sample_step = sigma  (sigma가 클수록 더 넓은 패치에서 샘플링)
      총 창 크기 = 16 * sigma  (sigma에 비례)
    이렇게 하면 2× 다운스케일된 이미지의 sigma=s/2 키포인트와
    원본의 sigma=s 키포인트가 동일한 물리적 영역을 커버한다.

    Returns
    -------
    desc : (N, 128) float32
    """
    gray = img.astype(np.float64)
    H, W  = gray.shape
    mag_img, ang_img = _get_gradients(gray)

    n_cell     = 4   # 4×4 셀
    n_bins_d   = 8   # 8-bin 방향 히스토그램
    bin_w_d    = 2 * np.pi / n_bins_d

    # canonical 격자 좌표: [-7.5, -6.5, ..., 7.5] (patch_size=16, 셀 크기=4)
    # → sigma를 곱해 실제 픽셀 간격으로 변환
    half = 7.5   # (16-1)/2
    samp_1d = np.arange(16) - half   # (-7.5 .. 7.5)
    SR, SC  = np.meshgrid(samp_1d, samp_1d, indexing='ij')  # (16,16)

    # 가우시안 가중치 (창 전체에 대해 sigma_g = 8px canonical 단위)
    sigma_g  = 8.0
    gauss_w0 = np.exp(-(SR ** 2 + SC ** 2) / (2 * sigma_g ** 2))

    # 각 샘플의 셀·bin 인덱스 (sigma 무관 — canonical 좌표로 계산)
    cell_row = np.clip(((SR + half) / 4).astype(int), 0, n_cell - 1)
    cell_col = np.clip(((SC + half) / 4).astype(int), 0, n_cell - 1)
    flat_cell = (cell_row * n_cell + cell_col).ravel()   # (256,)

    desc = np.zeros((len(xy), 128), np.float64)

    for i in range(len(xy)):
        s   = float(sigmas[i])
        ang = float(angles[i])
        cx, cy = float(xy[i, 0]), float(xy[i, 1])

        # canonical → 이미지 좌표 변환
        # 실험으로 확인: cos/sin(+ang) 부호가 올바른 회전 불변성을 준다.
        # R(+ang): canonical 격자를 kp 방향 ang 만큼 회전시켜 이미지에 사상
        cos_a = np.cos(ang)
        sin_a = np.sin(ang)
        # 각 샘플의 이미지 좌표 (sigma로 간격 스케일링 — 스케일 불변성)
        x_samp = cx + s * (cos_a * SC - sin_a * SR)   # (16,16)
        y_samp = cy + s * (sin_a * SC + cos_a * SR)

        valid = (x_samp >= 0) & (x_samp < W - 1) & (y_samp >= 0) & (y_samp < H - 1)
        xi = np.clip(np.round(x_samp).astype(int), 0, W - 1)
        yi = np.clip(np.round(y_samp).astype(int), 0, H - 1)

        samp_mag   = mag_img[yi, xi]
        samp_angle = ang_img[yi, xi]

        # 각도를 kp 방향 기준으로 보정
        rel_angle = (samp_angle - ang) % (2 * np.pi)
        bin_idx   = (rel_angle / bin_w_d).astype(int) % n_bins_d

        weighted = (samp_mag * gauss_w0 * valid).ravel()   # (256,)

        flat_desc = flat_cell * n_bins_d + bin_idx.ravel()   # (256,) → 128D 인덱스
        d = np.zeros(128)
        np.add.at(d, flat_desc, weighted)

        # L2 정규화 → 0.2 clip → 재정규화 (조명 변화 불변성)
        n1 = np.linalg.norm(d)
        if n1 > 1e-10:
            d /= n1
        d = np.clip(d, 0, 0.2)
        n2 = np.linalg.norm(d)
        if n2 > 1e-10:
            d /= n2
        desc[i] = d

    return desc.astype(np.float32)


def describe(
    img: np.ndarray,
    xy: np.ndarray,
    angles: np.ndarray,
    patch_size: int = 16,
) -> np.ndarray:
    """
    128-dim SIFT 기술자. 공개 API: sigma=1.5 고정.
    내부 sift()는 _describe_multi로 per-sigma 호출.
    """
    if len(xy) == 0:
        return np.zeros((0, 128), np.float32)
    sigmas = np.full(len(xy), 1.5)
    return _describe_multi(img, xy, angles, sigmas)


def sift(
    img: np.ndarray,
    n_octaves: int = 4,
    n_scales: int = 5,
    sigma0: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    SIFT 전체 파이프라인 (스케일·회전 불변).

    스케일 불변성을 위해 각 키포인트의 sigma를 추적하여
    방향 할당과 기술자 계산에 모두 반영한다.

    Returns
    -------
    xy   : (N, 2) float64  — (x=col, y=row)
    desc : (N, 128) float32
    """
    gray = img.astype(np.float64)
    ss   = build_scale_space(gray, n_octaves, n_scales, sigma0)
    dogs = dog(ss)
    xy_det, sigmas = _find_extrema_with_info(dogs)

    if len(xy_det) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)

    # per-keypoint sigma로 방향 할당
    xy_ori, angles_ori = _assign_oris_multi(gray, xy_det, sigmas)

    if len(xy_ori) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)

    # 복제된 키포인트마다 원래 sigma를 다시 매핑
    # _assign_oris_multi는 순서를 유지하므로 원본 xy와 매핑 가능
    # 간단 구현: xy_ori를 xy_det에서 nearest-lookup으로 sigma 추적
    # (복제된 경우도 같은 위치이므로 같은 sigma를 씀)
    sigma_map = {tuple(xy_det[k].tolist()): sigmas[k] for k in range(len(xy_det))}
    sigmas_ori = np.array([
        sigma_map.get(tuple(xy_ori[k].tolist()), sigmas.mean())
        for k in range(len(xy_ori))
    ], dtype=np.float64)

    desc = _describe_multi(gray, xy_ori, angles_ori, sigmas_ori)
    return xy_ori, desc
