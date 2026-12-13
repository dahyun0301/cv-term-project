# sift_desc.py — 방향 추정 (36-bin), 128-dim 기술자 (NumPy only)
# 참고: Lowe, D.G. (2004). IJCV 60(2).  https://doi.org/10.1023/B:VISI.0000029664.99615.94
# 참고: Brown, M. & Lowe, D.G. (2002). BMVC 2002.  (서브픽셀 보정)
import numpy as np
from src.pano.filters import gradients, gaussian_blur
from src.pano.sift_detect import (build_scale_space, dog,
                                   _find_extrema_with_info, _upsample2x)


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
    각 키포인트에 주 방향 할당 (36-bin 히스토그램). 공개 API.

    Returns
    -------
    xy_out : (M, 2) float64
    angles : (M,)  float64  — 라디안
    """
    if len(xy) == 0:
        return np.zeros((0, 2), np.float64), np.zeros(0, np.float64)
    # 단일 이미지용 pseudo scale_space: oct 0, s=0 → scale_space[0][1] = blurred
    blurred  = gaussian_blur(img.astype(np.float64), sigma)
    ss       = [[None, blurred]]
    sigmas   = np.full(len(xy), sigma)
    oct_idxs = np.zeros(len(xy), int)
    s_idxs   = np.zeros(len(xy), int)
    xy_out, ang_out, _, _, _ = _assign_oris_multi(
        ss, xy, sigmas, oct_idxs, s_idxs, multi_ori=False)
    return xy_out, ang_out


def _assign_oris_multi(
    scale_space: list,
    xy: np.ndarray,
    sigmas: np.ndarray,
    oct_idxs: np.ndarray,
    s_idxs: np.ndarray,
    multi_ori: bool = False,
    ori_gauss: bool = False,
    ori_parabola: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    per-keypoint sigma를 사용한 방향 할당.

    각 키포인트마다 해당 옥타브의 Gaussian blurred 이미지(scale_space[oct][s+1])에서
    gradient를 계산하고, sigma_oct에 비례한 반경(8×sigma_oct)으로 창을 잡아
    36-bin 히스토그램에서 주 방향을 결정한다.

    플래그:
      ori_gauss=False   (강의 버전): 단순 magnitude 히스토그램
      ori_gauss=True    ⑤a Lowe 2004 §5: Gaussian 가중 (sigma=1.5×sigma_oct)
      multi_ori=False   (강의 버전): argmax 하나
      multi_ori=True    ⑤b Lowe 2004 §5: 최대값의 80% 이상 모든 피크 → 복수 키포인트
      ori_parabola=False (강의 버전): bin 중심 각도
      ori_parabola=True  ⑤c Lowe 2004 §5: 파라볼라 보간으로 sub-bin 각도 추정

    스케일 불변성: sigma_oct가 클수록 더 넓은 창 → 같은 물리적 영역을 포함.
    그래디언트는 원본 이미지가 아닌 scale_space[oct][s+1] blurred 이미지에서 계산.

    Returns
    -------
    xy_out    : (M, 2) float64  — 원본 이미지 좌표 (변경 없음)
    angles    : (M,)   float64  — 라디안
    sigmas_out: (M,)   float64  — 대응 sigma (절대값)
    oct_out   : (M,)   int      — 대응 옥타브 인덱스
    s_out     : (M,)   int      — 대응 scale 인덱스
    """
    n_bins = 36
    bin_w  = 2 * np.pi / n_bins

    # (oct_idx, s_idx) → (mag_img, ang_img) gradient 캐시 — 옥타브당 최대 n_scales번만 계산
    grad_cache: dict = {}

    out_xy, out_ang, out_sig, out_oct, out_s = [], [], [], [], []

    for i in range(len(xy)):
        sigma_abs = float(sigmas[i])
        oct_idx   = int(oct_idxs[i])
        s_idx     = int(s_idxs[i])
        oct_scale = 2.0 ** oct_idx

        # 옥타브 좌표계로 변환 (gradient 이미지 해상도 기준)
        sigma_oct = sigma_abs / oct_scale
        cx_oct    = xy[i, 0] / oct_scale
        cy_oct    = xy[i, 1] / oct_scale

        # 해당 scale의 Gaussian blurred 이미지에서 gradient
        key = (oct_idx, s_idx)
        if key not in grad_cache:
            grad_cache[key] = _get_gradients(scale_space[oct_idx][s_idx + 1])
        mag_img, ang_img = grad_cache[key]
        H, W = mag_img.shape

        # 반경: 8 × sigma_oct (옥타브 픽셀 단위) — descriptor 창 크기와 일치
        weight_sigma = 1.5 * sigma_oct
        radius = max(int(round(8.0 * sigma_oct)), 1)
        ci, ri = int(round(cx_oct)), int(round(cy_oct))

        r0 = max(ri - radius, 0);  r1 = min(ri + radius + 1, H)
        c0 = max(ci - radius, 0);  c1 = min(ci + radius + 1, W)
        if r1 <= r0 or c1 <= c0:
            continue

        patch_mag = mag_img[r0:r1, c0:c1]
        patch_ang = ang_img[r0:r1, c0:c1]

        rr = np.arange(r0, r1) - ri
        cc = np.arange(c0, c1) - ci
        RR, CC = np.meshgrid(rr, cc, indexing='ij')

        if ori_gauss:
            # ⑤a Lowe 2004 §5: Gaussian 가중 (강의 미포함)
            gauss_w  = np.exp(-(RR ** 2 + CC ** 2) / (2 * weight_sigma ** 2))
            weighted = patch_mag * gauss_w
        else:
            # 강의 버전: 단순 magnitude 히스토그램, Gaussian 가중 없음
            weighted = patch_mag

        a = patch_ang % (2 * np.pi)
        hist = np.zeros(n_bins)
        bin_idx = (a / bin_w).astype(int) % n_bins
        np.add.at(hist, bin_idx, weighted)

        pk = hist.max()
        if pk == 0:
            continue

        if multi_ori:
            # ⑤b Lowe 2004 §5: 80% 이상 모든 피크 → 복수 키포인트
            peaks = [b for b in range(n_bins) if hist[b] >= 0.8 * pk]
        else:
            # 강의 버전: argmax 하나
            peaks = [int(np.argmax(hist))]

        for b in peaks:
            if ori_parabola:
                # ⑤c Lowe 2004 §5: 파라볼라 보간으로 sub-bin 각도 추정
                prev  = hist[(b - 1) % n_bins]
                curr  = hist[b]
                nxt   = hist[(b + 1) % n_bins]
                denom = prev - 2 * curr + nxt
                delta = 0.5 * (prev - nxt) / (denom + 1e-12) if abs(denom) > 1e-12 else 0.0
                delta = float(np.clip(delta, -0.5, 0.5))
                peak_ang = ((b + delta + 0.5) / n_bins) * 2 * np.pi - np.pi
            else:
                # 강의 버전: bin 중심 각도
                peak_ang = (b + 0.5) * bin_w - np.pi
            out_xy.append(xy[i])
            out_ang.append(peak_ang)
            out_sig.append(sigma_abs)
            out_oct.append(oct_idx)
            out_s.append(s_idx)

    if not out_xy:
        return (np.zeros((0, 2), np.float64),
                np.zeros(0, np.float64),
                np.zeros(0, np.float64),
                np.zeros(0, int),
                np.zeros(0, int))
    return (np.array(out_xy, np.float64),
            np.array(out_ang, np.float64),
            np.array(out_sig, np.float64),
            np.array(out_oct, int),
            np.array(out_s, int))


def _describe_multi(
    scale_space: list,
    xy: np.ndarray,
    angles: np.ndarray,
    sigmas: np.ndarray,
    oct_idxs: np.ndarray,
    s_idxs: np.ndarray,
    rotate_grid: bool = False,
    trilinear: bool = False,
    clip_desc: bool = False,
    patch_size: int = 16,
) -> np.ndarray:
    """
    per-keypoint sigma를 사용한 128-dim SIFT 기술자.

    스케일 불변성: 옥타브 이미지에서 sigma_oct 간격으로 샘플링 (스케일 무관 창 크기).
    그래디언트는 원본이 아닌 scale_space[oct][s+1] blurred 이미지에서 계산.

    플래그:
      rotate_grid=False (강의 버전): 샘플 격자 축정렬 (cos=1, sin=0)
      rotate_grid=True  ① Lowe 2004 §6.1: 격자를 주방향만큼 회전 → 회전 불변
      trilinear=False   (강의 버전): nearest-neighbor, 가우시안 가중 없음
      trilinear=True    ④ Lowe 2004 §6.1: 쌍선형 보간(크기·방향) + 가우시안 가중
      clip_desc=False   (강의 버전): L2 정규화만
      clip_desc=True    ⑥ Lowe 2004 §6.1: L2 → clip(0.2) → 재정규화 (조명 불변)

    Returns
    -------
    desc : (N, 128) float32
    """
    n_cell   = 4   # 4×4 셀
    n_bins_d = 8   # 8-bin 방향 히스토그램
    bin_w_d  = 2 * np.pi / n_bins_d

    # canonical 격자 좌표: [-7.5, -6.5, ..., 7.5]
    half    = (patch_size - 1) / 2.0      # 7.5 for patch_size=16
    samp_1d = np.arange(patch_size) - half
    SR, SC  = np.meshgrid(samp_1d, samp_1d, indexing='ij')  # (16,16)

    # 각 샘플의 셀 인덱스 (sigma·회전 무관 — canonical 좌표로 계산)
    cell_row = np.clip(((SR + half) / (patch_size / n_cell)).astype(int), 0, n_cell - 1)
    cell_col = np.clip(((SC + half) / (patch_size / n_cell)).astype(int), 0, n_cell - 1)
    flat_cell = (cell_row * n_cell + cell_col).ravel()   # (256,)

    # ④ 가우시안 가중: canonical 좌표 기준 sigma_g = patch_size/2 (8px)
    if trilinear:
        sigma_g  = patch_size / 2.0
        gauss_w0 = np.exp(-(SR ** 2 + SC ** 2) / (2 * sigma_g ** 2))

    # gradient 캐시: (oct_idx, s_idx) → (mag_img, ang_img, cos_img, sin_img)
    grad_cache: dict = {}

    desc = np.zeros((len(xy), 128), np.float64)

    for i in range(len(xy)):
        sigma_abs = float(sigmas[i])
        oct_idx   = int(oct_idxs[i])
        s_idx     = int(s_idxs[i])
        oct_scale = 2.0 ** oct_idx

        # 옥타브 좌표계로 변환
        sigma_oct = sigma_abs / oct_scale
        cx_oct    = float(xy[i, 0]) / oct_scale
        cy_oct    = float(xy[i, 1]) / oct_scale
        ang = float(angles[i])

        key = (oct_idx, s_idx)
        if key not in grad_cache:
            grad_img = scale_space[oct_idx][s_idx + 1]
            mag_i, ang_i = _get_gradients(grad_img)
            if trilinear:
                grad_cache[key] = (mag_i, ang_i, np.cos(ang_i), np.sin(ang_i))
            else:
                grad_cache[key] = (mag_i, ang_i, None, None)
        mag_img, ang_img, cos_ang_img, sin_ang_img = grad_cache[key]
        H, W = mag_img.shape

        # ① 회전 플래그: False → 축정렬 격자, True → 주방향 기준 회전 격자
        if rotate_grid:
            # ① Lowe 2004 §6.1: canonical 격자를 kp 방향만큼 회전시켜 이미지에 사상
            cos_a, sin_a = np.cos(ang), np.sin(ang)
        else:
            # 강의 버전: 격자 회전 없음 (축정렬)
            cos_a, sin_a = 1.0, 0.0

        # 각 샘플의 옥타브 좌표 (sigma_oct으로 간격 스케일링 — 스케일 불변성)
        x_samp = cx_oct + sigma_oct * (cos_a * SC - sin_a * SR)   # (16,16)
        y_samp = cy_oct + sigma_oct * (sin_a * SC + cos_a * SR)

        valid = ((x_samp >= 0) & (x_samp < W - 1) &
                 (y_samp >= 0) & (y_samp < H - 1))

        if trilinear:
            # ④ Lowe 2004 §6.1: 쌍선형 보간으로 크기·방향 샘플링
            x0 = np.clip(np.floor(x_samp).astype(int), 0, W - 2)
            y0 = np.clip(np.floor(y_samp).astype(int), 0, H - 2)
            fx = np.clip(x_samp - x0, 0.0, 1.0)
            fy = np.clip(y_samp - y0, 0.0, 1.0)

            samp_mag = (mag_img[y0,     x0    ] * (1 - fx) * (1 - fy) +
                        mag_img[y0,     x0 + 1] * fx        * (1 - fy) +
                        mag_img[y0 + 1, x0    ] * (1 - fx) * fy        +
                        mag_img[y0 + 1, x0 + 1] * fx        * fy)

            # 각도 보간: sin/cos 별도 보간 후 atan2 — wrap-around 문제 없음
            cs = (cos_ang_img[y0,     x0    ] * (1 - fx) * (1 - fy) +
                  cos_ang_img[y0,     x0 + 1] * fx        * (1 - fy) +
                  cos_ang_img[y0 + 1, x0    ] * (1 - fx) * fy        +
                  cos_ang_img[y0 + 1, x0 + 1] * fx        * fy)
            ss_ = (sin_ang_img[y0,     x0    ] * (1 - fx) * (1 - fy) +
                   sin_ang_img[y0,     x0 + 1] * fx        * (1 - fy) +
                   sin_ang_img[y0 + 1, x0    ] * (1 - fx) * fy        +
                   sin_ang_img[y0 + 1, x0 + 1] * fx        * fy)
            samp_angle = np.arctan2(ss_, cs)

            weighted = (samp_mag * gauss_w0 * valid).ravel()
        else:
            # 강의 버전: nearest-neighbor, 가우시안 가중 없음
            xi = np.clip(np.round(x_samp).astype(int), 0, W - 1)
            yi = np.clip(np.round(y_samp).astype(int), 0, H - 1)
            samp_mag   = mag_img[yi, xi]
            samp_angle = ang_img[yi, xi]
            weighted   = (samp_mag * valid).ravel()

        # 그래디언트 각도를 kp 주방향 기준으로 보정
        rel_angle = (samp_angle - ang) % (2 * np.pi)
        bin_idx   = (rel_angle / bin_w_d).astype(int) % n_bins_d

        flat_desc = flat_cell * n_bins_d + bin_idx.ravel()   # → 128D 인덱스
        d = np.zeros(128)
        np.add.at(d, flat_desc, weighted)

        # 정규화
        n1 = np.linalg.norm(d)
        if n1 > 1e-10:
            d /= n1

        if clip_desc:
            # ⑥ Lowe 2004 §6.1: 조명 변화(선형 스케일)에 불변 — 0.2 clip 후 재정규화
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
    128-dim SIFT 기술자. 공개 API: sigma=1.5 고정, 플래그 없음(기본값).
    """
    if len(xy) == 0:
        return np.zeros((0, 128), np.float32)
    blurred  = gaussian_blur(img.astype(np.float64), 1.5)
    ss       = [[None, blurred]]
    sigmas   = np.full(len(xy), 1.5)
    oct_idxs = np.zeros(len(xy), int)
    s_idxs   = np.zeros(len(xy), int)
    return _describe_multi(ss, xy, angles, sigmas, oct_idxs, s_idxs, patch_size=patch_size)


def harris_sift(
    img: np.ndarray,
    harris_sigma: float = 1.0,
    harris_k: float = 0.05,
    harris_thresh: float = 1e-6,
    harris_nms: int = 5,
    desc_sigma: float = 1.5,
    rotate_grid: bool = False,
    ori_gauss: bool = False,
    ori_parabola: bool = False,
    trilinear: bool = False,
    multi_ori: bool = False,
    clip_desc: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Harris 검출 + SIFT 기술자 조합 (E1a용).

    Harris는 스케일 개념이 없으므로 고정 desc_sigma를 사용.
    기술자 플래그는 sift()와 동일하게 받는다.

    Returns
    -------
    xy   : (N, 2) float64
    desc : (N, 128) float32
    """
    from src.pano.harris import detect_harris
    xy_h, _ = detect_harris(img, harris_sigma, harris_k, harris_thresh, harris_nms)
    if len(xy_h) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)

    # Harris는 스케일 개념 없음 → desc_sigma 고정, pseudo scale_space 생성
    blurred   = gaussian_blur(img.astype(np.float64), desc_sigma)
    harris_ss = [[None, blurred]]   # scale_space[0][1] = blurred
    sigmas    = np.full(len(xy_h), desc_sigma)
    oct_idxs  = np.zeros(len(xy_h), int)
    s_idxs    = np.zeros(len(xy_h), int)

    xy_ori, angles_ori, sigmas_ori, oct_ori, s_ori = _assign_oris_multi(
        harris_ss, xy_h, sigmas, oct_idxs, s_idxs,
        multi_ori=multi_ori, ori_gauss=ori_gauss, ori_parabola=ori_parabola)

    if len(xy_ori) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)

    desc = _describe_multi(harris_ss, xy_ori, angles_ori, sigmas_ori, oct_ori, s_ori,
                           rotate_grid=rotate_grid, trilinear=trilinear,
                           clip_desc=clip_desc)
    return xy_ori, desc


def sift(
    img: np.ndarray,
    # ── 강의 버전 플래그 (강의 슬라이드에 명시) ──────────────────────────────
    rotate_grid: bool = False,   # 강의: 16×16 격자를 dominant orientation만큼 회전
    contrast_kps: bool = False,  # 강의: |DoG| < threshold인 약한 키포인트 제거
    # ── 논문 추가 플래그 (Lowe 2004 등, 강의 미포함) ─────────────────────────
    subpixel: bool = False,      # ② Brown & Lowe 2002: 서브픽셀·서브스케일 보정
    edge_kps: bool = False,      # ③ Lowe 2004 §4: 헤시안 비율로 엣지 키포인트 제거
    ori_gauss: bool = False,     # ⑤a Lowe 2004 §5: 방향 히스토그램 Gaussian 가중
    trilinear: bool = False,     # ④ Lowe 2004 §6.1: 쌍선형 보간 + 가우시안 가중
    multi_ori: bool = False,     # ⑤b Lowe 2004 §5: 복수 방향 (80% 이상 모든 피크)
    ori_parabola: bool = False,  # ⑤c Lowe 2004 §5: 파라볼라 보간으로 sub-bin 각도 추정
    clip_desc: bool = False,     # ⑥ Lowe 2004 §6.1: 기술자 0.2 clip 후 재정규화
    upsample: bool = False,      # ⑦ Lowe 2004 §3.3: 첫 옥타브를 2× 업샘플링
    n_octaves: int = 4,
    n_scales: int = 5,
    sigma0: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    SIFT 전체 파이프라인.

    기본값(모든 플래그=False): 강의 버전 — DoG 극값 검출, 단일 방향, 축정렬 기술자.
    플래그를 True로 설정하면 Lowe 2004 개선이 하나씩 추가된다.

    Returns
    -------
    xy   : (N, 2) float64  — (x=col, y=row)
    desc : (N, 128) float32
    """
    gray = img.astype(np.float64)

    if upsample:
        # ⑦ Lowe 2004 §3.3: 2× 업샘플 공간에서 검출 → 더 작은 특징 포착
        gray_proc = _upsample2x(gray)
        coord_div  = 2.0
    else:
        gray_proc = gray
        coord_div  = 1.0

    ss   = build_scale_space(gray_proc, n_octaves, n_scales, sigma0)
    dogs = dog(ss)
    xy_det, sigmas, oct_idxs, s_idxs = _find_extrema_with_info(
        dogs, subpixel=subpixel, contrast_kps=contrast_kps, edge_kps=edge_kps)

    if len(xy_det) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)

    # 방향 할당 (scale_space의 Gaussian blurred 이미지에서 gradient 계산)
    xy_ori, angles_ori, sigmas_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigmas, oct_idxs, s_idxs,
        multi_ori=multi_ori, ori_gauss=ori_gauss, ori_parabola=ori_parabola)

    if len(xy_ori) == 0:
        return np.zeros((0, 2), np.float64), np.zeros((0, 128), np.float32)

    # 기술자 계산 (scale_space의 Gaussian blurred 이미지에서 gradient 계산)
    desc = _describe_multi(ss, xy_ori, angles_ori, sigmas_ori, oct_ori, s_ori,
                           rotate_grid=rotate_grid, trilinear=trilinear,
                           clip_desc=clip_desc)

    if upsample and len(xy_ori) > 0:
        # 업샘플 공간 좌표 → 원본 공간으로 변환
        xy_ori = xy_ori / coord_div

    return xy_ori, desc
