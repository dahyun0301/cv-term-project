# sift_detect.py — 스케일 공간, DoG, 극값 탐색 (NumPy only)
# 참고: Lowe, D.G. (2004). Distinctive image features from scale-invariant keypoints.
#       IJCV 60(2), 91-110.  https://doi.org/10.1023/B:VISI.0000029664.99615.94
# 참고: Brown, M. & Lowe, D.G. (2002). Invariant features from interest point groups.
#       BMVC 2002.  (서브픽셀 보정 출처)
import numpy as np
from src.pano.filters import gaussian_blur, downsample_half


def _upsample2x(img: np.ndarray) -> np.ndarray:
    """
    2× 업샘플링 (NumPy 쌍선형 보간, cv2.resize 금지).

    구현 원리:
      출력 좌표 r, c를 원본 좌표 r/2, c/2에 매핑한 후
      바닥(floor) 좌표와 소수부로 쌍선형 가중합.
    옥타브 ⑦: 작은 특징을 검출하려면 첫 옥타브를 2× 고해상도 공간에서 시작해야 한다.
    (Lowe 2004 §3.3)

    Returns
    -------
    out : (2H, 2W) float64
    """
    img = img.astype(np.float64)
    h, w = img.shape
    # 출력 픽셀의 원본 좌표 (연속값)
    r = np.arange(2 * h) / 2.0          # (2H,)
    c = np.arange(2 * w) / 2.0          # (2W,)
    r0 = np.clip(np.floor(r).astype(int), 0, h - 2)
    c0 = np.clip(np.floor(c).astype(int), 0, w - 2)
    fr = r - r0                           # (2H,) 소수부
    fc = c - c0                           # (2W,)
    # 쌍선형 보간: 브로드캐스트로 (2H, 2W) 한 번에 계산
    out = ((1 - fr[:, None]) * (1 - fc[None, :]) * img[r0[:, None], c0[None, :]] +
           (1 - fr[:, None]) * fc[None, :]         * img[r0[:, None], (c0 + 1)[None, :]] +
           fr[:, None]        * (1 - fc[None, :]) * img[(r0 + 1)[:, None], c0[None, :]] +
           fr[:, None]        * fc[None, :]         * img[(r0 + 1)[:, None], (c0 + 1)[None, :]])
    return out


def build_scale_space(
    img: np.ndarray,
    n_octaves: int = 4,
    n_scales: int = 5,
    sigma0: float = 1.6,
    upsample: bool = False,
) -> list[list[np.ndarray]]:
    """
    가우시안 스케일 공간 구성.

    구조: n_octaves개 옥타브, 각 옥타브마다 (n_scales+3)개 블러 이미지
    - s+3개가 필요한 이유: s+2개 DoG → 경계 1개씩 제거 → 내부 s개 탐색
    - 증분 블러: sigma_total[i] = sigma0 * 2^(i/s)
      각 단계에서 추가 sigma_inc = sqrt(total[i]^2 - total[i-1]^2)
    - 옥타브 전환: Gaussian[n_scales]을 절반 크기로 줄여 다음 옥타브 첫 이미지로 사용

    upsample=True: ⑦ Lowe 2004 §3.3 — 첫 옥타브를 2× 업샘플 이미지에서 시작.
      sift()에서 _upsample2x로 img를 미리 처리해 전달하므로 이 함수는 그대로 동작.

    Returns
    -------
    scale_space : list of octaves, each = list of (n_scales+3) float64 arrays
    """
    cur = gaussian_blur(img.astype(np.float64), sigma0)
    scale_space = []
    for _ in range(n_octaves):
        octave_imgs = [cur]
        sigma_prev = sigma0
        for i in range(1, n_scales + 3):
            sigma_total = sigma0 * (2.0 ** (i / n_scales))
            sigma_inc = np.sqrt(max(sigma_total ** 2 - sigma_prev ** 2, 1e-12))
            cur = gaussian_blur(octave_imgs[-1], sigma_inc)
            octave_imgs.append(cur)
            sigma_prev = sigma_total
        scale_space.append(octave_imgs)
        # 다음 옥타브: index n_scales의 이미지를 절반으로 축소
        cur = downsample_half(octave_imgs[n_scales])
    return scale_space


def dog(scale_space: list[list[np.ndarray]]) -> list[list[np.ndarray]]:
    """
    DoG (Difference of Gaussians) 계산.

    DoG ≈ scale-normalized LoG의 근사: G(x,k*sigma) - G(x,sigma) ≈ (k-1)*sigma²*∇²G
    옥타브당 (n_scales+3)-1 = (n_scales+2)개 DoG 생성.

    Returns
    -------
    dogs : list of octaves, each = list of (n_scales+2) DoG arrays
    """
    return [
        [oct_imgs[i + 1] - oct_imgs[i] for i in range(len(oct_imgs) - 1)]
        for oct_imgs in scale_space
    ]


def _subpixel_refine(dogs_oct, s, r, c, max_iter=5):
    """
    Taylor 1차 전개로 서브픽셀 보정 (Brown & Lowe 2002; Lowe 2004 식 3).

    offset = -H^{-1} @ g 로 연속 공간의 극값 위치를 추정.
    offset이 0.5를 초과하는 차원이 있으면 위치 갱신 후 재반복.

    Returns (s, r, c, offset, D_hat) or None (범위 초과/수렴 실패)
    """
    n_dog = len(dogs_oct)
    H, W = dogs_oct[0].shape

    for _ in range(max_iter):
        if not (1 <= s < n_dog - 1 and 1 <= r < H - 1 and 1 <= c < W - 1):
            return None

        D, Dp, Dm = dogs_oct[s], dogs_oct[s + 1], dogs_oct[s - 1]

        # 3D 그래디언트 (중앙 차분)
        g = np.array([
            (D[r, c + 1]    - D[r, c - 1])    * 0.5,   # gx
            (D[r + 1, c]    - D[r - 1, c])    * 0.5,   # gy
            (Dp[r, c]       - Dm[r, c])       * 0.5,   # gs
        ])

        # 3D 헤시안 (중앙 차분)
        Dxx = D[r, c + 1] + D[r, c - 1] - 2 * D[r, c]
        Dyy = D[r + 1, c] + D[r - 1, c] - 2 * D[r, c]
        Dss = Dp[r, c]    + Dm[r, c]    - 2 * D[r, c]
        Dxy = (D[r+1,c+1] - D[r+1,c-1] - D[r-1,c+1] + D[r-1,c-1]) * 0.25
        Dxs = (Dp[r,c+1]  - Dp[r,c-1]  - Dm[r,c+1]  + Dm[r,c-1])  * 0.25
        Dys = (Dp[r+1,c]  - Dp[r-1,c]  - Dm[r+1,c]  + Dm[r-1,c])  * 0.25
        H3 = np.array([[Dxx, Dxy, Dxs],
                        [Dxy, Dyy, Dys],
                        [Dxs, Dys, Dss]])

        if abs(np.linalg.det(H3)) < 1e-12:
            return None

        offset = -np.linalg.solve(H3, g)   # (dx, dy, ds)
        D_hat  = D[r, c] + 0.5 * g @ offset

        if np.all(np.abs(offset) < 0.5):
            return s, r, c, offset, D_hat

        c += int(round(offset[0]))
        r += int(round(offset[1]))
        s += int(round(offset[2]))

    return None


def _find_extrema_with_info(
    dogs: list[list[np.ndarray]],
    contrast_thresh: float = None,
    edge_thresh: float = 10.0,
    subpixel: bool = False,
    contrast_kps: bool = False,
    edge_kps: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    DoG 3D 극값 탐색. xy, sigma, octave 인덱스, scale 인덱스를 함께 반환.

    contrast_thresh: None이면 이미지 범위·n_scales에 맞춰 자동 계산.
      Lowe 2004 기준값 0.03은 [0,1] 이미지, n_scales=3 가정.
      우리 이미지는 [0,255]이고 n_scales=5이므로:
        threshold = 0.03 × 255 × (2^(1/n_scales)-1) / (2^(1/3)-1)  ≈ 4.38

    플래그:
      subpixel=False    (강의 미포함): 이산 위치 그대로 사용
      subpixel=True     ② Brown & Lowe 2002: Taylor 전개 서브픽셀·서브스케일 보정
      contrast_kps=False (강의 버전): 모든 극값 통과
      contrast_kps=True  (강의 버전): |DoG| < threshold인 약한 키포인트 제거
      edge_kps=False    (강의 미포함): 엣지 필터 없음
      edge_kps=True     ③ Lowe 2004 §4: 헤시안 비율(r=10) 엣지 키포인트 제거

    Returns
    -------
    xy       : (N, 2) float64 — 원본 이미지 좌표 (x=col, y=row)
    sigmas   : (N,)  float64 — 키포인트별 절대 sigma 값
    oct_idxs : (N,)  int    — 옥타브 인덱스 (gradient 이미지 조회용)
    s_idxs   : (N,)  int    — scale 인덱스  (gradient 이미지 조회용)
    """
    n_scales   = len(dogs[0]) - 2   # dogs = n_scales+2 per octave

    if contrast_thresh is None:
        # Lowe's 0.03: [0,1] 이미지, n_scales=3 (k=2^(1/3))
        # 보정 ①: 이미지 범위 [0,255] → ×255
        # 보정 ②: n_scales=5이면 한 DoG 단계의 sigma 간격이 좁아져 DoG 절대값이 작아짐
        #         → (2^(1/n_scales)-1) / (2^(1/3)-1) 비율만큼 임계값도 낮춤
        k_ref = 2.0 ** (1.0 / 3) - 1.0            # ≈ 0.260  (n_scales=3 기준)
        k_cur = 2.0 ** (1.0 / n_scales) - 1.0     # ≈ 0.149  (n_scales=5)
        contrast_thresh = 0.03 * 255.0 * k_cur / k_ref   # ≈ 4.38 for n_scales=5

    edge_ratio = (edge_thresh + 1.0) ** 2 / edge_thresh

    all_xy, all_sigma, all_oct, all_s = [], [], [], []

    for oct_idx, dogs_oct in enumerate(dogs):
        scale = 2 ** oct_idx
        H, W  = dogs_oct[0].shape

        for s in range(1, len(dogs_oct) - 1):
            D, Dp, Dm = dogs_oct[s], dogs_oct[s + 1], dogs_oct[s - 1]
            center = D[1:-1, 1:-1]   # (H-2, W-2)

            # 벡터화: 26개 이웃 슬라이스와 center를 한꺼번에 비교
            strict_max = np.ones(center.shape, dtype=bool)
            strict_min = np.ones(center.shape, dtype=bool)
            for layer in (Dm, D, Dp):
                for dr in range(3):
                    for dc in range(3):
                        if layer is D and dr == 1 and dc == 1:
                            continue  # center 자신 건너뜀
                        nb = layer[dr:dr + H - 2, dc:dc + W - 2]
                        strict_max &= (center > nb)
                        strict_min &= (center < nb)

            candidates = np.argwhere(strict_max | strict_min)

            for rc in candidates:
                r0, c0 = int(rc[0]) + 1, int(rc[1]) + 1

                if subpixel:
                    # ② Brown & Lowe 2002: Taylor 전개로 서브픽셀 보정
                    result = _subpixel_refine(dogs_oct, s, r0, c0)
                    if result is None:
                        continue
                    sr, rr, cr, offset, D_hat = result

                    if contrast_kps:
                        # 강의 버전: |DoG| < threshold → 제거
                        if abs(D_hat) < contrast_thresh:
                            continue
                    if edge_kps:
                        # ③ Lowe 2004 §4: 헤시안 비율 엣지 필터
                        D2  = dogs_oct[sr]
                        if not (1 <= rr < H - 1 and 1 <= cr < W - 1):
                            continue
                        Dxx = D2[rr, cr + 1] + D2[rr, cr - 1] - 2 * D2[rr, cr]
                        Dyy = D2[rr + 1, cr] + D2[rr - 1, cr] - 2 * D2[rr, cr]
                        Dxy = (D2[rr+1,cr+1] - D2[rr+1,cr-1] -
                               D2[rr-1,cr+1] + D2[rr-1,cr-1]) * 0.25
                        tr2  = (Dxx + Dyy) ** 2
                        det2 = Dxx * Dyy - Dxy * Dxy
                        if det2 <= 0 or tr2 / det2 >= edge_ratio:
                            continue

                    x_orig    = (cr + offset[0]) * scale
                    y_orig    = (rr + offset[1]) * scale
                    sigma_abs = 1.6 * (2.0 ** (sr / n_scales)) * scale
                    _oct = oct_idx; _s = sr

                else:
                    # 이산 위치 그대로 사용
                    if contrast_kps:
                        # 강의 버전: |DoG| < threshold → 제거
                        if not (1 <= r0 < H - 1 and 1 <= c0 < W - 1):
                            continue
                        if abs(D[r0, c0]) < contrast_thresh:
                            continue
                    if edge_kps:
                        # ③ Lowe 2004 §4: 헤시안 비율 엣지 필터
                        if not (1 <= r0 < H - 1 and 1 <= c0 < W - 1):
                            continue
                        Dxx = D[r0, c0 + 1] + D[r0, c0 - 1] - 2 * D[r0, c0]
                        Dyy = D[r0 + 1, c0] + D[r0 - 1, c0] - 2 * D[r0, c0]
                        Dxy = (D[r0+1,c0+1] - D[r0+1,c0-1] -
                               D[r0-1,c0+1] + D[r0-1,c0-1]) * 0.25
                        tr2  = (Dxx + Dyy) ** 2
                        det2 = Dxx * Dyy - Dxy * Dxy
                        if det2 <= 0 or tr2 / det2 >= edge_ratio:
                            continue

                    x_orig    = c0 * scale
                    y_orig    = r0 * scale
                    sigma_abs = 1.6 * (2.0 ** (s / n_scales)) * scale
                    _oct = oct_idx; _s = s

                all_xy.append([x_orig, y_orig])
                all_sigma.append(sigma_abs)
                all_oct.append(_oct)
                all_s.append(_s)

    if not all_xy:
        return (np.zeros((0, 2), np.float64), np.zeros(0, np.float64),
                np.zeros(0, int), np.zeros(0, int))
    return (np.array(all_xy, np.float64), np.array(all_sigma, np.float64),
            np.array(all_oct, int), np.array(all_s, int))


def find_extrema(
    dogs: list[list[np.ndarray]],
    contrast_thresh: float = None,
    edge_thresh: float = 10.0,
    subpixel: bool = False,
    contrast_kps: bool = False,
    edge_kps: bool = False,
) -> np.ndarray:
    """
    DoG 극값(키포인트) 탐색. 공개 API.

    Returns
    -------
    xy : (N, 2) float64  — (x, y) = (col, row) 순서
    """
    xy, _, _, _ = _find_extrema_with_info(dogs, contrast_thresh, edge_thresh,
                                           subpixel=subpixel,
                                           contrast_kps=contrast_kps,
                                           edge_kps=edge_kps)
    return xy
