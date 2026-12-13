# experiments/diag_contrast.py — SIFT 저대비 임계값 진단
# 코드 수정 없이 분포와 등가 임계값만 측정.
# 실행: python experiments/diag_contrast.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_detect import build_scale_space, dog
from src.pano.match       import ratio_test_match
from test_pairs           import downscaled_copy, correct_matches

FRAME0_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                           'set1_take4', 'frame_000.jpg')

N_OCTAVES = 4
N_SCALES  = 5
SIGMA0    = 1.6


# ── (1) 밝기 범위 확인 ────────────────────────────────────────────────────────

def check_image_range(gray_uint8):
    # sift() 첫 줄: gray = img.astype(np.float64)  — 나누기 없음
    gray_f = gray_uint8.astype(np.float64)
    print("=" * 60)
    print("[1] SIFT에 입력되는 이미지 밝기 범위")
    print("=" * 60)
    print(f"  원본 dtype  : {gray_uint8.dtype}  "
          f"(min={int(gray_uint8.min())}, max={int(gray_uint8.max())})")
    print(f"  sift() 내부 : .astype(np.float64) 만 수행, 255 나누기 없음")
    print(f"  실제 범위   : [{gray_f.min():.1f}, {gray_f.max():.1f}]  "
          f"→ 0~255 (Lowe 2004의 0~1과 다름)")


# ── (2) 강의 버전 |DoG| 분포 ─────────────────────────────────────────────────

def find_extrema_with_dog(gray, n_octaves=N_OCTAVES, n_scales=N_SCALES, sigma0=SIGMA0):
    """
    강의 버전(subpixel=False, contrast_kps=False)으로 DoG 극값을 찾으면서
    각 키포인트의 |DoG| 값을 함께 기록한다.
    sift_detect._find_extrema_with_info를 수정하지 않고 여기서 복제.

    Returns: (xy, sigmas, absdog, scale_space, oct_idxs, s_idxs)
    """
    ss   = build_scale_space(gray.astype(np.float64), n_octaves, n_scales, sigma0)
    dogs = dog(ss)

    all_xy, all_sigma, all_absdog = [], [], []
    all_oct, all_s = [], []

    for oct_idx, dogs_oct in enumerate(dogs):
        scale = 2 ** oct_idx
        H, W  = dogs_oct[0].shape

        for s in range(1, len(dogs_oct) - 1):
            D, Dp, Dm = dogs_oct[s], dogs_oct[s + 1], dogs_oct[s - 1]
            center = D[1:-1, 1:-1]

            strict_max = np.ones(center.shape, dtype=bool)
            strict_min = np.ones(center.shape, dtype=bool)
            for layer in (Dm, D, Dp):
                for dr in range(3):
                    for dc in range(3):
                        if layer is D and dr == 1 and dc == 1:
                            continue
                        nb = layer[dr:dr + H - 2, dc:dc + W - 2]
                        strict_max &= (center > nb)
                        strict_min &= (center < nb)

            candidates = np.argwhere(strict_max | strict_min)
            for rc in candidates:
                r0, c0    = int(rc[0]) + 1, int(rc[1]) + 1
                sigma_abs = sigma0 * (2.0 ** (s / n_scales)) * scale
                all_xy.append([c0 * scale, r0 * scale])
                all_sigma.append(sigma_abs)
                all_absdog.append(abs(D[r0, c0]))
                all_oct.append(oct_idx)
                all_s.append(s)

    if not all_xy:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0), ss,
                np.zeros(0, int), np.zeros(0, int))
    return (np.array(all_xy, np.float64),
            np.array(all_sigma, np.float64),
            np.array(all_absdog, np.float64),
            ss,
            np.array(all_oct, int),
            np.array(all_s, int))


def show_dog_distribution(absdog):
    pcts = np.percentile(absdog, [0, 10, 50, 90, 100])
    print()
    print("=" * 60)
    print("[2] 강의 버전 키포인트의 |DoG| 분포")
    print("=" * 60)
    print(f"  키포인트 수 : {len(absdog)}")
    print(f"  최솟값      : {pcts[0]:.4f}")
    print(f"  10 백분위   : {pcts[1]:.4f}")
    print(f"  50 백분위   : {pcts[2]:.4f}")
    print(f"  90 백분위   : {pcts[3]:.4f}")
    print(f"  최댓값      : {pcts[4]:.4f}")
    return pcts


# ── (3) 등가 임계값 계산 ─────────────────────────────────────────────────────

def compute_equiv_thresh(n_scales_lowe=3, n_scales_ours=N_SCALES,
                         lowe_thresh=0.03, pixel_range=255.0):
    """
    DoG ≈ (k-1)σ²∇²G  (Lowe 2004 §4, 식 1)
    두 설정이 같은 ∇²G 환경이면 |DoG| 비율은 (k_ours-1)/(k_lowe-1) 이 된다.

    k = 2^(1/n_scales)  →  k-1 = 2^(1/n_scales) - 1
    """
    k_lowe = 2 ** (1.0 / n_scales_lowe) - 1   # ≈ 0.2599
    k_ours = 2 ** (1.0 / n_scales_ours) - 1   # ≈ 0.1487

    # Lowe's DoG 절대값 기준이 우리 설정으로 얼마인지:
    #   thresh_equiv = thresh_lowe × pixel_range × (k_ours / k_lowe)
    thresh_equiv = lowe_thresh * pixel_range * (k_ours / k_lowe)

    print()
    print("=" * 60)
    print("[3] Lowe 2004 기준 0.03의 우리 설정 등가값 계산")
    print("=" * 60)
    print(f"  Lowe   : 0~1,   n_scales={n_scales_lowe}  →  k-1={k_lowe:.4f}")
    print(f"  우리   : 0~255, n_scales={n_scales_ours}  →  k-1={k_ours:.4f}")
    print()
    print(f"  이미지 밝기 보정  : ×{pixel_range:.0f}")
    print(f"  n_scales 보정     : ×(k_ours/k_lowe) = ×({k_ours:.4f}/{k_lowe:.4f})")
    print(f"                    = ×{k_ours/k_lowe:.4f}")
    print()
    print(f"  등가 임계값       : 0.03 × {pixel_range:.0f} × {k_ours/k_lowe:.4f}")
    print(f"                    = {thresh_equiv:.2f}")
    print()
    print(f"  현재 코드의 contrast_thresh : 0.03")
    print(f"  → 현재 값은 등가 임계값의 {0.03/thresh_equiv:.3f}배 (약 {thresh_equiv/0.03:.0f}배 더 관대)")
    return thresh_equiv


# ── (4) 저대비 점 비율 — 2×·3× 축소 ─────────────────────────────────────────

def describe_at(ss, xy, sigmas, oct_idxs, s_idxs):
    """
    강의 버전 기술자 계산 (sift_desc._describe_multi 래퍼).
    방향은 단일 방향으로 먼저 구한 뒤 기술.
    """
    from src.pano.sift_desc import _assign_oris_multi, _describe_multi
    if len(xy) == 0:
        return np.zeros((0, 128), np.float32)
    xy_o, ang_o, sig_o, oct_o, s_o = _assign_oris_multi(
        ss, xy, sigmas, oct_idxs, s_idxs, multi_ori=False)
    if len(xy_o) == 0:
        return np.zeros((0, 128), np.float32)
    desc = _describe_multi(ss, xy_o, ang_o, sig_o, oct_o, s_o,
                           rotate_grid=False, trilinear=False, clip_desc=False)
    return xy_o, desc, sig_o   # multi-ori 없이 그대로 반환


def analyze_lowcontrast_in_matches(gray_orig, factor, thresh_equiv, label):
    """
    factor 배 축소본에 대해:
      - 강의 버전 SIFT로 |DoG| 포함 키포인트 검출
      - ratio_test_match
      - correct_matches 로 정답 판별
      - 각 매칭 키포인트의 |DoG| < thresh_equiv 비율을 정답/오답으로 나눠 보고
    """
    gray_small, T = downscaled_copy(gray_orig, factor)

    # 원본
    xy_a, sig_a, adog_a, ss_a, oct_a, s_a = find_extrema_with_dog(gray_orig)
    from src.pano.sift_desc import _assign_oris_multi, _describe_multi
    xy_ao, ang_ao, sig_ao, oct_ao, s_ao = _assign_oris_multi(
        ss_a, xy_a, sig_a, oct_a, s_a, multi_ori=False)
    desc_a = _describe_multi(ss_a, xy_ao, ang_ao, sig_ao, oct_ao, s_ao,
                             rotate_grid=False, trilinear=False, clip_desc=False)

    # 축소본
    xy_b, sig_b, adog_b, ss_b, oct_b, s_b = find_extrema_with_dog(gray_small)
    xy_bo, ang_bo, sig_bo, oct_bo, s_bo = _assign_oris_multi(
        ss_b, xy_b, sig_b, oct_b, s_b, multi_ori=False)
    desc_b = _describe_multi(ss_b, xy_bo, ang_bo, sig_bo, oct_bo, s_bo,
                             rotate_grid=False, trilinear=False, clip_desc=False)

    # 방향 할당 후 xy가 바뀔 수 있으므로 대응하는 |DoG|를 재매핑
    # xy_ao는 xy_a에서 나온 서브셋 — 인덱스로 매핑
    # _assign_oris_multi는 xy 순서를 보존하지만 일부를 drop할 수 있음
    # 간단하게: xy_ao의 각 점이 xy_a의 어느 인덱스인지 kd-tree 없이 최근접으로 매핑
    def remap_absdog(xy_orig, adog_orig, xy_new):
        """xy_new의 각 점에 대해 xy_orig에서 가장 가까운 |DoG| 값을 반환."""
        if len(xy_new) == 0 or len(xy_orig) == 0:
            return np.zeros(len(xy_new))
        dists = np.linalg.norm(xy_orig[:, None, :] - xy_new[None, :, :], axis=2)  # (N_orig, N_new)
        idx   = dists.argmin(axis=0)
        return adog_orig[idx]

    adog_ao = remap_absdog(xy_a, adog_a, xy_ao)
    adog_bo = remap_absdog(xy_b, adog_b, xy_bo)

    # 매칭
    matches = ratio_test_match(desc_a, desc_b, ratio=0.75)
    if len(matches) == 0:
        print(f"  {label}: 매칭 없음")
        return

    ok = correct_matches(xy_ao, xy_bo, matches, T, tol=2.0)

    # 매칭된 키포인트의 |DoG| 값
    adog_a_matched = adog_ao[matches[:, 0]]
    adog_b_matched = adog_bo[matches[:, 1]]
    # 한 쌍 중 하나라도 저대비면 저대비 쌍으로 간주
    low_a = adog_a_matched < thresh_equiv
    low_b = adog_b_matched < thresh_equiv
    low_pair = low_a | low_b

    n_total  = len(matches)
    n_ok     = int(ok.sum())
    n_ng     = n_total - n_ok

    # 정답 쌍 중 저대비 비율
    low_in_ok = low_pair[ok]
    low_in_ng = low_pair[~ok]

    r_ok = low_in_ok.mean() if n_ok > 0 else float('nan')
    r_ng = low_in_ng.mean() if n_ng > 0 else float('nan')

    # 추가: 개별 키포인트 |DoG| 분포 (매칭 참여 여부 무관, 전체)
    all_low = (adog_ao < thresh_equiv).mean()

    print(f"  {label}:")
    print(f"    전체 키포인트 중 |DoG|<{thresh_equiv:.2f} 비율 : {all_low:.1%}")
    print(f"    매칭 {n_total}쌍 (정답={n_ok}, 오답={n_ng})")
    print(f"    정답 쌍 중 저대비 포함 비율 : {r_ok:.1%}  ({int(low_in_ok.sum())}/{n_ok})")
    print(f"    오답 쌍 중 저대비 포함 비율 : {r_ng:.1%}  ({int(low_in_ng.sum())}/{n_ng})")
    return r_ok, r_ng


def run_lowcontrast_analysis(gray, thresh_equiv):
    print()
    print("=" * 60)
    print(f"[4] 저대비 점 비율 : 정답 vs 오답 (기준={thresh_equiv:.2f})")
    print(f"    강의 버전 SIFT (subpixel=False, contrast_kps=False, ratio=0.75)")
    print("=" * 60)
    for factor, lbl in [(2.0, "2× 축소"), (3.0, "3× 축소")]:
        analyze_lowcontrast_in_matches(gray, factor, thresh_equiv, lbl)


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    gray = cv2.imread(FRAME0_PATH, cv2.IMREAD_GRAYSCALE)
    assert gray is not None

    check_image_range(gray)

    print("\n  (DoG 극값 탐색 중, 잠시 기다려주세요...)")
    xy, sigmas, absdog, _, _, _ = find_extrema_with_dog(gray)
    show_dog_distribution(absdog)

    thresh_equiv = compute_equiv_thresh()

    run_lowcontrast_analysis(gray, thresh_equiv)


if __name__ == "__main__":
    main()
