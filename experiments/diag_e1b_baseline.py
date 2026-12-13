# experiments/diag_e1b_baseline.py
# baseline SIFT(전 플래그 OFF)에 대한 4가지 진단:
#   [1] 방향 추정 정확도 (회전본 쌍, ±10° 비율 + 디스크립터 거리)
#   [2] 방향이 애매한 점 비율 (2번째 봉우리 ≥ 80% 최고점)
#   [3] 축소본 오답의 성격 (저대비/엣지 비율, 정답 vs 오답)
#   [4] 축소본 디스크립터 안정성 (재검출 쌍 거리 vs 최근접 오답)
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import _assign_oris_multi, _describe_multi
from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info
from src.pano.filters import gradients as grad_fn
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, rotated_copy, correct_matches

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                       'set1_take4', 'frame_000.jpg')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b')
OUT_PATH = os.path.join(OUT_DIR, 'diag_baseline.txt')

N_OCT, N_SC, SIG0 = 4, 5, 1.6
CONTRAST_THR = 0.03
EDGE_THR     = 10.0
EDGE_RATIO   = (EDGE_THR + 1) ** 2 / EDGE_THR   # ≈ 12.1

os.makedirs(OUT_DIR, exist_ok=True)


# ── 내부 파이프라인 ──────────────────────────────────────────────────────────

def _baseline_pipeline(gray):
    """
    baseline SIFT: xy, desc, angles, sigmas 반환.
    sift(all_False)와 동일하되 angles/sigmas도 돌려준다.
    """
    gray = gray.astype(np.float64)
    ss   = build_scale_space(gray, N_OCT, N_SC, SIG0)
    dgs  = dog(ss)
    xy_det, sigs_det = _find_extrema_with_info(dgs, subpixel=False, contrast_kps=False, edge_kps=False)
    if len(xy_det) == 0:
        z2 = np.zeros((0, 2), np.float64)
        z1 = np.zeros(0,      np.float64)
        return z2, np.zeros((0, 128), np.float32), z1, z1
    xy_ori, ang_ori, sig_ori = _assign_oris_multi(gray, xy_det, sigs_det, multi_ori=False)
    desc = _describe_multi(gray, xy_ori, ang_ori, sig_ori,
                           rotate_grid=False, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori


def _quality_info(gray):
    """
    DoG 극값별 |DoG| 값과 헤시안 비율을 반환.
    결과는 baseline 검출 위치와 1px 이내에서 대응된다.
    """
    gray = gray.astype(np.float64)
    ss   = build_scale_space(gray, N_OCT, N_SC, SIG0)
    dgs  = dog(ss)

    xs, ys, dog_vals, hess_rs = [], [], [], []
    for oi, dogs_oct in enumerate(dgs):
        sc = 2 ** oi
        H, W = dogs_oct[0].shape
        for s in range(1, len(dogs_oct) - 1):
            D, Dm, Dp = dogs_oct[s], dogs_oct[s - 1], dogs_oct[s + 1]
            ctr = D[1:-1, 1:-1]
            mx = np.ones(ctr.shape, bool)
            mn = np.ones(ctr.shape, bool)
            for layer in (Dm, D, Dp):
                for dr in range(3):
                    for dc in range(3):
                        if layer is D and dr == 1 and dc == 1:
                            continue
                        nb = layer[dr:dr + H - 2, dc:dc + W - 2]
                        mx &= ctr > nb
                        mn &= ctr < nb
            for r0, c0 in np.argwhere(mx | mn) + 1:
                r0, c0 = int(r0), int(c0)
                dv = abs(D[r0, c0])
                if 1 <= r0 < H - 1 and 1 <= c0 < W - 1:
                    Dxx = D[r0, c0+1] + D[r0, c0-1] - 2*D[r0, c0]
                    Dyy = D[r0+1, c0] + D[r0-1, c0] - 2*D[r0, c0]
                    Dxy = (D[r0+1,c0+1] - D[r0+1,c0-1] -
                           D[r0-1,c0+1] + D[r0-1,c0-1]) * 0.25
                    det = Dxx*Dyy - Dxy**2
                    hr = (Dxx+Dyy)**2 / det if det > 0 else 1e9
                else:
                    hr = 1e9
                xs.append(c0 * sc); ys.append(r0 * sc)
                dog_vals.append(dv); hess_rs.append(hr)

    if not xs:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    xy_q  = np.column_stack([xs, ys])
    return xy_q, np.array(dog_vals), np.array(hess_rs)


def _lookup_quality(xy_target, xy_qual, dog_v, hess_r, tol=1.5):
    """
    xy_target의 각 점에 가장 가까운 xy_qual 점의 (|DoG|, 헤시안비율) 반환.
    tol 이내에 없으면 nan.
    """
    dog_out  = np.full(len(xy_target), np.nan)
    hess_out = np.full(len(xy_target), np.nan)
    for i, pt in enumerate(xy_target):
        d = np.linalg.norm(xy_qual - pt, axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol:
            dog_out[i]  = dog_v[j]
            hess_out[i] = hess_r[j]
    return dog_out, hess_out


def _find_reproj_pairs(xy_a, sig_a, desc_a, xy_b, sig_b, desc_b, T,
                        pos_tol=2.0, scale_tol=0.5):
    """
    T로 xy_a를 투영한 위치 근방(pos_tol px)에서 scale도 비슷한 쌍 탐색.
    scale_tol: |log2(sigma_b / (sigma_a * sx))| < scale_tol
    Returns (idx_a, idx_b).
    """
    sx = float(np.sqrt(T[0, 0]**2 + T[1, 0]**2))   # 1.0 for rotation, 1/f for downscale
    ph   = np.c_[xy_a, np.ones(len(xy_a))] @ T.T
    proj = ph[:, :2] / ph[:, 2:3]

    ia, ib = [], []
    for i in range(len(xy_a)):
        dists     = np.linalg.norm(xy_b - proj[i], axis=1)
        exp_sig_b = sig_a[i] * sx
        scale_ok  = np.abs(np.log2(sig_b / (exp_sig_b + 1e-12))) < scale_tol
        ok = (dists < pos_tol) & scale_ok
        js = np.where(ok)[0]
        if len(js) > 0:
            j = int(js[np.argmin(dists[js])])
            ia.append(i); ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def _ambiguous_ratio(gray, xy_det, sig_det):
    """
    각 kp의 방향 히스토그램에서 2번째 봉우리 ≥ 80% 최고점 비율.
    """
    gray = gray.astype(np.float64)
    H, W = gray.shape
    _, _, mag_img, ang_img = grad_fn(gray)

    n_bins = 36
    bin_w  = 2 * np.pi / n_bins
    ambig = total = 0

    for i in range(len(xy_det)):
        s  = float(sig_det[i])
        ws = 1.5 * s
        r  = max(int(round(3.0 * ws)), 1)
        cx, cy = xy_det[i, 0], xy_det[i, 1]
        ci, ri = int(round(cx)), int(round(cy))
        r0 = max(ri-r, 0); r1 = min(ri+r+1, H)
        c0 = max(ci-r, 0); c1 = min(ci+r+1, W)
        if r1 <= r0 or c1 <= c0:
            continue
        rr = np.arange(r0, r1) - ri
        cc = np.arange(c0, c1) - ci
        RR, CC = np.meshgrid(rr, cc, indexing='ij')
        gw = np.exp(-(RR**2 + CC**2) / (2*ws**2))
        a  = ang_img[r0:r1, c0:c1] % (2*np.pi)
        hist = np.zeros(n_bins)
        np.add.at(hist, (a / bin_w).astype(int) % n_bins, mag_img[r0:r1, c0:c1] * gw)
        pk = hist.max()
        if pk == 0:
            continue
        total += 1
        h2 = hist.copy()
        h2[np.argmax(h2)] = 0
        if h2.max() >= 0.8 * pk:
            ambig += 1

    return ambig / max(total, 1), total, ambig


# ════════════════════════════════════════════════════════════════════════════
# 메인
# ════════════════════════════════════════════════════════════════════════════

gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

lines = ["=" * 64,
         "베이스라인 SIFT(전 플래그 OFF) 진단  — frame_000.jpg",
         "=" * 64, ""]

print(lines[-2])

# ── 공통: frame0 파이프라인 ─────────────────────────────────────────────────
print("frame0 baseline 파이프라인 실행 중...")
xy0, desc0, ang0, sig0 = _baseline_pipeline(gray0)
print(f"  검출 kp: {len(xy0)}개")

# ── [2] 방향 애매함 (frame0) ─────────────────────────────────────────────────
print("  [2] 방향 히스토그램 계산 중...")
ambig_ratio, total_kp, ambig_kp = _ambiguous_ratio(gray0, xy0, sig0)

lines += [
    "[2] 방향이 애매한 점 비율 (frame0, 베이스라인)",
    f"    전체 kp={total_kp}개  2번째 봉우리 ≥80% = {ambig_kp}개 ({ambig_ratio:.1%})",
    "",
]
print(f"  → 애매한 kp: {ambig_kp}/{total_kp} = {ambig_ratio:.1%}")


# ── [1] 방향 추정 정확도 (회전본) ───────────────────────────────────────────
lines += ["[1] 방향 추정 정확도 (회전본 쌍, 베이스라인)",
          f"  {'각도':>5}  {'재검출쌍':>6}  {'±10°비율':>8}  {'중앙오차':>8}  {'desc거리평균':>12}"]

for deg in (15, 30, 90):
    img_rot, T = rotated_copy(gray0, deg)
    xy_r, desc_r, ang_r, sig_r = _baseline_pipeline(img_rot)

    ia, ib = _find_reproj_pairs(xy0, sig0, desc0, xy_r, sig_r, desc_r, T,
                                 pos_tol=2.0, scale_tol=0.5)
    if len(ia) == 0:
        lines.append(f"  {deg:>4}°  재검출 쌍 없음")
        continue

    # 방향 차이: 회전으로 angle이 얼마나 이동했는지
    diff = (ang_r[ib] - ang0[ia]) % (2 * np.pi)   # [0, 2π)
    exp_rad = np.deg2rad(deg)
    # 두 가지 부호 모두 시험 → 작은 오차 선택 (부호 규약 모호)
    err1 = np.abs(((diff - exp_rad)  + np.pi) % (2*np.pi) - np.pi)
    err2 = np.abs(((diff + exp_rad)  + np.pi) % (2*np.pi) - np.pi)
    errs = np.minimum(err1, err2)   # (K,) 라디안

    pct10 = float((np.rad2deg(errs) < 10).mean())
    med_err = float(np.rad2deg(np.median(errs)))

    # 디스크립터 거리 (재검출 쌍)
    desc_dists = np.linalg.norm(desc0[ia].astype(np.float64)
                                - desc_r[ib].astype(np.float64), axis=1)
    desc_avg = float(desc_dists.mean())

    lines.append(f"  {deg:>4}°  {len(ia):>6}쌍  {pct10:>8.1%}  {med_err:>7.1f}°  {desc_avg:>12.3f}")
    print(f"  [{deg}°] 쌍={len(ia)}, ±10%={pct10:.1%}, 중앙오차={med_err:.1f}°, desc거리={desc_avg:.3f}")

lines.append("")


# ── [3] 축소본 오답의 성격 ───────────────────────────────────────────────────
lines += ["[3] 축소본 오답의 성격 (저대비 |DoG|<0.03, 엣지 헤시안비율>10)",
          f"  {'배율':>4}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
          f"{'정답_저대비':>10}  {'정답_엣지':>9}  {'오답_저대비':>10}  {'오답_엣지':>9}"]

# frame0 quality 정보 (한 번 계산, 재사용)
print("  [3] frame0 quality 정보 계산 중...")
xy_q0, dv0, hr0 = _quality_info(gray0)
qd0, qh0 = _lookup_quality(xy0, xy_q0, dv0, hr0)

for factor in (2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    xy_ds, desc_ds, _, sig_ds = _baseline_pipeline(img_ds)

    # 매칭 & 정답/오답 분류
    matches = ratio_test_match(desc0, desc_ds)
    if len(matches) == 0:
        lines.append(f"  {factor:.0f}x  매칭 없음")
        continue
    ok = correct_matches(xy0, xy_ds, matches, T, tol=2.0)

    # source kp (frame0) quality
    src_idx = matches[:, 0]
    dog_src  = qd0[src_idx]
    hess_src = qh0[src_idx]

    def q_ratio(dog_v, hess_v, mask):
        m = mask & ~np.isnan(dog_v)
        if m.sum() == 0:
            return np.nan, np.nan
        low_c = (dog_v[m] < CONTRAST_THR).mean()
        edge  = (hess_v[m] > EDGE_RATIO).mean()
        return low_c, edge

    lc_ok,  ed_ok  = q_ratio(dog_src, hess_src, ok)
    lc_ng,  ed_ng  = q_ratio(dog_src, hess_src, ~ok)

    lines.append(
        f"  {factor:.0f}x  {len(matches):>5}  {ok.sum():>5}  {(~ok).sum():>5}  "
        f"  {lc_ok:>9.1%}  {ed_ok:>8.1%}  {lc_ng:>9.1%}  {ed_ng:>8.1%}"
    )
    print(f"  [{factor:.0f}x] 매칭={len(matches)}, 정답={ok.sum()}, 오답={(~ok).sum()} "
          f"| 오답_저대비={lc_ng:.1%} 오답_엣지={ed_ng:.1%}")

lines.append("")


# ── [4] 축소본 디스크립터 안정성 ────────────────────────────────────────────
lines += ["[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px + 스케일 체크)",
          f"  {'배율':>4}  {'재검출쌍':>6}  "
          f"{'true거리avg':>11}  {'true거리med':>11}  "
          f"{'wrong거리avg':>12}  {'wrong거리med':>12}  {'비율avg':>8}"]

for factor in (2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    xy_ds, desc_ds, _, sig_ds = _baseline_pipeline(img_ds)

    ia, ib = _find_reproj_pairs(xy0, sig0, desc0, xy_ds, sig_ds, desc_ds, T,
                                 pos_tol=2.0, scale_tol=0.5)
    if len(ia) == 0:
        lines.append(f"  {factor:.0f}x  재검출 쌍 없음")
        continue

    # 재검출 쌍의 디스크립터 거리
    true_dists = np.linalg.norm(
        desc0[ia].astype(np.float64) - desc_ds[ib].astype(np.float64), axis=1)

    # 각 kp_a[i]에 대해 가장 가까운 오답 kp_b (ib[i] 제외)
    ph   = np.c_[xy0[ia], np.ones(len(ia))] @ T.T
    proj = ph[:, :2] / ph[:, 2:3]
    wrong_dists = []
    for k, i in enumerate(ia):
        # 가장 가까운 오답 kp_b: proj[k]에서 가깝지만 ib[k]가 아닌 것
        all_d = np.linalg.norm(xy_ds - proj[k], axis=1)
        all_d[ib[k]] = np.inf    # 정답 제외
        nn_j = int(np.argmin(all_d))
        # 디스크립터 거리
        wd = np.linalg.norm(desc0[i].astype(np.float64)
                            - desc_ds[nn_j].astype(np.float64))
        wrong_dists.append(wd)
    wrong_dists = np.array(wrong_dists)

    # ratio = true_dist / wrong_dist (< 0.75 이면 ratio test 통과 가능)
    ratio = true_dists / (wrong_dists + 1e-12)

    lines.append(
        f"  {factor:.0f}x  {len(ia):>6}쌍  "
        f"  {true_dists.mean():>10.3f}  {np.median(true_dists):>10.3f}  "
        f"  {wrong_dists.mean():>11.3f}  {np.median(wrong_dists):>11.3f}  "
        f"  {ratio.mean():>7.3f}"
    )
    # 추가 분포 정보
    td90 = float(np.percentile(true_dists, 90))
    r75 = float((ratio < 0.75).mean())
    lines.append(
        f"       true거리 90th={td90:.3f}  ratio<0.75(통과가능) {r75:.1%}"
    )
    print(f"  [{factor:.0f}x] 재검출쌍={len(ia)}, true_dist avg={true_dists.mean():.3f}, "
          f"wrong_dist avg={wrong_dists.mean():.3f}, ratio avg={ratio.mean():.3f}")

lines.append("")

# ── 저장 ─────────────────────────────────────────────────────────────────────
out = "\n".join(lines)
print("\n" + "=" * 64)
print(out)
with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write(out + "\n")
print(f"\n저장: {OUT_PATH}")
