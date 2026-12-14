# experiments/diag_step2_edge_kps.py
# E1b step2(A안): step1(ori_gauss) vs step2(ori_gauss+edge_kps) 비교 평가
#
# 플래그 (명시):
#   step1: rotate_grid=True, contrast_kps=True, ori_gauss=True,
#           edge_kps=False, subpixel=False, trilinear=False,
#           multi_ori=False, clip_desc=False, upsample=False
#   step2: rotate_grid=True, contrast_kps=True, ori_gauss=True,
#           edge_kps=True,  subpixel=False, trilinear=False,
#           multi_ori=False, clip_desc=False, upsample=False
#
# [매칭] 6개 조건 × step1·step2
# [2] ambiguous orientation (step1·step2)
# [1] 방향 추정 ±10° (회전본 + 축소본, step1·step2)
# [3] 정답·오답 엣지 비율 (축소본 + 회전본, step1·step2)
# [30B] 30° 오답 원인 분류 (step1·step2)
# [4] 디스크립터 안정성 + nearest-wrong 분포 (step1·step2)
# [scale] sigma_b/sigma_a 분포 (step1·step2)
import os, sys, csv, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import _assign_oris_multi, _describe_multi
from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, rotated_copy, correct_matches

FRAME0  = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                        'set1_take4', 'frame_000.jpg')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise', 'step2_edge_kps')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 플래그 (명시적 열거) ──────────────────────────────────────────────────────
STEP1_FLAGS = dict(rotate_grid=True,  contrast_kps=True, ori_gauss=True,
                   edge_kps=False, subpixel=False, trilinear=False,
                   multi_ori=False, clip_desc=False, upsample=False)

STEP2_FLAGS = dict(rotate_grid=True,  contrast_kps=True, ori_gauss=True,
                   edge_kps=True,  subpixel=False, trilinear=False,
                   multi_ori=False, clip_desc=False, upsample=False)

N_OCT, N_SC, SIG0 = 4, 5, 1.6
_k_ref = 2.0 ** (1.0 / 3) - 1.0
_k_cur = 2.0 ** (1.0 / N_SC) - 1.0
CONTRAST_THR = 0.03 * 255.0 * _k_cur / _k_ref
EDGE_THR     = 10.0
EDGE_RATIO   = (EDGE_THR + 1) ** 2 / EDGE_THR   # ≈ 12.1


# ── 내부 파이프라인 ───────────────────────────────────────────────────────────

def _pipeline(gray, ori_gauss=False, edge_kps=False):
    """반환: xy, desc, ang, sig, ss, xy_det, sigs_det, oct_idxs, s_idxs"""
    g    = gray.astype(np.float64)
    ss   = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs  = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(
        dgs, subpixel=False, contrast_kps=True, edge_kps=edge_kps)
    if len(xy_det) == 0:
        z2 = np.zeros((0, 2)); z1 = np.zeros(0); zi = np.zeros(0, int)
        return z2, np.zeros((0, 128), np.float32), z1, z1, ss, z2, z1, zi, zi
    xy_ori, ang_ori, sig_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigs_det, oct_idxs, s_idxs, multi_ori=False, ori_gauss=ori_gauss)
    desc = _describe_multi(ss, xy_ori, ang_ori, sig_ori, oct_ori, s_ori,
                           rotate_grid=True, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori, ss, xy_det, sigs_det, oct_idxs, s_idxs


def _ambiguous_ratio(scale_space, xy_det, sig_det, oct_idxs, s_idxs, ori_gauss=False):
    """36-bin 히스토그램 2번째 봉우리 ≥ 80% 최고점 비율.
    scale_space[oct][s+1] 이미지, octave 좌표 반경 사용."""
    from src.pano.filters import gradients as grad_fn
    n_bins = 36
    bin_w  = 2 * np.pi / n_bins
    grad_cache = {}
    ambig = total = 0
    for i in range(len(xy_det)):
        oct_idx   = int(oct_idxs[i])
        s_idx     = int(s_idxs[i])
        sigma_abs = float(sig_det[i])
        oct_scale = 2.0 ** oct_idx
        sigma_oct = sigma_abs / oct_scale
        r = max(int(round(8.0 * sigma_oct)), 1)
        key = (oct_idx, s_idx)
        if key not in grad_cache:
            img = scale_space[oct_idx][s_idx + 1]
            _, _, mag_img, ang_img = grad_fn(img.astype(np.float64))
            grad_cache[key] = (mag_img, ang_img)
        mag_img, ang_img = grad_cache[key]
        Ho, Wo = mag_img.shape
        cx_oct = xy_det[i, 0] / oct_scale
        cy_oct = xy_det[i, 1] / oct_scale
        ci_oct = int(round(cx_oct));  ri_oct = int(round(cy_oct))
        r0 = max(ri_oct - r, 0);  r1 = min(ri_oct + r + 1, Ho)
        c0 = max(ci_oct - r, 0);  c1 = min(ci_oct + r + 1, Wo)
        if r1 <= r0 or c1 <= c0:
            continue
        mags = mag_img[r0:r1, c0:c1]
        angs = ang_img[r0:r1, c0:c1] % (2 * np.pi)
        if ori_gauss:
            sigma_w = 1.5 * sigma_oct
            rows = np.arange(r0, r1) - ri_oct
            cols = np.arange(c0, c1) - ci_oct
            RR, CC = np.meshgrid(rows, cols, indexing='ij')
            mags = mags * np.exp(-(RR**2 + CC**2) / (2 * sigma_w**2))
        hist = np.zeros(n_bins)
        np.add.at(hist, (angs / bin_w).astype(int) % n_bins, mags)
        pk = hist.max()
        if pk == 0:
            continue
        total += 1
        h2 = hist.copy();  h2[np.argmax(h2)] = 0
        if h2.max() >= 0.8 * pk:
            ambig += 1
    return ambig / max(total, 1), total, ambig


def _quality_info(gray):
    """DoG 극값별 헤시안 비율 (필터 없이 전체)."""
    gray = gray.astype(np.float64)
    ss   = build_scale_space(gray, N_OCT, N_SC, SIG0)
    dgs  = dog(ss)
    xs, ys, hess_rs = [], [], []
    for oi, dogs_oct in enumerate(dgs):
        sc = 2 ** oi
        H, W = dogs_oct[0].shape
        for s in range(1, len(dogs_oct) - 1):
            D, Dm, Dp = dogs_oct[s], dogs_oct[s - 1], dogs_oct[s + 1]
            ctr = D[1:-1, 1:-1]
            mx = mn = None
            for layer in (Dm, D, Dp):
                for dr in range(3):
                    for dc in range(3):
                        if layer is D and dr == 1 and dc == 1:
                            continue
                        nb = layer[dr:dr + H - 2, dc:dc + W - 2]
                        if mx is None:
                            mx = ctr > nb;  mn = ctr < nb
                        else:
                            mx &= ctr > nb;  mn &= ctr < nb
            for r0, c0 in np.argwhere(mx | mn) + 1:
                r0, c0 = int(r0), int(c0)
                if 1 <= r0 < H - 1 and 1 <= c0 < W - 1:
                    Dxx = D[r0, c0+1] + D[r0, c0-1] - 2*D[r0, c0]
                    Dyy = D[r0+1, c0] + D[r0-1, c0] - 2*D[r0, c0]
                    Dxy = (D[r0+1,c0+1]-D[r0+1,c0-1]-D[r0-1,c0+1]+D[r0-1,c0-1]) * 0.25
                    det = Dxx*Dyy - Dxy**2
                    hr  = (Dxx+Dyy)**2 / det if det > 0 else 1e9
                else:
                    hr = 1e9
                xs.append(c0 * sc);  ys.append(r0 * sc);  hess_rs.append(hr)
    if not xs:
        return np.zeros((0, 2)), np.zeros(0)
    return np.column_stack([xs, ys]), np.array(hess_rs)


def _lookup_hess(xy_target, xy_qual, hess_r, tol=1.5):
    out = np.full(len(xy_target), np.nan)
    for i, pt in enumerate(xy_target):
        d = np.linalg.norm(xy_qual - pt, axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol:
            out[i] = hess_r[j]
    return out


def _find_reproj_pairs(xy_a, sig_a, xy_b, sig_b, T, pos_tol=2.0, scale_tol=0.5):
    sx   = float(np.sqrt(T[0, 0]**2 + T[1, 0]**2))
    ph   = np.c_[xy_a, np.ones(len(xy_a))] @ T.T
    proj = ph[:, :2] / ph[:, 2:3]
    ia, ib = [], []
    for i in range(len(xy_a)):
        dists     = np.linalg.norm(xy_b - proj[i], axis=1)
        exp_sig_b = sig_a[i] * sx
        scale_ok  = np.abs(np.log2(sig_b / (exp_sig_b + 1e-12))) < scale_tol
        ok        = (dists < pos_tol) & scale_ok
        js        = np.where(ok)[0]
        if len(js) > 0:
            j = int(js[np.argmin(dists[js])])
            ia.append(i);  ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def q_ratio(hv, mask):
    m = mask & ~np.isnan(hv)
    return float((hv[m] > EDGE_RATIO).mean()) if m.sum() > 0 else float('nan')


def circ_err(diff_rad, exp_rad):
    e1 = np.abs(((diff_rad - exp_rad) + np.pi) % (2*np.pi) - np.pi)
    e2 = np.abs(((diff_rad + exp_rad) + np.pi) % (2*np.pi) - np.pi)
    return np.minimum(e1, e2)


# ════════════════════════════════════════════════════════════════════════════
# 메인
# ════════════════════════════════════════════════════════════════════════════

gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

SEP  = "=" * 76
SEP2 = "-" * 76

print("step1 / step2 파이프라인 실행 중 (frame0)...")
xy0_1, desc0_1, ang0_1, sig0_1, ss_1, xy_det_1, sigs_det_1, oct_1, s_1 = \
    _pipeline(gray0, ori_gauss=True, edge_kps=False)
xy0_2, desc0_2, ang0_2, sig0_2, ss_2, xy_det_2, sigs_det_2, oct_2, s_2 = \
    _pipeline(gray0, ori_gauss=True, edge_kps=True)
print(f"  step1 kps: {len(xy0_1)}  step2 kps: {len(xy0_2)}")

print("  quality 정보 계산 중...")
xy_q0, hr0  = _quality_info(gray0)
qh0_1       = _lookup_hess(xy0_1, xy_q0, hr0)
qh0_2       = _lookup_hess(xy0_2, xy_q0, hr0)

lines = [SEP,
         "step2(A안): step1(ori_gauss) vs step2(ori_gauss+edge_kps) — frame_000.jpg",
         f"  step1 플래그: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=F, 나머지=F",
         f"  step2 플래그: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, 나머지=F",
         f"  contrast_thresh={CONTRAST_THR:.2f}  edge_thresh(r=10, Tr²/Det)={EDGE_RATIO:.1f}",
         SEP, ""]
lines.append(f"frame0 kps  — step1(+ori_gauss): {len(xy0_1)}  step2(+edge_kps): {len(xy0_2)}")
lines.append("")

# ── [매칭] 6개 조건 × 2버전 ───────────────────────────────────────────────────
print("\n[매칭] 6개 조건 × step1·step2 비교")
hdr = (f"  {'조건':<12}  {'s1_kps_a':>8}  {'s2_kps_a':>8}  "
       f"{'s1_kps_b':>8}  {'s2_kps_b':>8}  "
       f"{'s1_m':>5}  {'s1_ok':>5}  {'s1_prec':>7}  "
       f"{'s2_m':>5}  {'s2_ok':>5}  {'s2_prec':>7}")
lines += ["[매칭] 6개 조건 비교 (step1 vs step2)", hdr, "  " + "-"*106]

conditions_ds  = [(f"{f:.1f}x 축소", *downscaled_copy(gray0, f)) for f in (1.5, 2.0, 3.0)]
conditions_rot = [(f"{a}deg 회전",   *rotated_copy(gray0, a))    for a in (15, 30, 90)]

csv_rows = []
# 각 조건에서 step1·step2 매칭 데이터를 저장 (후속 진단용)
match_cache = {}   # cname → (m1, ok1, ang_r1, xy_r1,  m2, ok2, ang_r2, xy_r2, T)

for group in (conditions_ds, conditions_rot):
    for cname, img_b, T in group:
        xy_b1, desc_b1, ang_b1, sig_b1, *_ = _pipeline(
            img_b, ori_gauss=True, edge_kps=False)
        xy_b2, desc_b2, ang_b2, sig_b2, *_ = _pipeline(
            img_b, ori_gauss=True, edge_kps=True)

        m1 = ratio_test_match(desc0_1, desc_b1)
        m2 = ratio_test_match(desc0_2, desc_b2)

        ok1 = correct_matches(xy0_1, xy_b1, m1, T) if len(m1) else np.zeros(0, bool)
        ok2 = correct_matches(xy0_2, xy_b2, m2, T) if len(m2) else np.zeros(0, bool)

        n_m1, n_o1, p1 = len(m1), int(ok1.sum()), ok1.mean() if len(ok1) else 0.0
        n_m2, n_o2, p2 = len(m2), int(ok2.sum()), ok2.mean() if len(ok2) else 0.0

        lines.append(
            f"  {cname:<12}  {len(xy0_1):>8}  {len(xy0_2):>8}  "
            f"{len(xy_b1):>8}  {len(xy_b2):>8}  "
            f"{n_m1:>5}  {n_o1:>5}  {p1:>7.1%}  "
            f"{n_m2:>5}  {n_o2:>5}  {p2:>7.1%}"
        )
        print(f"  {cname:<12}: step1={p1:.1%}({n_o1}/{n_m1})  step2={p2:.1%}({n_o2}/{n_m2})")
        csv_rows.append(('step1_ori_gauss',       cname, len(xy0_1), len(xy_b1), n_m1, n_o1, p1))
        csv_rows.append(('step2_ori_gauss_edge',  cname, len(xy0_2), len(xy_b2), n_m2, n_o2, p2))
        match_cache[cname] = (m1, ok1, ang_b1, xy_b1, m2, ok2, ang_b2, xy_b2, T)
    lines.append("")

csv_path = os.path.join(OUT_DIR, 'step2_matches.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['version', 'condition', 'kps_a', 'kps_b', 'matches', 'correct', 'precision'])
    for r in csv_rows:
        wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])

# ── [2] ambiguous orientation ─────────────────────────────────────────────────
print("\n[2] 방향 애매함 계산 중...")
ab1, tb1, nb1 = _ambiguous_ratio(ss_1, xy_det_1, sigs_det_1, oct_1, s_1, ori_gauss=True)
ab2, tb2, nb2 = _ambiguous_ratio(ss_2, xy_det_2, sigs_det_2, oct_2, s_2, ori_gauss=True)
lines += [SEP2,
          "[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)",
          f"  step1 : 전체 kp={tb1}  애매={nb1}  비율={ab1:.1%}",
          f"  step2 : 전체 kp={tb2}  애매={nb2}  비율={ab2:.1%}",
          ""]
print(f"  step1: {nb1}/{tb1} = {ab1:.1%}")
print(f"  step2: {nb2}/{tb2} = {ab2:.1%}")

# ── [1] 방향 추정 정확도 (회전본 + 축소본) ────────────────────────────────────
print("\n[1] 방향 추정 정확도 (회전본 + 축소본)")
lines += [SEP2,
          "[1] 방향 추정 정확도 (±10° / median 오차 / desc 거리 평균)",
          f"  {'조건':>10}  {'버전':>6}  {'재검출쌍':>8}  {'±10%':>7}  {'중앙오차':>8}  {'desc거리':>8}"]

for label, (deg_or_fac, is_rot) in [
    ("15°",  (15,  True)), ("30°",  (30,  True)), ("90°",  (90,  True)),
    ("1.5×", (1.5, False)), ("2.0×", (2.0, False)), ("3.0×", (3.0, False)),
]:
    if is_rot:
        img_b, T = rotated_copy(gray0, deg_or_fac)
        exp_r = np.deg2rad(deg_or_fac)
    else:
        img_b, T = downscaled_copy(gray0, deg_or_fac)
        exp_r = 0.0
    for vtag, xy0_v, desc0_v, ang0_v, sig0_v, og, ek in [
        ("step1", xy0_1, desc0_1, ang0_1, sig0_1, True,  False),
        ("step2", xy0_2, desc0_2, ang0_2, sig0_2, True,  True),
    ]:
        xy_b, desc_b, ang_b, sig_b, *_ = _pipeline(img_b, ori_gauss=og, edge_kps=ek)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_b, sig_b, T,
                                    pos_tol=2.0, scale_tol=0.5)
        if len(ia) == 0:
            lines.append(f"  {label:>10}  {vtag:>6}  재검출 쌍 없음")
            continue
        diff = (ang_b[ib] - ang0_v[ia]) % (2 * np.pi)
        errs = circ_err(diff, exp_r)
        pct10   = float((np.rad2deg(errs) < 10).mean())
        med_err = float(np.rad2deg(np.median(errs)))
        dd = np.linalg.norm(desc0_v[ia].astype(np.float64)
                            - desc_b[ib].astype(np.float64), axis=1)
        lines.append(f"  {label:>10}  {vtag:>6}  {len(ia):>8}쌍  "
                     f"{pct10:>7.1%}  {med_err:>7.1f}°  {dd.mean():>8.3f}")
        print(f"  [{label} {vtag}] 쌍={len(ia)}, ±10%={pct10:.1%}, 중앙={med_err:.1f}°, desc={dd.mean():.3f}")
lines.append("")

# ── [3] 정답·오답 엣지 비율 (축소본 + 회전본) ────────────────────────────────
print("\n[3] 엣지 비율 (축소본+회전본)")
lines += [SEP2,
          f"[3] 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f}, frame0 kp 기준)",
          f"  {'조건':>10}  {'버전':>6}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
          f"{'정답_엣지':>9}  {'오답_엣지':>9}"]

for cname in [f"{f:.1f}x 축소" for f in (1.5, 2.0, 3.0)] + \
             [f"{a}deg 회전" for a in (15, 30, 90)]:
    m1, ok1, _, _, m2, ok2, _, _, _ = match_cache[cname]
    for vtag, matches, ok, qh0 in [
        ("step1", m1, ok1, qh0_1),
        ("step2", m2, ok2, qh0_2),
    ]:
        hv = qh0[matches[:, 0]]
        ed_ok = q_ratio(hv, ok)
        ed_ng = q_ratio(hv, ~ok)
        fmt = lambda v: f"{v:.1%}" if not np.isnan(v) else "   nan%"
        lines.append(f"  {cname:>10}  {vtag:>6}  {len(matches):>5}  "
                     f"{ok.sum():>5}  {(~ok).sum():>5}  "
                     f"  {fmt(ed_ok):>9}  {fmt(ed_ng):>9}")
lines.append("")

# ── [30B] 30° 오답 세분화 ────────────────────────────────────────────────────
print("\n[30B] 30° 오답 세분화")
lines += [SEP2,
          "[30B] 30° 오답 세분화 (a) 방향 오차>10°  (b) 방향 OK·위치 오류",
          f"  {'버전':>6}  {'오답합':>6}  "
          f"{'(a)방향오차':>12}  {'(b)위치오류':>12}  {'(b)중 엣지':>10}"]

m1, ok1, ang_r1, xy_r1, m2, ok2, ang_r2, xy_r2, T30 = match_cache["30deg 회전"]
for vtag, matches, ok, ang_r, qh0 in [
    ("step1", m1, ok1, ang_r1, qh0_1),
    ("step2", m2, ok2, ang_r2, qh0_2),
]:
    ng = matches[~ok]
    if len(ng) == 0:
        lines.append(f"  {vtag:>6}  오답 없음")
        continue
    ang_a = ang0_1[ng[:, 0]] if vtag == "step1" else ang0_2[ng[:, 0]]
    ang_b = ang_r[ng[:, 1]]
    diff  = (ang_b - ang_a) % (2 * np.pi)
    err   = circ_err(diff, np.deg2rad(30))
    cat_a = np.rad2deg(err) > 10
    cat_b = ~cat_a
    hv_ng = qh0[ng[:, 0]]
    edge_b = q_ratio(hv_ng, cat_b)
    lines.append(f"  {vtag:>6}  {len(ng):>6}  "
                 f"  {cat_a.sum():>4}({cat_a.mean():>5.1%})  "
                 f"  {cat_b.sum():>4}({cat_b.mean():>5.1%})  "
                 f"  {edge_b:.1%}")
    print(f"  [{vtag}] 오답={len(ng)}, (a)={cat_a.sum()}({cat_a.mean():.1%}), "
          f"(b)={cat_b.sum()}({cat_b.mean():.1%}), (b)엣지={edge_b:.1%}")
lines.append("")

# ── [4] 디스크립터 안정성 (축소본) ────────────────────────────────────────────
print("\n[4] 디스크립터 안정성 (1.5/2/3×)")
lines += [SEP2,
          "[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px, scale_tol=0.5)",
          f"  {'배율':>5}  {'버전':>6}  {'쌍':>5}  "
          f"{'true_avg':>8}  {'true_med':>8}  {'wrong_avg':>9}  {'wrong_med':>9}  "
          f"{'ratio_avg':>9}  {'r<0.75':>7}"]

wrong_dist_all = {}
for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    wrong_dist_all[factor] = {}
    for vtag, xy0_v, desc0_v, sig0_v, og, ek in [
        ("step1", xy0_1, desc0_1, sig0_1, True, False),
        ("step2", xy0_2, desc0_2, sig0_2, True, True),
    ]:
        xy_ds, desc_ds, _, sig_ds, *_ = _pipeline(img_ds, ori_gauss=og, edge_kps=ek)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                    pos_tol=2.0, scale_tol=0.5)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}×  {vtag:>6}  재검출 쌍 없음")
            wrong_dist_all[factor][vtag] = np.zeros(0)
            continue
        td = np.linalg.norm(desc0_v[ia].astype(np.float64)
                            - desc_ds[ib].astype(np.float64), axis=1)
        ph   = np.c_[xy0_v[ia], np.ones(len(ia))] @ T.T
        proj = ph[:, :2] / ph[:, 2:3]
        wd   = []
        for k, i in enumerate(ia):
            all_d = np.linalg.norm(xy_ds - proj[k], axis=1)
            all_d[ib[k]] = np.inf
            nn_j = int(np.argmin(all_d))
            wd.append(np.linalg.norm(desc0_v[i].astype(np.float64)
                                     - desc_ds[nn_j].astype(np.float64)))
        wd = np.array(wd)
        ratio = td / (wd + 1e-12)
        r75 = float((ratio < 0.75).mean())
        wrong_dist_all[factor][vtag] = wd
        lines.append(f"  {factor:.1f}×  {vtag:>6}  {len(ia):>5}쌍  "
                     f"{td.mean():>8.3f}  {np.median(td):>8.3f}  "
                     f"{wd.mean():>9.3f}  {np.median(wd):>9.3f}  "
                     f"{ratio.mean():>9.3f}  {r75:>7.1%}")
        print(f"  [{factor:.1f}× {vtag}] 쌍={len(ia)}, true avg={td.mean():.3f}, "
              f"wrong avg={wd.mean():.3f}, r<0.75={r75:.1%}")

lines.append("")
lines += ["[4b] nearest-wrong descriptor 거리 분포",
          f"  {'배율':>5}  {'버전':>6}  {'<0.5':>6}  {'0.5-0.75':>8}  "
          f"{'0.75-1.0':>8}  {'1.0-1.5':>7}  {'>1.5':>5}"]
for factor in (1.5, 2.0, 3.0):
    for vtag in ("step1", "step2"):
        wd = wrong_dist_all[factor].get(vtag, np.zeros(0))
        if len(wd) == 0:
            continue
        b = [(wd<0.5).mean(), ((wd>=0.5)&(wd<0.75)).mean(),
             ((wd>=0.75)&(wd<1.0)).mean(), ((wd>=1.0)&(wd<1.5)).mean(),
             (wd>=1.5).mean()]
        lines.append(f"  {factor:.1f}×  {vtag:>6}  "
                     f"{b[0]:>6.1%}  {b[1]:>8.1%}  {b[2]:>8.1%}  {b[3]:>7.1%}  {b[4]:>5.1%}")
lines.append("")

# ── [scale] sigma_b/sigma_a 분포 ─────────────────────────────────────────────
print("\n[scale] sigma 비율 분포 조사")
lines += [SEP2,
          "[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0, 위치만 필터)",
          f"  {'배율':>5}  {'버전':>6}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
          f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}"]

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    for vtag, xy0_v, sig0_v, og, ek in [
        ("step1", xy0_1, sig0_1, True, False),
        ("step2", xy0_2, sig0_2, True, True),
    ]:
        xy_ds, _, _, sig_ds, *_ = _pipeline(img_ds, ori_gauss=og, edge_kps=ek)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                    pos_tol=2.0, scale_tol=2.0)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}×  {vtag:>6}  쌍 없음")
            continue
        ratios = sig_ds[ib] / sig0_v[ia]
        exp  = 1.0 / factor
        band = 0.1 * exp
        lo   = (ratios < exp - band).mean()
        mid  = ((ratios >= exp - band) & (ratios <= exp + band)).mean()
        hi   = (ratios > exp + band).mean()
        lines.append(f"  {factor:.1f}×  {vtag:>6}  {len(ia):>5}쌍  {exp:>6.3f}  "
                     f"{ratios.mean():>6.3f}  {np.median(ratios):>6.3f}  {ratios.std():>5.3f}  "
                     f"{lo:>10.1%}  {mid:>9.1%}  {hi:>10.1%}")
        ur, uc = np.unique(np.round(ratios, 3), return_counts=True)
        ti  = np.argsort(-uc)[:6]
        top = "  ".join(f"{ur[i]:.3f}({uc[i]})" for i in ti)
        lines.append(f"       주요 비율값: {top}")
        print(f"  [{factor:.1f}× {vtag}] 쌍={len(ia)}, mean={ratios.mean():.3f}, ±10%={mid:.1%}")
lines.append("")

# ── 저장 ─────────────────────────────────────────────────────────────────────
txt_path = os.path.join(OUT_DIR, 'diag.txt')
out      = "\n".join(lines)
print("\n" + SEP)
print(out)
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write(out + "\n")
print(f"\n저장: {txt_path}")
print(f"저장: {csv_path}")
