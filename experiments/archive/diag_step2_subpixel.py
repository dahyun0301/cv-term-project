# experiments/diag_step2_subpixel.py
# E1b step2: step1(edge_kps) + subpixel=True 비교 평가
#   step1 vs step2 나란히:
#   [매칭] 6개 조건 × 2버전
#   [1] 방향 추정 정확도 (회전본 쌍, ±10° / median / desc distance)
#   [2] ambiguous orientation 비율
#   [3] 오답 엣지 비율
#   [4] descriptor distance / nearest-wrong / ratio<0.75
#   [4b] nearest-wrong 거리 분포
#   [scale] sigma_b/sigma_a 분포
import os, sys, csv, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import sift, _assign_oris_multi, _describe_multi
from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info
from src.pano.filters import gradients as grad_fn
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, rotated_copy, correct_matches

FRAME0  = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                        'set1_take4', 'frame_000.jpg')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise', 'step2_subpixel')
os.makedirs(OUT_DIR, exist_ok=True)

# step1: edge_kps만 추가, subpixel=False
STEP1 = dict(rotate_grid=True, contrast_kps=True, ori_gauss=False,
             subpixel=False, edge_kps=True, trilinear=False,
             multi_ori=False, clip_desc=False, upsample=False)

# step2: edge_kps + subpixel
STEP2 = dict(rotate_grid=True, contrast_kps=True, ori_gauss=False,
             subpixel=True, edge_kps=True, trilinear=False,
             multi_ori=False, clip_desc=False, upsample=False)

N_OCT, N_SC, SIG0 = 4, 5, 1.6
_k_ref = 2.0 ** (1.0 / 3) - 1.0
_k_cur = 2.0 ** (1.0 / N_SC) - 1.0
CONTRAST_THR = 0.03 * 255.0 * _k_cur / _k_ref
EDGE_THR     = 10.0
EDGE_RATIO   = (EDGE_THR + 1) ** 2 / EDGE_THR


def _pipeline(gray, subpixel=False, edge_kps=True):
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(dgs, subpixel=subpixel,
                                                                   contrast_kps=True, edge_kps=edge_kps)
    if len(xy_det) == 0:
        return (np.zeros((0,2),np.float64), np.zeros((0,128),np.float32),
                np.zeros(0,np.float64), np.zeros(0,np.float64))
    xy_ori, ang_ori, sig_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigs_det, oct_idxs, s_idxs, multi_ori=False, ori_gauss=False)
    desc = _describe_multi(ss, xy_ori, ang_ori, sig_ori, oct_ori, s_ori,
                           rotate_grid=True, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori


def _quality_info(gray):
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xs, ys, hess_rs = [], [], []
    for oi, dogs_oct in enumerate(dgs):
        sc = 2 ** oi
        H, W = dogs_oct[0].shape
        for s in range(1, len(dogs_oct) - 1):
            D, Dm, Dp = dogs_oct[s], dogs_oct[s-1], dogs_oct[s+1]
            ctr = D[1:-1, 1:-1]
            mx = mn = None
            for layer in (Dm, D, Dp):
                for dr in range(3):
                    for dc in range(3):
                        if layer is D and dr == 1 and dc == 1:
                            continue
                        nb = layer[dr:dr+H-2, dc:dc+W-2]
                        if mx is None:
                            mx = ctr > nb; mn = ctr < nb
                        else:
                            mx &= ctr > nb; mn &= ctr < nb
            for r0, c0 in np.argwhere(mx | mn) + 1:
                r0, c0 = int(r0), int(c0)
                if 1 <= r0 < H-1 and 1 <= c0 < W-1:
                    Dxx = D[r0,c0+1]+D[r0,c0-1]-2*D[r0,c0]
                    Dyy = D[r0+1,c0]+D[r0-1,c0]-2*D[r0,c0]
                    Dxy = (D[r0+1,c0+1]-D[r0+1,c0-1]-D[r0-1,c0+1]+D[r0-1,c0-1])*0.25
                    det = Dxx*Dyy - Dxy**2
                    hr = (Dxx+Dyy)**2/det if det > 0 else 1e9
                else:
                    hr = 1e9
                xs.append(c0*sc); ys.append(r0*sc); hess_rs.append(hr)
    if not xs:
        return np.zeros((0,2)), np.zeros(0)
    return np.column_stack([xs, ys]), np.array(hess_rs)


def _lookup_hess(xy_target, xy_qual, hess_r, tol=1.5):
    out = np.full(len(xy_target), np.nan)
    for i, pt in enumerate(xy_target):
        d = np.linalg.norm(xy_qual - pt, axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol:
            out[i] = hess_r[j]
    return out


def _detect_pipeline(gray, subpixel=False, edge_kps=True):
    """[2] 진단 전용: scale_space + 검출 단계 키포인트만 반환 (방향 할당 없음)."""
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(
        dgs, subpixel=subpixel, contrast_kps=True, edge_kps=edge_kps)
    return ss, xy_det, sigs_det, oct_idxs, s_idxs


def _ambiguous_ratio(scale_space, xy_det, sig_det, oct_idxs, s_idxs, ori_gauss=False):
    """방향 히스토그램 2번째 봉우리 ≥ 80% 최고점 비율.
    _assign_oris_multi와 동일 조건: scale_space[oct][s+1] 이미지, octave 좌표 반경."""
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
        ci_oct = int(round(cx_oct))
        ri_oct = int(round(cy_oct))
        r0 = max(ri_oct - r, 0); r1 = min(ri_oct + r + 1, Ho)
        c0 = max(ci_oct - r, 0); c1 = min(ci_oct + r + 1, Wo)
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
        h2 = hist.copy()
        h2[np.argmax(h2)] = 0
        if h2.max() >= 0.8 * pk:
            ambig += 1
    return ambig / max(total, 1), total, ambig


def _find_reproj_pairs(xy_a, sig_a, xy_b, sig_b, T, pos_tol=2.0, scale_tol=0.5):
    sx  = float(np.sqrt(T[0,0]**2 + T[1,0]**2))
    ph  = np.c_[xy_a, np.ones(len(xy_a))] @ T.T
    proj = ph[:,:2] / ph[:,2:3]
    ia, ib = [], []
    for i in range(len(xy_a)):
        dists = np.linalg.norm(xy_b - proj[i], axis=1)
        exp_sig_b = sig_a[i]*sx
        scale_ok = np.abs(np.log2(sig_b/(exp_sig_b+1e-12))) < scale_tol
        ok = (dists < pos_tol) & scale_ok
        js = np.where(ok)[0]
        if len(js) > 0:
            j = int(js[np.argmin(dists[js])])
            ia.append(i); ib.append(j)
    return np.array(ia,int), np.array(ib,int)


# ══════════════════════════════════════════════════════════════════════════════
print("파이프라인 실행 중...")
gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

xy0_1, desc0_1, ang0_1, sig0_1 = _pipeline(gray0, subpixel=False, edge_kps=True)
xy0_2, desc0_2, ang0_2, sig0_2 = _pipeline(gray0, subpixel=True,  edge_kps=True)
print(f"  step1 kps : {len(xy0_1)}")
print(f"  step2 kps : {len(xy0_2)}")

xy_q0, hr0 = _quality_info(gray0)
qh0_1 = _lookup_hess(xy0_1, xy_q0, hr0)
qh0_2 = _lookup_hess(xy0_2, xy_q0, hr0)

SEP  = "=" * 72
SEP2 = "-" * 72

lines = [SEP,
         "step1(+edge_kps) vs step2(+edge_kps +subpixel) — frame_000.jpg",
         f"contrast_thresh={CONTRAST_THR:.2f}  edge_thresh={EDGE_THR}",
         f"  ※ subpixel=True일 때 contrast threshold는 Taylor 보정 후 D_hat 값으로 판단",
         SEP, ""]

print(lines[1])

# ── [매칭] 6개 조건 ───────────────────────────────────────────────────────────
print("\n[매칭] 6개 조건")
hdr = (f"  {'조건':<12}  "
       f"{'kps_a1':>6}  {'kps_a2':>6}  {'kps_b1':>6}  {'kps_b2':>6}  "
       f"{'m1':>5}  {'ok1':>5}  {'prec1':>7}  "
       f"{'m2':>5}  {'ok2':>5}  {'prec2':>7}")
lines += ["[매칭] 6개 조건 (step1 vs step2)", hdr, "  " + "-"*96]

csv_rows = []
conditions_ds  = [(f"{f:.1f}x 축소", *downscaled_copy(gray0, f)) for f in (1.5, 2.0, 3.0)]
conditions_rot = [(f"{a}deg 회전",   *rotated_copy(gray0, a))    for a in (15, 30, 90)]

for group in (conditions_ds, conditions_rot):
    for cname, img_b, T in group:

        xy_b1, desc_b1 = sift(img_b, **STEP1)
        xy_b2, desc_b2 = sift(img_b, **STEP2)

        m1 = ratio_test_match(desc0_1, desc_b1)
        m2 = ratio_test_match(desc0_2, desc_b2)

        ok1 = correct_matches(xy0_1, xy_b1, m1, T) if len(m1) else np.zeros(0,bool)
        ok2 = correct_matches(xy0_2, xy_b2, m2, T) if len(m2) else np.zeros(0,bool)

        n_m1, n_ok1, pr1 = len(m1), int(ok1.sum()), ok1.mean() if len(ok1) else 0.0
        n_m2, n_ok2, pr2 = len(m2), int(ok2.sum()), ok2.mean() if len(ok2) else 0.0

        row = (f"  {cname:<12}  "
               f"{len(xy0_1):>6}  {len(xy0_2):>6}  {len(xy_b1):>6}  {len(xy_b2):>6}  "
               f"{n_m1:>5}  {n_ok1:>5}  {pr1:>7.1%}  "
               f"{n_m2:>5}  {n_ok2:>5}  {pr2:>7.1%}")
        lines.append(row)
        print(f"  {cname:<12}: step1={pr1:.1%}({n_ok1}/{n_m1})  step2={pr2:.1%}({n_ok2}/{n_m2})")
        csv_rows.append(('step1', cname, len(xy0_1), len(xy_b1), n_m1, n_ok1, pr1))
        csv_rows.append(('step2', cname, len(xy0_2), len(xy_b2), n_m2, n_ok2, pr2))

    lines.append("")

lines.append(f"  kps_a1/a2 = frame_a kp 수 (step1/step2)  "
             f"kps_b1/b2 = frame_b kp 수  m=매칭  ok=정답")

csv_path = os.path.join(OUT_DIR, 'step2_matches.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['version','condition','kps_a','kps_b','matches','correct','precision'])
    for r in csv_rows:
        wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])

# ── [2] ambiguous orientation ─────────────────────────────────────────────────
print("\n[2] 방향 애매함 계산 중...")
ss_d1, xy_det_1, sigs_d1, oct_d1, s_d1 = _detect_pipeline(gray0, subpixel=False, edge_kps=True)
ss_d2, xy_det_2, sigs_d2, oct_d2, s_d2 = _detect_pipeline(gray0, subpixel=True,  edge_kps=True)
ab1, tb1, nb1 = _ambiguous_ratio(ss_d1, xy_det_1, sigs_d1, oct_d1, s_d1)
ab2, tb2, nb2 = _ambiguous_ratio(ss_d2, xy_det_2, sigs_d2, oct_d2, s_d2)
lines += ["", SEP2,
          "[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)",
          f"  step1 : 전체 kp={tb1}  애매={nb1}  비율={ab1:.1%}",
          f"  step2 : 전체 kp={tb2}  애매={nb2}  비율={ab2:.1%}",
          ""]
print(f"  step1: {nb1}/{tb1} = {ab1:.1%}")
print(f"  step2: {nb2}/{tb2} = {ab2:.1%}")

# ── [1] 방향 추정 정확도 (회전본) ─────────────────────────────────────────────
print("\n[1] 방향 추정 정확도")
lines += [SEP2,
          "[1] 방향 추정 정확도 (회전본 쌍, ±10° / median 오차 / desc distance 평균)",
          f"  {'각도':>5}  {'버전':>6}  {'재검출쌍':>8}  {'±10°비율':>8}  {'중앙오차':>8}  {'desc거리평균':>12}"]

for deg in (15, 30, 90):
    img_rot, T = rotated_copy(gray0, deg)
    for label, xy0_v, desc0_v, ang0_v, sig0_v, sp in [
        ("step1", xy0_1, desc0_1, ang0_1, sig0_1, False),
        ("step2", xy0_2, desc0_2, ang0_2, sig0_2, True),
    ]:
        xy_r, desc_r, ang_r, sig_r = _pipeline(img_rot, subpixel=sp, edge_kps=True)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_r, sig_r, T, pos_tol=2.0, scale_tol=0.5)
        if len(ia) == 0:
            lines.append(f"  {deg:>4}°  {label:>6}  재검출 쌍 없음")
            continue
        diff  = (ang_r[ib] - ang0_v[ia]) % (2*np.pi)
        exp_r = np.deg2rad(deg)
        err1  = np.abs(((diff - exp_r) + np.pi) % (2*np.pi) - np.pi)
        err2  = np.abs(((diff + exp_r) + np.pi) % (2*np.pi) - np.pi)
        errs  = np.minimum(err1, err2)
        pct10   = float((np.rad2deg(errs) < 10).mean())
        med_err = float(np.rad2deg(np.median(errs)))
        dd = np.linalg.norm(desc0_v[ia].astype(np.float64)
                            - desc_r[ib].astype(np.float64), axis=1)
        lines.append(f"  {deg:>4}°  {label:>6}  {len(ia):>8}쌍  "
                     f"{pct10:>8.1%}  {med_err:>7.1f}°  {dd.mean():>12.3f}")
        print(f"  [{deg}° {label}] 쌍={len(ia)}, ±10°={pct10:.1%}, 중앙오차={med_err:.1f}°, desc={dd.mean():.3f}")

lines.append("")

# ── [3] 오답 엣지 비율 ────────────────────────────────────────────────────────
print("\n[3] 오답 엣지 비율")
lines += [SEP2,
          f"[3] 축소본 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f})",
          f"  {'배율':>4}  {'버전':>6}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
          f"{'정답_엣지':>9}  {'오답_엣지':>9}"]

def q_ratio(hv, mask):
    m = mask & ~np.isnan(hv)
    if m.sum() == 0:
        return float('nan')
    return float((hv[m] > EDGE_RATIO).mean())

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    for label, xy0_v, desc0_v, qh0_v, flags in [
        ("step1", xy0_1, desc0_1, qh0_1, STEP1),
        ("step2", xy0_2, desc0_2, qh0_2, STEP2),
    ]:
        xy_ds, desc_ds = sift(img_ds, **flags)
        matches = ratio_test_match(desc0_v, desc_ds)
        if len(matches) == 0:
            lines.append(f"  {factor:.1f}x  {label:>6}  매칭 없음")
            continue
        ok = correct_matches(xy0_v, xy_ds, matches, T, tol=2.0)
        hv = qh0_v[matches[:,0]]
        ed_ok = q_ratio(hv, ok)
        ed_ng = q_ratio(hv, ~ok)
        nan_s = lambda v: f"{v:.1%}" if not np.isnan(v) else "   nan%"
        lines.append(f"  {factor:.1f}x  {label:>6}  {len(matches):>5}  {ok.sum():>5}  {(~ok).sum():>5}  "
                     f"  {nan_s(ed_ok):>9}  {nan_s(ed_ng):>9}")
        print(f"  [{factor:.1f}x {label}] 매칭={len(matches)}, ok={ok.sum()}, ng={(~ok).sum()} "
              f"| 정답_엣지={nan_s(ed_ok)} 오답_엣지={nan_s(ed_ng)}")

lines.append("")

# ── [4] 디스크립터 안정성 ─────────────────────────────────────────────────────
print("\n[4] 디스크립터 안정성")
lines += [SEP2,
          "[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px, scale_tol=0.5)",
          f"  {'배율':>4}  {'버전':>6}  {'쌍':>5}  "
          f"{'true_avg':>8}  {'true_med':>8}  {'wrong_avg':>9}  {'wrong_med':>9}  "
          f"{'ratio_avg':>9}  {'r<0.75':>7}"]

wrong_dist_all = {}
for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    wrong_dist_all[factor] = {}
    for label, xy0_v, desc0_v, sig0_v, sp in [
        ("step1", xy0_1, desc0_1, sig0_1, False),
        ("step2", xy0_2, desc0_2, sig0_2, True),
    ]:
        xy_ds, desc_ds, _, sig_ds = _pipeline(img_ds, subpixel=sp, edge_kps=True)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                     pos_tol=2.0, scale_tol=0.5)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}x  {label:>6}  재검출 쌍 없음")
            wrong_dist_all[factor][label] = np.zeros(0)
            continue
        td = np.linalg.norm(desc0_v[ia].astype(np.float64)
                            - desc_ds[ib].astype(np.float64), axis=1)
        ph  = np.c_[xy0_v[ia], np.ones(len(ia))] @ T.T
        proj = ph[:,:2] / ph[:,2:3]
        wd = []
        for k, i in enumerate(ia):
            all_d = np.linalg.norm(xy_ds - proj[k], axis=1)
            all_d[ib[k]] = np.inf
            nn_j = int(np.argmin(all_d))
            wd.append(np.linalg.norm(desc0_v[i].astype(np.float64)
                                     - desc_ds[nn_j].astype(np.float64)))
        wd = np.array(wd)
        ratio = td / (wd + 1e-12)
        r75 = float((ratio < 0.75).mean())
        wrong_dist_all[factor][label] = wd
        lines.append(f"  {factor:.1f}x  {label:>6}  {len(ia):>5}쌍  "
                     f"{td.mean():>8.3f}  {np.median(td):>8.3f}  "
                     f"{wd.mean():>9.3f}  {np.median(wd):>9.3f}  "
                     f"{ratio.mean():>9.3f}  {r75:>7.1%}")
        print(f"  [{factor:.1f}x {label}] 쌍={len(ia)}, true avg={td.mean():.3f}, "
              f"wrong avg={wd.mean():.3f}, r<0.75={r75:.1%}")

lines.append("")
lines += ["[4b] nearest-wrong descriptor 거리 분포",
          f"  {'배율':>4}  {'버전':>6}  {'<0.5':>6}  {'0.5-0.75':>8}  "
          f"{'0.75-1.0':>8}  {'1.0-1.5':>7}  {'>1.5':>5}"]
for factor in (1.5, 2.0, 3.0):
    for label in ("step1", "step2"):
        wd = wrong_dist_all[factor].get(label, np.zeros(0))
        if len(wd) == 0:
            continue
        b = [(wd<0.5).mean(), ((wd>=0.5)&(wd<0.75)).mean(),
             ((wd>=0.75)&(wd<1.0)).mean(), ((wd>=1.0)&(wd<1.5)).mean(),
             (wd>=1.5).mean()]
        lines.append(f"  {factor:.1f}x  {label:>6}  "
                     f"{b[0]:>6.1%}  {b[1]:>8.1%}  {b[2]:>8.1%}  {b[3]:>7.1%}  {b[4]:>5.1%}")
lines.append("")

# ── [scale] sigma_b/sigma_a 분포 ─────────────────────────────────────────────
print("\n[scale] sigma 비율 분포")
lines += [SEP2,
          "[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0, 위치만 필터)",
          f"  {'배율':>4}  {'버전':>6}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
          f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}"]

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    for label, xy0_v, sig0_v, sp in [
        ("step1", xy0_1, sig0_1, False),
        ("step2", xy0_2, sig0_2, True),
    ]:
        xy_ds, _, _, sig_ds = _pipeline(img_ds, subpixel=sp, edge_kps=True)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                     pos_tol=2.0, scale_tol=2.0)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}x  {label:>6}  쌍 없음")
            continue
        ratios = sig_ds[ib] / sig0_v[ia]
        exp = 1.0 / factor
        band = 0.1 * exp
        lo  = (ratios < exp - band).mean()
        mid = ((ratios >= exp - band) & (ratios <= exp + band)).mean()
        hi  = (ratios > exp + band).mean()
        lines.append(f"  {factor:.1f}x  {label:>6}  {len(ia):>5}쌍  {exp:>6.3f}  "
                     f"{ratios.mean():>6.3f}  {np.median(ratios):>6.3f}  {ratios.std():>5.3f}  "
                     f"{lo:>10.1%}  {mid:>9.1%}  {hi:>10.1%}")
        ur, uc = np.unique(np.round(ratios, 3), return_counts=True)
        ti = np.argsort(-uc)[:6]
        top = "  ".join(f"{ur[i]:.3f}({uc[i]})" for i in ti)
        lines.append(f"       주요 비율값: {top}")
        print(f"  [{factor:.1f}x {label}] 쌍={len(ia)}, mean={ratios.mean():.3f}, "
              f"std={ratios.std():.3f}, ±10%={mid:.1%}")

lines.append("")

# ── 저장 ─────────────────────────────────────────────────────────────────────
txt_path = os.path.join(OUT_DIR, 'diag.txt')
out = "\n".join(lines)
print("\n" + SEP)
print(out)
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write(out + "\n")
print(f"\n저장: {txt_path}")
print(f"저장: {csv_path}")
