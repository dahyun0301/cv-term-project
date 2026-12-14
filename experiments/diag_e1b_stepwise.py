# experiments/diag_e1b_stepwise.py
# A안 E1b 진단 통합 스크립트
# 사용법: python experiments/diag_e1b_stepwise.py --step 0|1|2
#   --step 0: baseline (rotate_grid=T, contrast_kps=T, 나머지 OFF) 진단
#   --step 1: baseline vs step1(+ori_gauss) 비교 진단
#   --step 2: step1(ori_gauss) vs step2(+edge_kps) 비교 진단
import argparse, os, sys, csv, io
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

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                       'set1_take4', 'frame_000.jpg')
STEPWISE_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise')

N_OCT, N_SC, SIG0 = 4, 5, 1.6
_k_ref       = 2.0 ** (1.0 / 3) - 1.0
_k_cur       = 2.0 ** (1.0 / N_SC) - 1.0
CONTRAST_THR = 0.03 * 255.0 * _k_cur / _k_ref  # ≈ 4.38
EDGE_THR     = 10.0
EDGE_RATIO   = (EDGE_THR + 1) ** 2 / EDGE_THR   # ≈ 12.1

SEP  = "=" * 76
SEP2 = "-" * 76

BASELINE_FLAGS = dict(rotate_grid=True,  contrast_kps=True, ori_gauss=False,
                      edge_kps=False, subpixel=False, trilinear=False,
                      multi_ori=False, clip_desc=False, upsample=False)

STEP1_FLAGS    = dict(rotate_grid=True,  contrast_kps=True, ori_gauss=True,
                      edge_kps=False, subpixel=False, trilinear=False,
                      multi_ori=False, clip_desc=False, upsample=False)

STEP2_FLAGS    = dict(rotate_grid=True,  contrast_kps=True, ori_gauss=True,
                      edge_kps=True,  subpixel=False, trilinear=False,
                      multi_ori=False, clip_desc=False, upsample=False)

DISCRETE_SIGMAS = sorted(set(
    1.6 * (2.0 ** (s / N_SC)) * (2 ** oi)
    for oi in range(N_OCT)
    for s in range(1, N_SC + 1)
))


# ══════════════════════════════════════════════════════════════════════════════
# 공통 헬퍼
# ══════════════════════════════════════════════════════════════════════════════

def _pipeline(gray, ori_gauss=False, edge_kps=False, subpixel=False):
    """반환: xy, desc, ang, sig, ss, xy_det, sigs_det, oct_idxs, s_idxs"""
    g    = gray.astype(np.float64)
    ss   = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs  = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(
        dgs, subpixel=subpixel, contrast_kps=True, edge_kps=edge_kps)
    if len(xy_det) == 0:
        z2 = np.zeros((0, 2)); z1 = np.zeros(0); zi = np.zeros(0, int)
        return z2, np.zeros((0, 128), np.float32), z1, z1, ss, z2, z1, zi, zi
    xy_ori, ang_ori, sig_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigs_det, oct_idxs, s_idxs, multi_ori=False, ori_gauss=ori_gauss)
    desc = _describe_multi(ss, xy_ori, ang_ori, sig_ori, oct_ori, s_ori,
                           rotate_grid=True, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori, ss, xy_det, sigs_det, oct_idxs, s_idxs


def _ambiguous_ratio(scale_space, xy_det, sig_det, oct_idxs, s_idxs, ori_gauss=False):
    """36-bin 히스토그램 2번째 봉우리 ≥ 80% 최고점 비율."""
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
        r         = max(int(round(8.0 * sigma_oct)), 1)
        key = (oct_idx, s_idx)
        if key not in grad_cache:
            img = scale_space[oct_idx][s_idx + 1]
            _, _, mag_img, ang_img = grad_fn(img.astype(np.float64))
            grad_cache[key] = (mag_img, ang_img)
        mag_img, ang_img = grad_cache[key]
        Ho, Wo = mag_img.shape
        cx_oct = xy_det[i, 0] / oct_scale;  cy_oct = xy_det[i, 1] / oct_scale
        ci_oct = int(round(cx_oct));         ri_oct = int(round(cy_oct))
        r0 = max(ri_oct - r, 0);  r1 = min(ri_oct + r + 1, Ho)
        c0 = max(ci_oct - r, 0);  c1 = min(ci_oct + r + 1, Wo)
        if r1 <= r0 or c1 <= c0:
            continue
        mags = mag_img[r0:r1, c0:c1].copy()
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
    """DoG 극값별 헤시안 비율 (필터 없이). 반환: xy(N,2), hess_rs(N,)."""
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


def _write_txt(out_dir, name, lines):
    path = os.path.join(out_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"저장: {path}")
    return path


def _write_csv(out_dir, name, rows, header):
    path = os.path.join(out_dir, name)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(header)
        for r in rows:
            wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])
    print(f"저장: {path}")
    return path


def _section_sigma(gray0_v, xy0_v, sig0_v, og, ek, sp, label, lines):
    """[scale] sigma_b/sigma_a 분포 — 한 버전에 대한 행 추가."""
    for factor in (1.5, 2.0, 3.0):
        img_ds, T = downscaled_copy(gray0_v, factor)
        xy_ds, _, _, sig_ds, *_ = _pipeline(img_ds, ori_gauss=og, edge_kps=ek, subpixel=sp)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                    pos_tol=2.0, scale_tol=2.0)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}x  {label}  쌍 없음");  continue
        ratios = sig_ds[ib] / sig0_v[ia]
        exp  = 1.0 / factor
        band = 0.1 * exp
        lo   = (ratios < exp - band).mean()
        mid  = ((ratios >= exp - band) & (ratios <= exp + band)).mean()
        hi   = (ratios > exp + band).mean()
        lines.append(f"  {factor:.1f}x  {label:<8}  {len(ia):>5}쌍  {exp:>6.3f}  "
                     f"{ratios.mean():>6.3f}  {np.median(ratios):>6.3f}  {ratios.std():>5.3f}  "
                     f"{lo:>10.1%}  {mid:>9.1%}  {hi:>10.1%}")
        ur, uc = np.unique(np.round(ratios, 3), return_counts=True)
        ti  = np.argsort(-uc)[:6]
        top = "  ".join(f"{ur[i]:.3f}({uc[i]})" for i in ti)
        lines.append(f"       주요 비율값: {top}")
        print(f"  [{factor:.1f}x {label}] 쌍={len(ia)}, mean={ratios.mean():.3f}, ±10%={mid:.1%}")


# ══════════════════════════════════════════════════════════════════════════════
# Step 0: baseline 단독 진단
# ══════════════════════════════════════════════════════════════════════════════

def run_step0(gray0):
    OUT_DIR = os.path.join(STEPWISE_DIR, 'step0_baseline')
    os.makedirs(OUT_DIR, exist_ok=True)

    lines = [SEP,
             "step0 baseline (rotate_grid=T, contrast_kps=T, 나머지 OFF) — frame_000.jpg",
             f"contrast_thresh={CONTRAST_THR:.2f}  edge_thresh={EDGE_THR}  edge_ratio={EDGE_RATIO:.1f}",
             SEP, ""]

    print("baseline 파이프라인 실행 중...")
    xy0, desc0, ang0, sig0, ss0, xy_det0, sigs_det0, oct0, s0 = \
        _pipeline(gray0, ori_gauss=False, edge_kps=False)
    print(f"  baseline kps: {len(xy0)}")
    lines.append(f"frame0 kps: {len(xy0)}")
    lines.append("")

    # ── [매칭] 6개 조건 ──────────────────────────────────────────────────────
    print("\n[매칭] 6개 조건")
    lines += ["[매칭] 6개 조건 (baseline)",
              f"  {'조건':<12}  {'kps_a':>5}  {'kps_b':>5}  {'매칭':>5}  {'정답':>5}  {'precision':>9}"]
    conditions = [(f"{f:.1f}x 축소", *downscaled_copy(gray0, f)) for f in (1.5, 2.0, 3.0)] + \
                 [(f"{a}deg 회전",   *rotated_copy(gray0, a))     for a in (15, 30, 90)]
    csv_rows = []
    for cname, img_b, T in conditions:
        xy_b, desc_b = sift(img_b, **BASELINE_FLAGS)
        matches = ratio_test_match(desc0, desc_b)
        ok = correct_matches(xy0, xy_b, matches, T) if len(matches) else np.zeros(0, bool)
        n_m, n_ok = len(matches), int(ok.sum())
        prec = float(ok.mean()) if len(ok) else 0.0
        lines.append(f"  {cname:<12}  {len(xy0):>5}  {len(xy_b):>5}  {n_m:>5}  {n_ok:>5}  {prec:>9.1%}")
        print(f"  {cname:<12}: 매칭={n_m:4d}  정답={n_ok:4d}  precision={prec:.1%}")
        csv_rows.append(('baseline', cname, len(xy0), len(xy_b), n_m, n_ok, prec))
    lines.append("")
    _write_csv(OUT_DIR, 'baseline_matches.csv', csv_rows,
               ['version', 'condition', 'kps_a', 'kps_b', 'matches', 'correct', 'precision'])

    # ── [2] 방향 애매함 ───────────────────────────────────────────────────────
    print("\n[2] 방향 히스토그램 계산 중...")
    ar, tk, nk = _ambiguous_ratio(ss0, xy_det0, sigs_det0, oct0, s0, ori_gauss=False)
    lines += [SEP2, "[2] 방향이 애매한 kp 비율 (2번째 봉우리 >= 80%, ori_gauss=False)",
              f"    전체 kp={tk}  애매={nk}  비율={ar:.1%}", ""]
    print(f"  → {nk}/{tk} = {ar:.1%}")

    # ── [1] 방향 추정 정확도 ─────────────────────────────────────────────────
    print("\n[1] 방향 추정 정확도 (회전본 쌍)")
    lines += [SEP2, "[1] 방향 추정 정확도 (회전본 쌍, baseline)",
              f"  {'각도':>5}  {'재검출쌍':>6}  {'±10°비율':>8}  {'중앙오차':>8}  {'desc거리평균':>12}"]
    for deg in (15, 30, 90):
        img_rot, T = rotated_copy(gray0, deg)
        xy_r, desc_r, ang_r, sig_r, *_ = _pipeline(img_rot, ori_gauss=False)
        ia, ib = _find_reproj_pairs(xy0, sig0, xy_r, sig_r, T)
        if len(ia) == 0:
            lines.append(f"  {deg:>4}°  재검출 쌍 없음");  continue
        errs    = circ_err((ang_r[ib] - ang0[ia]) % (2*np.pi), np.deg2rad(deg))
        pct10   = float((np.rad2deg(errs) < 10).mean())
        med_err = float(np.rad2deg(np.median(errs)))
        dd = np.linalg.norm(desc0[ia].astype(np.float64)
                            - desc_r[ib].astype(np.float64), axis=1)
        lines.append(f"  {deg:>4}°  {len(ia):>6}쌍  {pct10:>8.1%}  {med_err:>7.1f}°  {dd.mean():>12.3f}")
        print(f"  [{deg}°] 쌍={len(ia)}, ±10°={pct10:.1%}, 중앙={med_err:.1f}°, desc={dd.mean():.3f}")
    lines.append("")

    # frame0 quality 정보
    print("\n  quality 정보 계산 중...")
    xy_q0, hr0 = _quality_info(gray0)
    qh0 = _lookup_hess(xy0, xy_q0, hr0)

    # ── [3] 축소본 오답의 성격 ────────────────────────────────────────────────
    print("\n[3] 축소본 오답의 성격")
    lines += [SEP2, f"[3] 축소본 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f})",
              f"  {'배율':>4}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  {'정답_엣지':>9}  {'오답_엣지':>9}"]
    for factor in (1.5, 2.0, 3.0):
        img_ds, T = downscaled_copy(gray0, factor)
        xy_ds, desc_ds = sift(img_ds, **BASELINE_FLAGS)
        matches = ratio_test_match(desc0, desc_ds)
        if len(matches) == 0:
            lines.append(f"  {factor:.1f}x  매칭 없음");  continue
        ok = correct_matches(xy0, xy_ds, matches, T, tol=2.0)
        hv = qh0[matches[:, 0]]
        ed_ok = q_ratio(hv, ok);  ed_ng = q_ratio(hv, ~ok)
        fmt = lambda v: f"{v:.1%}" if not np.isnan(v) else "   nan%"
        lines.append(f"  {factor:.1f}x  {len(matches):>5}  {ok.sum():>5}  {(~ok).sum():>5}  "
                     f"  {fmt(ed_ok):>9}  {fmt(ed_ng):>9}")
        print(f"  [{factor:.1f}x] 매칭={len(matches)}, ok={ok.sum()}, ng={(~ok).sum()} "
              f"| 정답_엣지={fmt(ed_ok)} 오답_엣지={fmt(ed_ng)}")
    lines.append("")

    # ── [4] 디스크립터 안정성 ────────────────────────────────────────────────
    print("\n[4] 디스크립터 안정성 (1.5/2/3×)")
    lines += [SEP2, "[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px, scale_tol=0.5)",
              f"  {'배율':>4}  {'쌍':>5}  {'true평균':>8}  {'true중앙':>8}  "
              f"{'wrong평균':>9}  {'wrong중앙':>9}  {'ratio평균':>9}  {'ratio<0.75':>10}"]
    wrong_dist_data = {}
    for factor in (1.5, 2.0, 3.0):
        img_ds, T = downscaled_copy(gray0, factor)
        xy_ds, desc_ds, _, sig_ds, *_ = _pipeline(img_ds, ori_gauss=False)
        ia, ib = _find_reproj_pairs(xy0, sig0, xy_ds, sig_ds, T)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}x  재검출 쌍 없음");  continue
        td = np.linalg.norm(desc0[ia].astype(np.float64)
                            - desc_ds[ib].astype(np.float64), axis=1)
        ph   = np.c_[xy0[ia], np.ones(len(ia))] @ T.T
        proj = ph[:, :2] / ph[:, 2:3]
        wd = []
        for k, i in enumerate(ia):
            all_d = np.linalg.norm(xy_ds - proj[k], axis=1)
            all_d[ib[k]] = np.inf
            nn_j = int(np.argmin(all_d))
            wd.append(np.linalg.norm(desc0[i].astype(np.float64)
                                     - desc_ds[nn_j].astype(np.float64)))
        wd = np.array(wd)
        ratio = td / (wd + 1e-12)
        r75 = float((ratio < 0.75).mean())
        wrong_dist_data[factor] = wd
        lines.append(f"  {factor:.1f}x  {len(ia):>5}쌍  "
                     f"{td.mean():>8.3f}  {np.median(td):>8.3f}  "
                     f"{wd.mean():>9.3f}  {np.median(wd):>9.3f}  "
                     f"{ratio.mean():>9.3f}  {r75:>10.1%}")
        print(f"  [{factor:.1f}x] 쌍={len(ia)}, true avg={td.mean():.3f}, "
              f"wrong avg={wd.mean():.3f}, r<0.75={r75:.1%}")
    lines.append("")
    lines += ["[4b] nearest-wrong descriptor 거리 분포",
              f"  {'배율':>4}  {'<0.5':>6}  {'0.5-0.75':>8}  {'0.75-1.0':>8}  {'1.0-1.5':>7}  {'>1.5':>5}"]
    for factor in (1.5, 2.0, 3.0):
        if factor not in wrong_dist_data:
            continue
        wd = wrong_dist_data[factor]
        b = [(wd<0.5).mean(), ((wd>=0.5)&(wd<0.75)).mean(),
             ((wd>=0.75)&(wd<1.0)).mean(), ((wd>=1.0)&(wd<1.5)).mean(),
             (wd>=1.5).mean()]
        lines.append(f"  {factor:.1f}x  {b[0]:>6.1%}  {b[1]:>8.1%}  {b[2]:>8.1%}  {b[3]:>7.1%}  {b[4]:>5.1%}")
    lines.append("")

    # ── [scale] sigma_b/sigma_a 분포 ─────────────────────────────────────────
    print("\n[scale] sigma 비율 분포 조사")
    lines += [SEP2, "[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0)",
              f"  (n_oct={N_OCT}, n_sc={N_SC}, sigma0={SIG0}의 이산 sigma 집합: "
              f"{', '.join(f'{v:.2f}' for v in DISCRETE_SIGMAS[:8])} ...)",
              f"  {'배율':>4}  {'버전':<8}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
              f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}"]
    _section_sigma(gray0, xy0, sig0, False, False, False, "baseline", lines)
    lines.append("")

    _write_txt(OUT_DIR, 'diag.txt', lines)


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: baseline vs step1(+ori_gauss)
# ══════════════════════════════════════════════════════════════════════════════

def run_step1(gray0):
    OUT_DIR = os.path.join(STEPWISE_DIR, 'step1_ori_gauss')
    os.makedirs(OUT_DIR, exist_ok=True)

    print("step1(ori_gauss) 파이프라인 실행 중...")
    xy0_b, desc0_b, ang0_b, sig0_b, ss_b, xy_det_b, sigs_det_b, oct_b, s_b = \
        _pipeline(gray0, ori_gauss=False, edge_kps=False)
    xy0_1, desc0_1, ang0_1, sig0_1, ss_1, xy_det_1, sigs_det_1, oct_1, s_1 = \
        _pipeline(gray0, ori_gauss=True,  edge_kps=False)
    print(f"  baseline kps: {len(xy0_b)}  step1 kps: {len(xy0_1)}")

    lines = [SEP,
             "step1(A안): baseline vs +ori_gauss — frame_000.jpg",
             f"  baseline: rotate_grid=T, contrast_kps=T, ori_gauss=F, 나머지=F",
             f"  step1   : rotate_grid=T, contrast_kps=T, ori_gauss=T, 나머지=F",
             f"contrast_thresh={CONTRAST_THR:.2f}  edge_thresh(참고)={EDGE_THR}",
             SEP, ""]
    lines.append(f"frame0 kps  — baseline: {len(xy0_b)}  step1(+ori_gauss): {len(xy0_1)}")
    lines.append("")

    # ── [매칭] 6개 조건 × 2버전 ───────────────────────────────────────────────
    print("\n[매칭] 6개 조건 × 2버전 비교")
    hdr = (f"  {'조건':<12}  {'kps_a_b':>7}  {'kps_a_1':>7}  {'kps_b_b':>7}  {'kps_b_1':>7}  "
           f"{'m_base':>6}  {'ok_base':>7}  {'prec_base':>9}  "
           f"{'m_step1':>7}  {'ok_step1':>8}  {'prec_step1':>10}")
    lines += ["[매칭] 6개 조건 비교 (baseline vs +ori_gauss)", hdr, "  " + "-"*110]

    conditions_ds  = [(f"{f:.1f}x 축소", *downscaled_copy(gray0, f)) for f in (1.5, 2.0, 3.0)]
    conditions_rot = [(f"{a}deg 회전",   *rotated_copy(gray0, a))    for a in (15, 30, 90)]

    csv_rows = []
    for group in (conditions_ds, conditions_rot):
        for cname, img_b, T in group:
            xy_b_bl, desc_b_bl = sift(img_b, **BASELINE_FLAGS)
            xy_b_s1, desc_b_s1 = sift(img_b, **STEP1_FLAGS)
            m_bl = ratio_test_match(desc0_b, desc_b_bl)
            m_s1 = ratio_test_match(desc0_1, desc_b_s1)
            ok_bl = correct_matches(xy0_b, xy_b_bl, m_bl, T) if len(m_bl) else np.zeros(0, bool)
            ok_s1 = correct_matches(xy0_1, xy_b_s1, m_s1, T) if len(m_s1) else np.zeros(0, bool)
            n_mbl, n_obl, pbl = len(m_bl), int(ok_bl.sum()), ok_bl.mean() if len(ok_bl) else 0.0
            n_ms1, n_os1, ps1 = len(m_s1), int(ok_s1.sum()), ok_s1.mean() if len(ok_s1) else 0.0
            lines.append(
                f"  {cname:<12}  {len(xy0_b):>7}  {len(xy0_1):>7}  {len(xy_b_bl):>7}  {len(xy_b_s1):>7}  "
                f"{n_mbl:>6}  {n_obl:>7}  {pbl:>9.1%}  {n_ms1:>7}  {n_os1:>8}  {ps1:>10.1%}")
            print(f"  {cname:<12}: base={pbl:.1%}({n_obl}/{n_mbl})  step1={ps1:.1%}({n_os1}/{n_ms1})")
            csv_rows.append(('baseline',        cname, len(xy0_b), len(xy_b_bl), n_mbl, n_obl, pbl))
            csv_rows.append(('step1_ori_gauss', cname, len(xy0_1), len(xy_b_s1), n_ms1, n_os1, ps1))
        lines.append("")
    _write_csv(OUT_DIR, 'step1_matches.csv', csv_rows,
               ['version', 'condition', 'kps_a', 'kps_b', 'matches', 'correct', 'precision'])

    # ── [2] ambiguous orientation ─────────────────────────────────────────────
    print("\n[2] 방향 애매함")
    ab_b, tb_b, nb_b = _ambiguous_ratio(ss_b, xy_det_b, sigs_det_b, oct_b, s_b, ori_gauss=False)
    ab_1, tb_1, nb_1 = _ambiguous_ratio(ss_1, xy_det_1, sigs_det_1, oct_1, s_1, ori_gauss=True)
    lines += [SEP2, "[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)",
              f"  baseline : 전체={tb_b}  애매={nb_b}  비율={ab_b:.1%}",
              f"  step1    : 전체={tb_1}  애매={nb_1}  비율={ab_1:.1%}", ""]
    print(f"  baseline: {nb_b}/{tb_b}={ab_b:.1%}  step1: {nb_1}/{tb_1}={ab_1:.1%}")

    # ── [1] 방향 추정 정확도 ─────────────────────────────────────────────────
    print("\n[1] 방향 추정 정확도 (회전본)")
    lines += [SEP2, "[1] 방향 추정 정확도 (회전본 쌍)",
              f"  {'각도':>5}  {'버전':>8}  {'재검출쌍':>8}  {'±10°비율':>8}  {'중앙오차':>8}  {'desc거리평균':>12}"]
    for deg in (15, 30, 90):
        img_rot, T = rotated_copy(gray0, deg)
        exp_r = np.deg2rad(deg)
        for label, xy0_v, desc0_v, ang0_v, sig0_v, og in [
            ("baseline", xy0_b, desc0_b, ang0_b, sig0_b, False),
            ("step1   ", xy0_1, desc0_1, ang0_1, sig0_1, True),
        ]:
            xy_r, desc_r, ang_r, sig_r, *_ = _pipeline(img_rot, ori_gauss=og)
            ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_r, sig_r, T)
            if len(ia) == 0:
                lines.append(f"  {deg:>4}°  {label}  재검출 쌍 없음");  continue
            errs    = circ_err((ang_r[ib] - ang0_v[ia]) % (2*np.pi), exp_r)
            pct10   = float((np.rad2deg(errs) < 10).mean())
            med_err = float(np.rad2deg(np.median(errs)))
            dd = np.linalg.norm(desc0_v[ia].astype(np.float64)
                                - desc_r[ib].astype(np.float64), axis=1)
            lines.append(f"  {deg:>4}°  {label}  {len(ia):>8}쌍  "
                         f"{pct10:>8.1%}  {med_err:>7.1f}°  {dd.mean():>12.3f}")
            print(f"  [{deg}° {label.strip()}] 쌍={len(ia)}, ±10°={pct10:.1%}, 중앙={med_err:.1f}°")
    lines.append("")

    # frame0 quality 정보
    print("\n  quality 정보 계산 중...")
    xy_q0, hr0 = _quality_info(gray0)
    qh0_b = _lookup_hess(xy0_b, xy_q0, hr0)
    qh0_1 = _lookup_hess(xy0_1, xy_q0, hr0)

    # ── [3] 오답 엣지 비율 ────────────────────────────────────────────────────
    print("\n[3] 오답 엣지 비율")
    lines += [SEP2, f"[3] 축소본 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f})",
              f"  {'배율':>4}  {'버전':>8}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
              f"{'정답_엣지':>9}  {'오답_엣지':>9}"]
    for factor in (1.5, 2.0, 3.0):
        img_ds, T = downscaled_copy(gray0, factor)
        for label, xy0_v, desc0_v, qh0_v, flags in [
            ("baseline", xy0_b, desc0_b, qh0_b, BASELINE_FLAGS),
            ("step1   ", xy0_1, desc0_1, qh0_1, STEP1_FLAGS),
        ]:
            xy_ds, desc_ds = sift(img_ds, **flags)
            matches = ratio_test_match(desc0_v, desc_ds)
            if len(matches) == 0:
                lines.append(f"  {factor:.1f}x  {label}  매칭 없음");  continue
            ok = correct_matches(xy0_v, xy_ds, matches, T, tol=2.0)
            hv = qh0_v[matches[:, 0]]
            ed_ok = q_ratio(hv, ok);  ed_ng = q_ratio(hv, ~ok)
            fmt = lambda v: f"{v:.1%}" if not np.isnan(v) else "   nan%"
            lines.append(f"  {factor:.1f}x  {label}  {len(matches):>5}  {ok.sum():>5}  {(~ok).sum():>5}  "
                         f"  {fmt(ed_ok):>9}  {fmt(ed_ng):>9}")
            print(f"  [{factor:.1f}x {label.strip()}] ok={ok.sum()}, ng={(~ok).sum()}")
    lines.append("")

    # ── [4] 디스크립터 안정성 ────────────────────────────────────────────────
    print("\n[4] 디스크립터 안정성")
    lines += [SEP2, "[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px, scale_tol=0.5)",
              f"  {'배율':>4}  {'버전':>8}  {'쌍':>5}  "
              f"{'true_avg':>8}  {'true_med':>8}  {'wrong_avg':>9}  {'wrong_med':>9}  "
              f"{'ratio_avg':>9}  {'r<0.75':>7}"]
    wrong_dist_all = {}
    for factor in (1.5, 2.0, 3.0):
        img_ds, T = downscaled_copy(gray0, factor)
        wrong_dist_all[factor] = {}
        for label, xy0_v, desc0_v, sig0_v, og in [
            ("baseline", xy0_b, desc0_b, sig0_b, False),
            ("step1   ", xy0_1, desc0_1, sig0_1, True),
        ]:
            xy_ds, desc_ds, _, sig_ds, *_ = _pipeline(img_ds, ori_gauss=og)
            ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T)
            if len(ia) == 0:
                lines.append(f"  {factor:.1f}x  {label}  재검출 쌍 없음")
                wrong_dist_all[factor][label.strip()] = np.zeros(0);  continue
            td = np.linalg.norm(desc0_v[ia].astype(np.float64)
                                - desc_ds[ib].astype(np.float64), axis=1)
            ph   = np.c_[xy0_v[ia], np.ones(len(ia))] @ T.T
            proj = ph[:, :2] / ph[:, 2:3]
            wd = []
            for k, i in enumerate(ia):
                all_d = np.linalg.norm(xy_ds - proj[k], axis=1)
                all_d[ib[k]] = np.inf
                wd.append(np.linalg.norm(desc0_v[i].astype(np.float64)
                                         - desc_ds[int(np.argmin(all_d))].astype(np.float64)))
            wd = np.array(wd)
            ratio = td / (wd + 1e-12)
            r75 = float((ratio < 0.75).mean())
            wrong_dist_all[factor][label.strip()] = wd
            lines.append(f"  {factor:.1f}x  {label}  {len(ia):>5}쌍  "
                         f"{td.mean():>8.3f}  {np.median(td):>8.3f}  "
                         f"{wd.mean():>9.3f}  {np.median(wd):>9.3f}  "
                         f"{ratio.mean():>9.3f}  {r75:>7.1%}")
            print(f"  [{factor:.1f}x {label.strip()}] 쌍={len(ia)}, true={td.mean():.3f}, r<0.75={r75:.1%}")
    lines.append("")
    lines += ["[4b] nearest-wrong descriptor 거리 분포",
              f"  {'배율':>4}  {'버전':>8}  {'<0.5':>6}  {'0.5-0.75':>8}  "
              f"{'0.75-1.0':>8}  {'1.0-1.5':>7}  {'>1.5':>5}"]
    for factor in (1.5, 2.0, 3.0):
        for label in ("baseline", "step1"):
            wd = wrong_dist_all[factor].get(label, np.zeros(0))
            if len(wd) == 0:
                continue
            b = [(wd<0.5).mean(), ((wd>=0.5)&(wd<0.75)).mean(),
                 ((wd>=0.75)&(wd<1.0)).mean(), ((wd>=1.0)&(wd<1.5)).mean(),
                 (wd>=1.5).mean()]
            lines.append(f"  {factor:.1f}x  {label:<8}  "
                         f"{b[0]:>6.1%}  {b[1]:>8.1%}  {b[2]:>8.1%}  {b[3]:>7.1%}  {b[4]:>5.1%}")
    lines.append("")

    # ── [scale] sigma_b/sigma_a 분포 ─────────────────────────────────────────
    print("\n[scale] sigma 비율 분포 조사")
    lines += [SEP2, "[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0)",
              f"  {'배율':>4}  {'버전':<8}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
              f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}"]
    _section_sigma(gray0, xy0_b, sig0_b, False, False, False, "baseline", lines)
    _section_sigma(gray0, xy0_1, sig0_1, True,  False, False, "step1",    lines)
    lines.append("")

    _write_txt(OUT_DIR, 'diag.txt', lines)


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: step1(ori_gauss) vs step2(ori_gauss+edge_kps)
# ══════════════════════════════════════════════════════════════════════════════

def run_step2(gray0):
    OUT_DIR = os.path.join(STEPWISE_DIR, 'step2_edge_kps')
    os.makedirs(OUT_DIR, exist_ok=True)

    print("step1 / step2 파이프라인 실행 중 (frame0)...")
    xy0_1, desc0_1, ang0_1, sig0_1, ss_1, xy_det_1, sigs_det_1, oct_1, s_1 = \
        _pipeline(gray0, ori_gauss=True, edge_kps=False)
    xy0_2, desc0_2, ang0_2, sig0_2, ss_2, xy_det_2, sigs_det_2, oct_2, s_2 = \
        _pipeline(gray0, ori_gauss=True, edge_kps=True)
    print(f"  step1 kps: {len(xy0_1)}  step2 kps: {len(xy0_2)}")

    print("  quality 정보 계산 중...")
    xy_q0, hr0 = _quality_info(gray0)
    qh0_1 = _lookup_hess(xy0_1, xy_q0, hr0)
    qh0_2 = _lookup_hess(xy0_2, xy_q0, hr0)

    lines = [SEP,
             "step2(A안): step1(ori_gauss) vs step2(+edge_kps) — frame_000.jpg",
             f"  step1: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=F, 나머지=F",
             f"  step2: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, 나머지=F",
             f"  contrast_thresh={CONTRAST_THR:.2f}  edge_thresh(r=10, Tr²/Det)={EDGE_RATIO:.1f}",
             SEP, ""]
    lines.append(f"frame0 kps  — step1: {len(xy0_1)}  step2: {len(xy0_2)}")
    lines.append("")

    # ── [매칭] 6개 조건 × 2버전 ───────────────────────────────────────────────
    print("\n[매칭] 6개 조건 × step1·step2 비교")
    hdr = (f"  {'조건':<12}  {'s1_kps_a':>8}  {'s2_kps_a':>8}  "
           f"{'s1_kps_b':>8}  {'s2_kps_b':>8}  "
           f"{'s1_m':>5}  {'s1_ok':>5}  {'s1_prec':>7}  "
           f"{'s2_m':>5}  {'s2_ok':>5}  {'s2_prec':>7}")
    lines += ["[매칭] 6개 조건 비교 (step1 vs step2)", hdr, "  " + "-"*106]

    conditions_ds  = [(f"{f:.1f}x 축소", *downscaled_copy(gray0, f)) for f in (1.5, 2.0, 3.0)]
    conditions_rot = [(f"{a}deg 회전",   *rotated_copy(gray0, a))    for a in (15, 30, 90)]
    csv_rows = []
    match_cache = {}

    for group in (conditions_ds, conditions_rot):
        for cname, img_b, T in group:
            xy_b1, desc_b1, ang_b1, sig_b1, *_ = _pipeline(img_b, ori_gauss=True, edge_kps=False)
            xy_b2, desc_b2, ang_b2, sig_b2, *_ = _pipeline(img_b, ori_gauss=True, edge_kps=True)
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
                f"{n_m2:>5}  {n_o2:>5}  {p2:>7.1%}")
            print(f"  {cname:<12}: step1={p1:.1%}({n_o1}/{n_m1})  step2={p2:.1%}({n_o2}/{n_m2})")
            csv_rows.append(('step1_ori_gauss',      cname, len(xy0_1), len(xy_b1), n_m1, n_o1, p1))
            csv_rows.append(('step2_ori_gauss_edge', cname, len(xy0_2), len(xy_b2), n_m2, n_o2, p2))
            match_cache[cname] = (m1, ok1, ang_b1, xy_b1, m2, ok2, ang_b2, xy_b2, T)
        lines.append("")
    _write_csv(OUT_DIR, 'step2_matches.csv', csv_rows,
               ['version', 'condition', 'kps_a', 'kps_b', 'matches', 'correct', 'precision'])

    # ── [2] ambiguous orientation ─────────────────────────────────────────────
    print("\n[2] 방향 애매함")
    ab1, tb1, nb1 = _ambiguous_ratio(ss_1, xy_det_1, sigs_det_1, oct_1, s_1, ori_gauss=True)
    ab2, tb2, nb2 = _ambiguous_ratio(ss_2, xy_det_2, sigs_det_2, oct_2, s_2, ori_gauss=True)
    lines += [SEP2, "[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)",
              f"  step1 : 전체={tb1}  애매={nb1}  비율={ab1:.1%}",
              f"  step2 : 전체={tb2}  애매={nb2}  비율={ab2:.1%}", ""]
    print(f"  step1: {nb1}/{tb1}={ab1:.1%}  step2: {nb2}/{tb2}={ab2:.1%}")

    # ── [1] 방향 추정 정확도 (회전본 + 축소본) ────────────────────────────────
    print("\n[1] 방향 추정 정확도 (회전본 + 축소본)")
    lines += [SEP2, "[1] 방향 추정 정확도 (±10° / median 오차 / desc 거리 평균)",
              f"  {'조건':>10}  {'버전':>6}  {'재검출쌍':>8}  {'±10%':>7}  {'중앙오차':>8}  {'desc거리':>8}"]
    for label, (deg_or_fac, is_rot) in [
        ("15°",  (15,  True)), ("30°",  (30,  True)), ("90°",  (90,  True)),
        ("1.5×", (1.5, False)), ("2.0×", (2.0, False)), ("3.0×", (3.0, False)),
    ]:
        img_b, T = (rotated_copy(gray0, deg_or_fac) if is_rot
                    else downscaled_copy(gray0, deg_or_fac))
        exp_r = np.deg2rad(deg_or_fac) if is_rot else 0.0
        for vtag, xy0_v, desc0_v, ang0_v, sig0_v, og, ek in [
            ("step1", xy0_1, desc0_1, ang0_1, sig0_1, True, False),
            ("step2", xy0_2, desc0_2, ang0_2, sig0_2, True, True),
        ]:
            xy_b, desc_b, ang_b, sig_b, *_ = _pipeline(img_b, ori_gauss=og, edge_kps=ek)
            ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_b, sig_b, T)
            if len(ia) == 0:
                lines.append(f"  {label:>10}  {vtag:>6}  재검출 쌍 없음");  continue
            errs    = circ_err((ang_b[ib] - ang0_v[ia]) % (2*np.pi), exp_r)
            pct10   = float((np.rad2deg(errs) < 10).mean())
            med_err = float(np.rad2deg(np.median(errs)))
            dd = np.linalg.norm(desc0_v[ia].astype(np.float64)
                                - desc_b[ib].astype(np.float64), axis=1)
            lines.append(f"  {label:>10}  {vtag:>6}  {len(ia):>8}쌍  "
                         f"{pct10:>7.1%}  {med_err:>7.1f}°  {dd.mean():>8.3f}")
            print(f"  [{label} {vtag}] 쌍={len(ia)}, ±10%={pct10:.1%}, 중앙={med_err:.1f}°")
    lines.append("")

    # ── [3] 정답·오답 엣지 비율 ──────────────────────────────────────────────
    print("\n[3] 엣지 비율")
    lines += [SEP2, f"[3] 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f}, frame0 kp 기준)",
              f"  {'조건':>10}  {'버전':>6}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
              f"{'정답_엣지':>9}  {'오답_엣지':>9}"]
    for cname in [f"{f:.1f}x 축소" for f in (1.5, 2.0, 3.0)] + \
                 [f"{a}deg 회전" for a in (15, 30, 90)]:
        m1, ok1, _, _, m2, ok2, _, _, _ = match_cache[cname]
        for vtag, matches, ok, qh0 in [("step1", m1, ok1, qh0_1), ("step2", m2, ok2, qh0_2)]:
            hv = qh0[matches[:, 0]]
            ed_ok = q_ratio(hv, ok);  ed_ng = q_ratio(hv, ~ok)
            fmt = lambda v: f"{v:.1%}" if not np.isnan(v) else "   nan%"
            lines.append(f"  {cname:>10}  {vtag:>6}  {len(matches):>5}  "
                         f"{ok.sum():>5}  {(~ok).sum():>5}  "
                         f"  {fmt(ed_ok):>9}  {fmt(ed_ng):>9}")
    lines.append("")

    # ── [30B] 30° 오답 세분화 ────────────────────────────────────────────────
    print("\n[30B] 30° 오답 세분화")
    lines += [SEP2, "[30B] 30° 오답 세분화 (a) 방향 오차>10°  (b) 방향 OK·위치 오류",
              f"  {'버전':>6}  {'오답합':>6}  {'(a)방향오차':>12}  {'(b)위치오류':>12}  {'(b)중 엣지':>10}"]
    m1, ok1, ang_r1, xy_r1, m2, ok2, ang_r2, xy_r2, T30 = match_cache["30deg 회전"]
    for vtag, matches, ok, ang_r, qh0 in [
        ("step1", m1, ok1, ang_r1, qh0_1),
        ("step2", m2, ok2, ang_r2, qh0_2),
    ]:
        ng = matches[~ok]
        if len(ng) == 0:
            lines.append(f"  {vtag:>6}  오답 없음");  continue
        ang_a = ang0_1[ng[:, 0]] if vtag == "step1" else ang0_2[ng[:, 0]]
        ang_b = ang_r[ng[:, 1]]
        err   = circ_err((ang_b - ang_a) % (2*np.pi), np.deg2rad(30))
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

    # ── [4] 디스크립터 안정성 ────────────────────────────────────────────────
    print("\n[4] 디스크립터 안정성 (1.5/2/3×)")
    lines += [SEP2, "[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px, scale_tol=0.5)",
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
            ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T)
            if len(ia) == 0:
                lines.append(f"  {factor:.1f}×  {vtag:>6}  재검출 쌍 없음")
                wrong_dist_all[factor][vtag] = np.zeros(0);  continue
            td = np.linalg.norm(desc0_v[ia].astype(np.float64)
                                - desc_ds[ib].astype(np.float64), axis=1)
            ph   = np.c_[xy0_v[ia], np.ones(len(ia))] @ T.T
            proj = ph[:, :2] / ph[:, 2:3]
            wd = []
            for k, i in enumerate(ia):
                all_d = np.linalg.norm(xy_ds - proj[k], axis=1)
                all_d[ib[k]] = np.inf
                wd.append(np.linalg.norm(desc0_v[i].astype(np.float64)
                                         - desc_ds[int(np.argmin(all_d))].astype(np.float64)))
            wd = np.array(wd)
            ratio = td / (wd + 1e-12)
            r75 = float((ratio < 0.75).mean())
            wrong_dist_all[factor][vtag] = wd
            lines.append(f"  {factor:.1f}×  {vtag:>6}  {len(ia):>5}쌍  "
                         f"{td.mean():>8.3f}  {np.median(td):>8.3f}  "
                         f"{wd.mean():>9.3f}  {np.median(wd):>9.3f}  "
                         f"{ratio.mean():>9.3f}  {r75:>7.1%}")
            print(f"  [{factor:.1f}× {vtag}] 쌍={len(ia)}, true={td.mean():.3f}, r<0.75={r75:.1%}")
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

    # ── [scale] sigma_b/sigma_a 분포 ─────────────────────────────────────────
    print("\n[scale] sigma 비율 분포 조사")
    lines += [SEP2, "[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0)",
              f"  {'배율':>5}  {'버전':<6}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
              f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}"]
    _section_sigma(gray0, xy0_1, sig0_1, True, False, False, "step1", lines)
    _section_sigma(gray0, xy0_2, sig0_2, True, True,  False, "step2", lines)
    lines.append("")

    _write_txt(OUT_DIR, 'diag.txt', lines)


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: +subpixel  (step2에 subpixel=True 추가)
# ══════════════════════════════════════════════════════════════════════════════

def run_step3(gray0):
    OUT_DIR = os.path.join(STEPWISE_DIR, 'step3_subpixel')
    os.makedirs(OUT_DIR, exist_ok=True)

    print("step2 / step3(subpixel) 파이프라인 실행 중 (frame0)...")
    xy0_2, desc0_2, ang0_2, sig0_2, ss_2, xy_det_2, sigs_det_2, oct_2, s_2 = \
        _pipeline(gray0, ori_gauss=True, edge_kps=True, subpixel=False)
    xy0_3, desc0_3, ang0_3, sig0_3, ss_3, xy_det_3, sigs_det_3, oct_3, s_3 = \
        _pipeline(gray0, ori_gauss=True, edge_kps=True, subpixel=True)
    print(f"  step2 kps: {len(xy0_2)}  step3 kps: {len(xy0_3)}")

    xy_q0, hr0 = _quality_info(gray0)
    _lookup_hess(xy0_2, xy_q0, hr0)
    _lookup_hess(xy0_3, xy_q0, hr0)

    # 조건 목록: (cname, img_b, T_c, is_rot, dof)
    conditions = []
    for f in (1.5, 2.0, 3.0):
        img_b, T_c = downscaled_copy(gray0, f)
        conditions.append((f"{f:.1f}x 축소", img_b, T_c, False, float(f)))
    for a in (15, 30, 90):
        img_b, T_c = rotated_copy(gray0, a)
        conditions.append((f"{a}deg 회전", img_b, T_c, True, float(a)))

    # 조건별 파이프라인 사전 실행 — cond_data[cname] = {'2': (...), '3': (...), 'T', 'is_rot', 'dof'}
    print("\n  조건 이미지 파이프라인 실행 중...")
    cond_data = {}
    for cname, img_b, T_c, is_rot, dof in conditions:
        xy_b2, desc_b2, ang_b2, sig_b2, *_ = \
            _pipeline(img_b, ori_gauss=True, edge_kps=True, subpixel=False)
        xy_b3, desc_b3, ang_b3, sig_b3, *_ = \
            _pipeline(img_b, ori_gauss=True, edge_kps=True, subpixel=True)
        cond_data[cname] = {
            '2': (xy_b2, desc_b2, ang_b2, sig_b2),
            '3': (xy_b3, desc_b3, ang_b3, sig_b3),
            'T': T_c, 'is_rot': is_rot, 'dof': dof,
        }
        print(f"    {cname}: step2={len(xy_b2)} step3={len(xy_b3)}")

    lines = [SEP,
             "step3(A안): step2(ori_gauss+edge_kps) vs step3(+subpixel) — frame_000.jpg",
             "  step2: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, subpixel=F, 나머지=F",
             "  step3: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, subpixel=T, 나머지=F",
             f"  contrast_thresh={CONTRAST_THR:.2f}  edge_ratio={EDGE_RATIO:.1f}",
             SEP, ""]
    lines.append(f"frame0 kps  — step2: {len(xy0_2)}  step3: {len(xy0_3)}")
    lines.append("")

    # ── [매칭] 6개 조건 × step2·step3 ─────────────────────────────────────────
    print("\n[매칭] 6개 조건 × step2·step3 비교")
    hdr = (f"  {'조건':<12}  {'s2_kps_a':>8}  {'s3_kps_a':>8}  "
           f"{'s2_kps_b':>8}  {'s3_kps_b':>8}  "
           f"{'s2_m':>5}  {'s2_ok':>5}  {'s2_prec':>7}  "
           f"{'s3_m':>5}  {'s3_ok':>5}  {'s3_prec':>7}")
    lines += [SEP2, "[매칭] 6개 조건 비교 (step2 vs step3)", hdr, "  " + "-"*106]

    csv_rows = []
    match_data = {}   # cname → (m2, ok2, m3, ok3)

    for cname, img_b, T_c, is_rot, dof in conditions:
        cd = cond_data[cname]
        xy_b2, desc_b2, ang_b2, sig_b2 = cd['2']
        xy_b3, desc_b3, ang_b3, sig_b3 = cd['3']

        m2  = ratio_test_match(desc0_2, desc_b2)
        m3  = ratio_test_match(desc0_3, desc_b3)
        ok2 = correct_matches(xy0_2, xy_b2, m2, T_c) if len(m2) else np.zeros(0, bool)
        ok3 = correct_matches(xy0_3, xy_b3, m3, T_c) if len(m3) else np.zeros(0, bool)
        n_m2, n_o2 = len(m2), int(ok2.sum())
        n_m3, n_o3 = len(m3), int(ok3.sum())
        p2 = ok2.mean() if len(ok2) else 0.0
        p3 = ok3.mean() if len(ok3) else 0.0

        lines.append(
            f"  {cname:<12}  {len(xy0_2):>8}  {len(xy0_3):>8}  "
            f"{len(xy_b2):>8}  {len(xy_b3):>8}  "
            f"{n_m2:>5}  {n_o2:>5}  {p2:>7.1%}  "
            f"{n_m3:>5}  {n_o3:>5}  {p3:>7.1%}")
        print(f"  {cname:<12}: step2={p2:.1%}({n_o2}/{n_m2})  step3={p3:.1%}({n_o3}/{n_m3})")
        csv_rows.append(('step2_ori_gauss_edge', cname, len(xy0_2), len(xy_b2), n_m2, n_o2, p2))
        csv_rows.append(('step3_subpixel',       cname, len(xy0_3), len(xy_b3), n_m3, n_o3, p3))
        match_data[cname] = (m2, ok2, m3, ok3)
    lines.append("")

    _write_csv(OUT_DIR, 'step3_matches.csv', csv_rows,
               ['version', 'condition', 'kps_a', 'kps_b', 'matches', 'correct', 'precision'])

    # ── [2] 방향 애매함 ────────────────────────────────────────────────────────
    print("\n[2] 방향 애매함")
    ab2, tb2, nb2 = _ambiguous_ratio(ss_2, xy_det_2, sigs_det_2, oct_2, s_2, ori_gauss=True)
    ab3, tb3, nb3 = _ambiguous_ratio(ss_3, xy_det_3, sigs_det_3, oct_3, s_3, ori_gauss=True)
    lines += [SEP2, "[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)",
              f"  step2 : 전체={tb2}  애매={nb2}  비율={ab2:.1%}",
              f"  step3 : 전체={tb3}  애매={nb3}  비율={ab3:.1%}", ""]
    print(f"  step2: {nb2}/{tb2}={ab2:.1%}  step3: {nb3}/{tb3}={ab3:.1%}")

    # ── [1] 방향 추정 정확도 ────────────────────────────────────────────────────
    print("\n[1] 방향 추정 정확도")
    lines += [SEP2, "[1] 방향 추정 정확도 (재검출 쌍 기준)",
              f"  {'조건':<12}  {'버전':>6}  {'쌍':>6}  {'±10°':>7}  {'중앙오차':>8}  {'desc거리':>8}"]

    for cname, img_b, T_c, is_rot, dof in conditions:
        cd = cond_data[cname]
        exp_r = np.deg2rad(dof) if is_rot else 0.0
        for vtag, xy0_v, ang0_v, sig0_v, sidx in [
            ("step2", xy0_2, ang0_2, sig0_2, '2'),
            ("step3", xy0_3, ang0_3, sig0_3, '3'),
        ]:
            xy_bv, desc_bv, ang_bv, sig_bv = cd[sidx]
            desc0_v = desc0_2 if vtag == "step2" else desc0_3
            ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_bv, sig_bv, T_c)
            if len(ia) == 0:
                lines.append(f"  {cname:<12}  {vtag:>6}  재검출 쌍 없음")
                continue
            errs    = circ_err((ang_bv[ib] - ang0_v[ia]) % (2*np.pi), exp_r)
            pct10   = float((np.rad2deg(errs) < 10).mean())
            med_err = float(np.rad2deg(np.median(errs)))
            dd = np.linalg.norm(desc0_v[ia].astype(np.float64)
                                - desc_bv[ib].astype(np.float64), axis=1)
            lines.append(f"  {cname:<12}  {vtag:>6}  {len(ia):>6}쌍  "
                         f"{pct10:>7.1%}  {med_err:>7.1f}°  {dd.mean():>8.3f}")
            print(f"  [{cname} {vtag}] 쌍={len(ia)}, ±10°={pct10:.1%}, 중앙={med_err:.1f}°")
    lines.append("")

    # ── [오답분류] 6개 조건 × 2버전 ───────────────────────────────────────────
    print("\n[오답분류] 오답 분류 (a)방향오차>10° vs (b)방향OK·위치오류")
    cls_lines  = []
    dist_lines = []
    scale_lines = []

    for cname, img_b, T_c, is_rot, dof in conditions:
        cd = cond_data[cname]
        m2, ok2, m3, ok3 = match_data[cname]
        exp_ang = np.deg2rad(dof) if is_rot else 0.0

        for vtag, m, ok, ang0_v, xy0_v, sig0_v, sidx in [
            ("step2", m2, ok2, ang0_2, xy0_2, sig0_2, '2'),
            ("step3", m3, ok3, ang0_3, xy0_3, sig0_3, '3'),
        ]:
            xy_bv, desc_bv, ang_bv, sig_bv = cd[sidx]
            ng = m[~ok]
            if len(ng) == 0:
                cls_lines.append(f"  {cname:<12}  {vtag:>6}  오답 없음")
                dist_lines.append(f"  {cname:<12}  {vtag:>6}  —")
                if not is_rot:
                    scale_lines.append(f"  {cname:<12}  {vtag:>6}  —")
                continue

            ang_a_ng = ang0_v[ng[:, 0]]
            ang_b_ng = ang_bv[ng[:, 1]]
            err_ng   = circ_err((ang_b_ng - ang_a_ng) % (2*np.pi), exp_ang)
            cat_a = np.rad2deg(err_ng) > 10   # (a) 방향 오차 큼
            cat_b = ~cat_a                     # (b) 방향 OK, 위치 오류

            cls_lines.append(
                f"  {cname:<12}  {vtag:>6}  ng={len(ng):>4}  "
                f"(a)={cat_a.sum():>4}({cat_a.mean():>5.1%})  "
                f"(b)={cat_b.sum():>4}({cat_b.mean():>5.1%})")
            print(f"  [{cname} {vtag}] ng={len(ng)}, "
                  f"(a)={cat_a.sum()}({cat_a.mean():.1%}), (b)={cat_b.sum()}({cat_b.mean():.1%})")

            # (b) 거리 분포
            if cat_b.sum() > 0:
                ng_b = ng[cat_b]
                n_b  = cat_b.sum()
                ph   = np.c_[xy0_v[ng_b[:, 0]], np.ones(n_b)] @ T_c.T
                proj = ph[:, :2] / ph[:, 2:3]
                dists = np.linalg.norm(proj - xy_bv[ng_b[:, 1]], axis=1)
                b0 = (dists < 4).mean()
                b1 = ((dists >= 4)  & (dists < 8)).mean()
                b2 = ((dists >= 8)  & (dists < 20)).mean()
                b3 = (dists >= 20).mean()
                dist_lines.append(
                    f"  {cname:<12}  {vtag:>6}  n={n_b:>4}  "
                    f"2~4:{b0:>6.1%}  4~8:{b1:>6.1%}  8~20:{b2:>6.1%}  20+:{b3:>6.1%}")

                if not is_rot:
                    sa  = sig0_v[ng_b[:, 0]]
                    sb_ = sig_bv[ng_b[:, 1]]
                    ratios      = sb_ / (sa + 1e-12)
                    expected_r  = 1.0 / dof
                    off_rate    = float((np.abs(ratios / expected_r - 1) > 0.1).mean())
                    scale_lines.append(
                        f"  {cname:<12}  {vtag:>6}  n={n_b:>4}  scale_off={off_rate:>6.1%}")
            else:
                dist_lines.append(f"  {cname:<12}  {vtag:>6}  (b)=0")
                if not is_rot:
                    scale_lines.append(f"  {cname:<12}  {vtag:>6}  (b)=0")

    lines += [SEP2,
              "[오답분류] 6개 조건 (a) 방향오차>10°  (b) 방향OK·위치오류"]
    lines += cls_lines
    lines += ["", SEP2,
              "[B거리] (b) 위치오류의 정답 위치 대비 거리 분포 (2~4 / 4~8 / 8~20 / 20+px)"]
    lines += dist_lines
    lines += ["", SEP2,
              "[B스케일] (b) 중 scale 기댓값 ±10% 초과 비율 (downscale 조건만)"]
    lines += scale_lines
    lines.append("")

    # ── [scale] sigma_b/sigma_a 분포 ─────────────────────────────────────────
    print("\n[scale] sigma 비율 분포")
    lines += [SEP2, "[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0)",
              f"  {'배율':>5}  {'버전':<6}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
              f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}"]
    _section_sigma(gray0, xy0_2, sig0_2, True, True, False, "step2", lines)
    _section_sigma(gray0, xy0_3, sig0_3, True, True, True,  "step3", lines)
    lines.append("")

    _write_txt(OUT_DIR, 'diag.txt', lines)
    print(f"\n완료 → {OUT_DIR}/diag.txt")


# ══════════════════════════════════════════════════════════════════════════════
# 진입점
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='E1b A안 단계별 진단')
    parser.add_argument('--step', type=int, required=True, choices=[0, 1, 2, 3],
                        help='0=baseline, 1=ori_gauss, 2=edge_kps, 3=subpixel')
    args = parser.parse_args()

    gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
    assert gray0 is not None, f"프레임을 읽을 수 없음: {FRAME0}"

    {0: run_step0, 1: run_step1, 2: run_step2, 3: run_step3}[args.step](gray0)
