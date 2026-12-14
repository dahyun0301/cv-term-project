# _step1_report.py — baseline vs step1 전체 비교 + 제거 kp 분석
import os, sys, io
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

BASELINE = dict(rotate_grid=True, contrast_kps=True, ori_gauss=False,
                subpixel=False, edge_kps=False, trilinear=False,
                multi_ori=False, clip_desc=False, upsample=False)
STEP1    = dict(rotate_grid=True, contrast_kps=True, ori_gauss=False,
                subpixel=False, edge_kps=True, trilinear=False,
                multi_ori=False, clip_desc=False, upsample=False)

N_OCT, N_SC, SIG0 = 4, 5, 1.6
_k_ref = 2.0 ** (1.0 / 3) - 1.0
_k_cur = 2.0 ** (1.0 / N_SC) - 1.0
CONTRAST_THR = 0.03 * 255.0 * _k_cur / _k_ref
EDGE_THR     = 10.0
EDGE_RATIO   = (EDGE_THR + 1) ** 2 / EDGE_THR   # 12.1


def _pipeline(gray, edge_kps=False):
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(dgs, subpixel=False,
                                                                   contrast_kps=True, edge_kps=edge_kps)
    if len(xy_det) == 0:
        return (np.zeros((0,2)), np.zeros((0,128),np.float32),
                np.zeros(0), np.zeros(0))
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


def _ambiguous_ratio(gray, xy_det, sig_det):
    g = gray.astype(np.float64)
    H, W = g.shape
    _, _, mag_img, ang_img = grad_fn(g)
    n_bins = 36; bin_w = 2*np.pi/n_bins
    ambig = total = 0
    for i in range(len(xy_det)):
        s = float(sig_det[i]); ws = 1.5*s
        r = max(int(round(3.0*ws)), 1)
        cx, cy = xy_det[i,0], xy_det[i,1]
        ci, ri = int(round(cx)), int(round(cy))
        r0 = max(ri-r,0); r1 = min(ri+r+1,H)
        c0 = max(ci-r,0); c1 = min(ci+r+1,W)
        if r1 <= r0 or c1 <= c0:
            continue
        a = ang_img[r0:r1,c0:c1] % (2*np.pi)
        hist = np.zeros(n_bins)
        np.add.at(hist, (a/bin_w).astype(int) % n_bins, mag_img[r0:r1,c0:c1])
        pk = hist.max()
        if pk == 0:
            continue
        total += 1
        h2 = hist.copy(); h2[np.argmax(h2)] = 0
        if h2.max() >= 0.8*pk:
            ambig += 1
    return ambig/max(total,1), total, ambig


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

xy0_b, desc0_b, ang0_b, sig0_b = _pipeline(gray0, edge_kps=False)
xy0_e, desc0_e, ang0_e, sig0_e = _pipeline(gray0, edge_kps=True)

xy_q0, hr0 = _quality_info(gray0)
qh0_b = _lookup_hess(xy0_b, xy_q0, hr0)
qh0_e = _lookup_hess(xy0_e, xy_q0, hr0)

# ── 제거된 kp 마스크 (frame0 baseline kps 중 step1에 없는 것) ─────────────────
# 각 baseline kp에 대해, step1 kp 중 가장 가까운 점이 1px 이내인지 확인
if len(xy0_e) > 0:
    removed_mask = np.ones(len(xy0_b), dtype=bool)
    for i, pt in enumerate(xy0_b):
        d = np.linalg.norm(xy0_e - pt, axis=1)
        if d.min() < 1.0:
            removed_mask[i] = False
else:
    removed_mask = np.ones(len(xy0_b), dtype=bool)

n_removed = removed_mask.sum()

SEP = "=" * 72
SEP2 = "-" * 72

print(SEP)
print(f"baseline vs step1(+edge_kps) 전체 비교 — frame_000.jpg")
print(f"contrast_thresh={CONTRAST_THR:.2f}  edge_thresh={EDGE_THR}  EDGE_RATIO={EDGE_RATIO:.1f}")
print(SEP)

# ══════════════════════════════════════════════════════════════════════════════
# [매칭] 6개 조건
# ══════════════════════════════════════════════════════════════════════════════
print()
print("[매칭] 6개 조건 × 2버전")
print(f"  {'조건':<12}  "
      f"{'kps_a_b':>7}  {'kps_a_e':>7}  "
      f"{'kps_b_b':>7}  {'kps_b_e':>7}  "
      f"{'m_b':>5}  {'ok_b':>5}  {'prec_b':>7}  "
      f"{'m_e':>5}  {'ok_e':>5}  {'prec_e':>7}")
print("  " + "-"*95)

cond_data = {}  # 나중에 제거 kp 분석에 재사용

for f in (1.5, 2.0, 3.0):
    img_b, T = downscaled_copy(gray0, f)
    cname = f"{f:.1f}x 축소"

    xy_bbl, desc_bbl = sift(img_b, **BASELINE)
    xy_be1, desc_be1 = sift(img_b, **STEP1)

    m_bl = ratio_test_match(desc0_b, desc_bbl)
    m_e1 = ratio_test_match(desc0_e, desc_be1)

    ok_bl = correct_matches(xy0_b, xy_bbl, m_bl, T) if len(m_bl) else np.zeros(0,bool)
    ok_e1 = correct_matches(xy0_e, xy_be1, m_e1, T) if len(m_e1) else np.zeros(0,bool)

    n_m_bl, n_ok_bl = len(m_bl), int(ok_bl.sum()) if len(ok_bl) else 0
    n_m_e1, n_ok_e1 = len(m_e1), int(ok_e1.sum()) if len(ok_e1) else 0
    pr_bl = ok_bl.mean() if len(ok_bl) else 0.0
    pr_e1 = ok_e1.mean() if len(ok_e1) else 0.0

    print(f"  {cname:<12}  "
          f"{len(xy0_b):>7}  {len(xy0_e):>7}  "
          f"{len(xy_bbl):>7}  {len(xy_be1):>7}  "
          f"{n_m_bl:>5}  {n_ok_bl:>5}  {pr_bl:>7.1%}  "
          f"{n_m_e1:>5}  {n_ok_e1:>5}  {pr_e1:>7.1%}")

    cond_data[f] = dict(T=T, img_b=img_b, m_bl=m_bl, ok_bl=ok_bl,
                        xy_bbl=xy_bbl, desc_bbl=desc_bbl)

print()
for a in (15, 30, 90):
    img_b, T = rotated_copy(gray0, a)
    cname = f"{a}deg 회전"

    xy_bbl, desc_bbl = sift(img_b, **BASELINE)
    xy_be1, desc_be1 = sift(img_b, **STEP1)

    m_bl = ratio_test_match(desc0_b, desc_bbl)
    m_e1 = ratio_test_match(desc0_e, desc_be1)

    ok_bl = correct_matches(xy0_b, xy_bbl, m_bl, T) if len(m_bl) else np.zeros(0,bool)
    ok_e1 = correct_matches(xy0_e, xy_be1, m_e1, T) if len(m_e1) else np.zeros(0,bool)

    n_m_bl, n_ok_bl = len(m_bl), int(ok_bl.sum()) if len(ok_bl) else 0
    n_m_e1, n_ok_e1 = len(m_e1), int(ok_e1.sum()) if len(ok_e1) else 0
    pr_bl = ok_bl.mean() if len(ok_bl) else 0.0
    pr_e1 = ok_e1.mean() if len(ok_e1) else 0.0

    print(f"  {cname:<12}  "
          f"{len(xy0_b):>7}  {len(xy0_e):>7}  "
          f"{len(xy_bbl):>7}  {len(xy_be1):>7}  "
          f"{n_m_bl:>5}  {n_ok_bl:>5}  {pr_bl:>7.1%}  "
          f"{n_m_e1:>5}  {n_ok_e1:>5}  {pr_e1:>7.1%}")

print()
print(f"  kps_a_b/e = frame_a kp 수 (baseline/step1)")
print(f"  kps_b_b/e = frame_b kp 수 (baseline/step1)")
print(f"  m=매칭  ok=정답  prec=precision (_b=baseline _e=step1)")

# ══════════════════════════════════════════════════════════════════════════════
# [2] 방향 애매함
# ══════════════════════════════════════════════════════════════════════════════
print()
print(SEP2)
print("[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)")
print()
ab, tb, nb = _ambiguous_ratio(gray0, xy0_b, sig0_b)
ae, te, ne = _ambiguous_ratio(gray0, xy0_e, sig0_e)
print(f"  baseline : 전체 kp={tb}  애매={nb}  비율={ab:.1%}")
print(f"  step1    : 전체 kp={te}  애매={ne}  비율={ae:.1%}")

# ══════════════════════════════════════════════════════════════════════════════
# [3] 오답의 엣지 비율
# ══════════════════════════════════════════════════════════════════════════════
print()
print(SEP2)
print(f"[3] 축소본 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f})")
print(f"  {'배율':>4}  {'버전':<8}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
      f"{'정답_엣지':>9}  {'오답_엣지':>9}")
print("  " + "-"*60)

def q_ratio(hv, mask):
    m = mask & ~np.isnan(hv)
    if m.sum() == 0:
        return float('nan')
    return float((hv[m] > EDGE_RATIO).mean())

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    for label, xy0_v, desc0_v, qh0_v, flags in [
        ("baseline", xy0_b, desc0_b, qh0_b, BASELINE),
        ("step1   ", xy0_e, desc0_e, qh0_e, STEP1),
    ]:
        xy_ds, desc_ds = sift(img_ds, **flags)
        matches = ratio_test_match(desc0_v, desc_ds)
        if len(matches) == 0:
            print(f"  {factor:.1f}x  {label}  매칭 없음")
            continue
        ok = correct_matches(xy0_v, xy_ds, matches, T, tol=2.0)
        hv = qh0_v[matches[:,0]]
        ed_ok = q_ratio(hv, ok)
        ed_ng = q_ratio(hv, ~ok)
        nan_str = lambda v: f"{v:.1%}" if not np.isnan(v) else " nan%"
        print(f"  {factor:.1f}x  {label}  {len(matches):>5}  {ok.sum():>5}  {(~ok).sum():>5}  "
              f"  {nan_str(ed_ok):>9}  {nan_str(ed_ng):>9}")

# ══════════════════════════════════════════════════════════════════════════════
# [4] 디스크립터 안정성
# ══════════════════════════════════════════════════════════════════════════════
print()
print(SEP2)
print("[4] 축소본 디스크립터 안정성 (재검출 쌍, pos_tol=2px, scale_tol=0.5)")
print(f"  {'배율':>4}  {'버전':<8}  {'쌍':>5}  "
      f"{'true_avg':>8}  {'true_med':>8}  {'wrong_avg':>9}  {'wrong_med':>9}  "
      f"{'ratio_avg':>9}  {'r<0.75':>7}")
print("  " + "-"*80)

wrong_dist_all = {}
for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    wrong_dist_all[factor] = {}
    for label, xy0_v, desc0_v, sig0_v, edge_kps in [
        ("baseline", xy0_b, desc0_b, sig0_b, False),
        ("step1   ", xy0_e, desc0_e, sig0_e, True),
    ]:
        xy_ds, desc_ds, _, sig_ds = _pipeline(img_ds, edge_kps=edge_kps)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                     pos_tol=2.0, scale_tol=0.5)
        if len(ia) == 0:
            print(f"  {factor:.1f}x  {label}  재검출 쌍 없음")
            wrong_dist_all[factor][label.strip()] = np.zeros(0)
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
        wrong_dist_all[factor][label.strip()] = wd
        print(f"  {factor:.1f}x  {label}  {len(ia):>5}쌍  "
              f"{td.mean():>8.3f}  {np.median(td):>8.3f}  "
              f"{wd.mean():>9.3f}  {np.median(wd):>9.3f}  "
              f"{ratio.mean():>9.3f}  {r75:>7.1%}")

print()
print("[4b] nearest-wrong descriptor 거리 분포")
print(f"  {'배율':>4}  {'버전':<8}  {'<0.5':>6}  {'0.5-0.75':>8}  {'0.75-1.0':>8}  {'1.0-1.5':>7}  {'>1.5':>5}")
print("  " + "-"*60)
for factor in (1.5, 2.0, 3.0):
    for label in ("baseline", "step1"):
        wd = wrong_dist_all[factor].get(label, np.zeros(0))
        if len(wd) == 0:
            continue
        b = [(wd<0.5).mean(), ((wd>=0.5)&(wd<0.75)).mean(),
             ((wd>=0.75)&(wd<1.0)).mean(), ((wd>=1.0)&(wd<1.5)).mean(),
             (wd>=1.5).mean()]
        label_p = "baseline" if label == "baseline" else "step1   "
        print(f"  {factor:.1f}x  {label_p}  "
              f"{b[0]:>6.1%}  {b[1]:>8.1%}  {b[2]:>8.1%}  {b[3]:>7.1%}  {b[4]:>5.1%}")

# ══════════════════════════════════════════════════════════════════════════════
# [scale] sigma_b/sigma_a 분포
# ══════════════════════════════════════════════════════════════════════════════
print()
print(SEP2)
print("[scale] 재검출 쌍의 sigma_b/sigma_a 분포 (scale_tol=2.0, 위치만 필터)")
print(f"  {'배율':>4}  {'버전':<8}  {'쌍':>5}  {'기댓':>6}  {'평균':>6}  {'중앙':>6}  "
      f"{'std':>5}  {'<기댓-10%':>10}  {'기댓±10%':>9}  {'>기댓+10%':>10}")
print("  " + "-"*85)

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    for label, xy0_v, sig0_v, edge_kps in [
        ("baseline", xy0_b, sig0_b, False),
        ("step1   ", xy0_e, sig0_e, True),
    ]:
        xy_ds, _, _, sig_ds = _pipeline(img_ds, edge_kps=edge_kps)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                     pos_tol=2.0, scale_tol=2.0)
        if len(ia) == 0:
            print(f"  {factor:.1f}x  {label}  쌍 없음")
            continue
        ratios = sig_ds[ib] / sig0_v[ia]
        exp = 1.0 / factor
        band = 0.1 * exp
        lo  = (ratios < exp - band).mean()
        mid = ((ratios >= exp - band) & (ratios <= exp + band)).mean()
        hi  = (ratios > exp + band).mean()
        print(f"  {factor:.1f}x  {label}  {len(ia):>5}쌍  {exp:>6.3f}  "
              f"{ratios.mean():>6.3f}  {np.median(ratios):>6.3f}  {ratios.std():>5.3f}  "
              f"{lo:>10.1%}  {mid:>9.1%}  {hi:>10.1%}")
        ur, uc = np.unique(np.round(ratios,3), return_counts=True)
        ti = np.argsort(-uc)[:6]
        top = "  ".join(f"{ur[i]:.3f}({uc[i]})" for i in ti)
        print(f"       주요 비율값: {top}")

# ══════════════════════════════════════════════════════════════════════════════
# [제거 kp] edge_kps로 제거된 frame0 kp가 baseline 매칭에서 정답/오답이었는지
# ══════════════════════════════════════════════════════════════════════════════
print()
print(SEP2)
print(f"[제거 kp] edge_kps로 제거된 frame0 kp ({n_removed}개) — baseline 매칭 기여")
print(f"  (baseline 1515개 kp 중 step1에 없는 {n_removed}개)")
print()
print(f"  {'배율':>4}  {'baseline매칭':>12}  {'제거kp_정답':>11}  {'제거kp_오답':>11}  "
      f"{'유지kp_정답':>11}  {'유지kp_오답':>11}")
print("  " + "-"*70)

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    xy_bbl, desc_bbl = sift(img_ds, **BASELINE)
    m_bl = ratio_test_match(desc0_b, desc_bbl)
    if len(m_bl) == 0:
        print(f"  {factor:.1f}x  매칭 없음")
        continue
    ok_bl = correct_matches(xy0_b, xy_bbl, m_bl, T)

    src_idxs = m_bl[:, 0]
    is_removed = removed_mask[src_idxs]

    rem_ok  = int((is_removed &  ok_bl).sum())
    rem_ng  = int((is_removed & ~ok_bl).sum())
    kept_ok = int((~is_removed &  ok_bl).sum())
    kept_ng = int((~is_removed & ~ok_bl).sum())

    print(f"  {factor:.1f}x  {len(m_bl):>12}  {rem_ok:>11}  {rem_ng:>11}  "
          f"{kept_ok:>11}  {kept_ng:>11}")

print()
print(f"  제거kp_정답: 제거된 kp가 만든 baseline 정답 매칭 수 (step1에서 사라진 정답)")
print(f"  제거kp_오답: 제거된 kp가 만든 baseline 오답 매칭 수 (step1에서 사라진 오답)")
print(f"  유지kp_정답: 유지된 kp가 만든 baseline 정답 매칭 수")
print(f"  유지kp_오답: 유지된 kp가 만든 baseline 오답 매칭 수")
