# experiments/diag_extra_rot_ds.py
# 추가 진단 (출력만, 파일 저장 없음):
#   [3R] rotation pair 정답·오답 edge 비율 (baseline vs step1)
#   [30B] 30° 오답 세분화: (a) 방향 오차>10°  (b) 방향 OK·위치 오류 + (b) edge 비율
#   [1D] downscale pair orientation ±10° 정확도 (baseline vs step1)
import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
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
N_OCT, N_SC, SIG0 = 4, 5, 1.6
_k_ref = 2.0 ** (1.0 / 3) - 1.0
_k_cur = 2.0 ** (1.0 / N_SC) - 1.0
EDGE_THR   = 10.0
EDGE_RATIO = (EDGE_THR + 1) ** 2 / EDGE_THR   # ≈ 12.1


def _pipeline(gray, ori_gauss=False):
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(
        dgs, subpixel=False, contrast_kps=True, edge_kps=False)
    if len(xy_det) == 0:
        z2 = np.zeros((0, 2)); z1 = np.zeros(0); zi = np.zeros(0, int)
        return z2, np.zeros((0, 128), np.float32), z1, z1, ss, z2, z1, zi, zi
    xy_ori, ang_ori, sig_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigs_det, oct_idxs, s_idxs, multi_ori=False, ori_gauss=ori_gauss)
    desc = _describe_multi(ss, xy_ori, ang_ori, sig_ori, oct_ori, s_ori,
                           rotate_grid=True, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori, ss, xy_det, sigs_det, oct_idxs, s_idxs


def _quality_info(gray):
    """DoG 극값별 헤시안 비율 (필터 없이 전체)."""
    gray = gray.astype(np.float64)
    ss = build_scale_space(gray, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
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
                            mx = ctr > nb; mn = ctr < nb
                        else:
                            mx &= ctr > nb; mn &= ctr < nb
            for r0, c0 in np.argwhere(mx | mn) + 1:
                r0, c0 = int(r0), int(c0)
                if 1 <= r0 < H - 1 and 1 <= c0 < W - 1:
                    Dxx = D[r0, c0+1] + D[r0, c0-1] - 2*D[r0, c0]
                    Dyy = D[r0+1, c0] + D[r0-1, c0] - 2*D[r0, c0]
                    Dxy = (D[r0+1,c0+1]-D[r0+1,c0-1]-D[r0-1,c0+1]+D[r0-1,c0-1]) * 0.25
                    det = Dxx*Dyy - Dxy**2
                    hr = (Dxx+Dyy)**2 / det if det > 0 else 1e9
                else:
                    hr = 1e9
                xs.append(c0 * sc); ys.append(r0 * sc); hess_rs.append(hr)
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
    sx  = float(np.sqrt(T[0, 0]**2 + T[1, 0]**2))
    ph  = np.c_[xy_a, np.ones(len(xy_a))] @ T.T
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
            ia.append(i); ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def q_ratio(hv, mask):
    m = mask & ~np.isnan(hv)
    return float((hv[m] > EDGE_RATIO).mean()) if m.sum() > 0 else float('nan')


def circ_err(diff_rad, exp_rad):
    """diff_rad, exp_rad → 최솟값 순환 오차 (부호 없음)."""
    e1 = np.abs(((diff_rad - exp_rad) + np.pi) % (2*np.pi) - np.pi)
    e2 = np.abs(((diff_rad + exp_rad) + np.pi) % (2*np.pi) - np.pi)
    return np.minimum(e1, e2)


# ════════════════════════════════════════════════════════════════════════
print("파이프라인 실행 중 (frame0)...")
gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

xy0_b, desc0_b, ang0_b, sig0_b, *_ = _pipeline(gray0, ori_gauss=False)
xy0_1, desc0_1, ang0_1, sig0_1, *_ = _pipeline(gray0, ori_gauss=True)
print(f"  baseline kps: {len(xy0_b)}  step1 kps: {len(xy0_1)}")

print("  quality 정보 계산 중...")
xy_q0, hr0 = _quality_info(gray0)
qh0_b = _lookup_hess(xy0_b, xy_q0, hr0)
qh0_1 = _lookup_hess(xy0_1, xy_q0, hr0)

SEP  = "=" * 68
SEP2 = "-" * 68

# ── [3R] 회전 pair 정답·오답 엣지 비율 ──────────────────────────────────
print("\n[3R] 회전 pair 엣지 비율 계산 중...")
print()
print(SEP)
print(f"[3R] 회전본 정답·오답 엣지 비율 (헤시안비율>{EDGE_RATIO:.1f}, frame0 kp 기준)")
print(f"  {'각도':>5}  {'버전':>8}  {'매칭':>5}  {'정답':>5}  {'오답':>5}  "
      f"{'정답_엣지':>9}  {'오답_엣지':>9}")
print("  " + "-" * 60)

rot_data = {}   # (deg, label) → (matches, ok, hv) for reuse in [30B]
for deg in (15, 30, 90):
    img_rot, T = rotated_copy(gray0, deg)
    for label, xy0_v, desc0_v, ang0_v, qh0_v, og in [
        ("baseline", xy0_b, desc0_b, ang0_b, qh0_b, False),
        ("step1   ", xy0_1, desc0_1, ang0_1, qh0_1, True),
    ]:
        xy_r, desc_r, ang_r, *_ = _pipeline(img_rot, ori_gauss=og)
        matches = ratio_test_match(desc0_v, desc_r)
        ok = correct_matches(xy0_v, xy_r, matches, T) if len(matches) else np.zeros(0, bool)
        hv = qh0_v[matches[:, 0]]
        ed_ok = q_ratio(hv, ok)
        ed_ng = q_ratio(hv, ~ok)
        fmt = lambda v: f"{v:.1%}" if not np.isnan(v) else "   nan%"
        print(f"  {deg:>4}°  {label}  {len(matches):>5}  {ok.sum():>5}  {(~ok).sum():>5}  "
              f"  {fmt(ed_ok):>9}  {fmt(ed_ng):>9}")
        rot_data[(deg, label.strip())] = (matches, ok, hv, ang_r, xy_r)

# ── [30B] 30° 오답 세분화 ────────────────────────────────────────────────
print()
print(SEP)
print("[30B] 30° 오답 세분화 (a) 방향 오차>10°  (b) 방향 OK·위치 오류")
print(f"  {'버전':>8}  {'오답합':>6}  "
      f"{'(a)방향오차':>10}  {'(b)위치오류':>10}  {'(b)중 엣지':>10}")
print("  " + "-" * 55)

for label, xy0_v, desc0_v, ang0_v, qh0_v, og in [
    ("baseline", xy0_b, desc0_b, ang0_b, qh0_b, False),
    ("step1",    xy0_1, desc0_1, ang0_1, qh0_1, True),
]:
    matches, ok, hv, ang_r, xy_r = rot_data[(30, label)]
    ng   = matches[~ok]
    hv_ng = qh0_v[ng[:, 0]]
    if len(ng) == 0:
        print(f"  {label:>8}  오답 없음")
        continue
    ang_a = ang0_v[ng[:, 0]]
    ang_b = ang_r[ng[:, 1]]
    diff  = (ang_b - ang_a) % (2 * np.pi)
    err   = circ_err(diff, np.deg2rad(30))
    cat_a = np.rad2deg(err) > 10   # (a) 방향 오차
    cat_b = ~cat_a                 # (b) 방향 OK·위치 오류
    edge_b = q_ratio(hv_ng, cat_b)
    print(f"  {label:>8}  {len(ng):>6}  "
          f"  {cat_a.sum():>4}({cat_a.mean():>5.1%})  "
          f"  {cat_b.sum():>4}({cat_b.mean():>5.1%})  "
          f"  {edge_b:.1%}")

# ── [1D] downscale orientation ±10° 정확도 ───────────────────────────────
print()
print(SEP)
print("[1D] 축소 pair dominant orientation 오차 (기댓값 0°, ±10° 이내 비율)")
print(f"  {'배율':>5}  {'버전':>8}  {'재검출쌍':>8}  {'±10%':>7}  {'중앙오차':>8}")
print("  " + "-" * 45)

for factor in (1.5, 2.0, 3.0):
    img_ds, T = downscaled_copy(gray0, factor)
    for label, xy0_v, ang0_v, sig0_v, og in [
        ("baseline", xy0_b, ang0_b, sig0_b, False),
        ("step1   ", xy0_1, ang0_1, sig0_1, True),
    ]:
        xy_ds, _, ang_ds, sig_ds, *_ = _pipeline(img_ds, ori_gauss=og)
        ia, ib = _find_reproj_pairs(xy0_v, sig0_v, xy_ds, sig_ds, T,
                                    pos_tol=2.0, scale_tol=0.5)
        if len(ia) == 0:
            print(f"  {factor:.1f}×  {label}  재검출 쌍 없음")
            continue
        diff = (ang_ds[ib] - ang0_v[ia]) % (2 * np.pi)
        # 기댓값 0° → 순환 거리 = min(diff, 2π-diff)
        errs  = np.abs(((diff + np.pi) % (2*np.pi)) - np.pi)
        pct10 = float((np.rad2deg(errs) < 10).mean())
        med   = float(np.rad2deg(np.median(errs)))
        print(f"  {factor:.1f}×  {label}  {len(ia):>8}쌍  {pct10:>7.1%}  {med:>7.1f}°")

print()
print("완료. (파일 저장 없음)")
