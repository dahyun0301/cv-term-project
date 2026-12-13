# experiments/diag_step3_ds.py
# step3 추가 진단 (downscale 쌍 대상)
#   [1] downscale 1.5/2/3× — 같은 scene point의 dominant orientation 차이 (기댓값 0°)
#       step2 vs step3 나란히
#   [ori_change] step2→step3 orientation 변화가 발생한 kp에서
#                step2 정답 매칭이 step3에서 오답/미매칭이 된 개수 (downscale별)
import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import sift, _assign_oris_multi
from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, correct_matches

FRAME0  = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                        'set1_take4', 'frame_000.jpg')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise', 'step3_ori_gauss')

N_OCT, N_SC, SIG0 = 4, 5, 1.6

STEP2 = dict(rotate_grid=True, contrast_kps=True, ori_gauss=False,
             subpixel=True, edge_kps=True, trilinear=False,
             multi_ori=False, clip_desc=False, upsample=False)
STEP3 = dict(rotate_grid=True, contrast_kps=True, ori_gauss=True,
             subpixel=True, edge_kps=True, trilinear=False,
             multi_ori=False, clip_desc=False, upsample=False)


def _pipeline(gray, ori_gauss=False):
    """edge_kps=True, subpixel=True 고정 파이프라인 — xy, desc, ang, sig 반환."""
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(dgs, subpixel=True,
                                                                   contrast_kps=True, edge_kps=True)
    if len(xy_det) == 0:
        return (np.zeros((0,2),np.float64), np.zeros((0,128),np.float32),
                np.zeros(0,np.float64), np.zeros(0,np.float64))
    xy_ori, ang_ori, sig_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigs_det, oct_idxs, s_idxs, multi_ori=False, ori_gauss=ori_gauss)
    from src.pano.sift_desc import _describe_multi
    desc = _describe_multi(ss, xy_ori, ang_ori, sig_ori, oct_ori, s_ori,
                           rotate_grid=True, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori


def _find_reproj_pairs(xy_a, xy_b, T, pos_tol=2.0):
    """T: img_a → img_b 변환. 위치 기준만으로 대응 쌍 탐색."""
    ph   = np.c_[xy_a, np.ones(len(xy_a))] @ T.T
    proj = ph[:, :2] / ph[:, 2:3]
    ia, ib = [], []
    for i in range(len(xy_a)):
        dists = np.linalg.norm(xy_b - proj[i], axis=1)
        j = int(np.argmin(dists))
        if dists[j] < pos_tol:
            ia.append(i); ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def _ang_circular_diff(a, b):
    """a - b 의 circular 차이, 결과 [-π, π]."""
    return ((a - b) + np.pi) % (2*np.pi) - np.pi


# ══════════════════════════════════════════════════════════════════════════════
print("파이프라인 실행 중...")
gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

# img_a (gray0) step2, step3
xy0_2, desc0_2, ang0_2, sig0_2 = _pipeline(gray0, ori_gauss=False)
xy0_3, desc0_3, ang0_3, sig0_3 = _pipeline(gray0, ori_gauss=True)
print(f"  img_a step2: {len(xy0_2)}kps  step3: {len(xy0_3)}kps")

# step2 vs step3 사이 img_a kp orientation 변화량
# 검출이 동일하므로 xy0_2[i] == xy0_3[i] — 1대1 대응
assert len(xy0_2) == len(xy0_3), (
    f"step2({len(xy0_2)}) ≠ step3({len(xy0_3)}): 검출 결과가 달라 1대1 대응 불가")

ang_diff_a = _ang_circular_diff(ang0_3, ang0_2)
changed_a_mask = np.rad2deg(np.abs(ang_diff_a)) > 10.0
n_changed_a = changed_a_mask.sum()
print(f"  img_a orientation 변화 (>10°): {n_changed_a}/{len(xy0_2)} ({n_changed_a/len(xy0_2):.1%})")

SEP  = "=" * 72
SEP2 = "-" * 72

lines = [SEP,
         "step3 추가 진단 — downscale 쌍 (1.5×/2.0×/3.0×)",
         "  img_a: frame_000.jpg",
         SEP, ""]

# ── [1] downscale dominant orientation 오차 ───────────────────────────────────
print("\n[1] downscale dominant orientation 오차")
lines += [SEP2,
          "[1] downscale 쌍 dominant orientation 오차 (기댓값=0°, pos_tol=2px)",
          f"  {'배율':>4}  {'버전':>6}  {'재검출쌍':>8}  "
          f"{'±10° 비율':>9}  {'중앙오차':>8}  {'±5° 비율':>9}"]

for factor in (1.5, 2.0, 3.0):
    img_b, T = downscaled_copy(gray0, factor)
    xy_b2, _, ang_b2, sig_b2 = _pipeline(img_b, ori_gauss=False)
    xy_b3, _, ang_b3, sig_b3 = _pipeline(img_b, ori_gauss=True)

    for label, xy0_v, ang0_v, xy_bv, ang_bv in [
        ("step2", xy0_2, ang0_2, xy_b2, ang_b2),
        ("step3", xy0_3, ang0_3, xy_b3, ang_b3),
    ]:
        ia, ib = _find_reproj_pairs(xy0_v, xy_bv, T, pos_tol=2.0)
        if len(ia) == 0:
            lines.append(f"  {factor:.1f}x  {label:>6}  재검출 쌍 없음")
            print(f"  [{factor:.1f}x {label}] 재검출 쌍 없음")
            continue
        # 기댓값 0° — ori는 scale 불변이므로 img_a와 img_b의 같은 scene point는 같은 방향
        errs = np.abs(_ang_circular_diff(ang_bv[ib], ang0_v[ia]))
        pct10 = float((np.rad2deg(errs) < 10.0).mean())
        pct5  = float((np.rad2deg(errs) <  5.0).mean())
        med   = float(np.rad2deg(np.median(errs)))
        lines.append(f"  {factor:.1f}x  {label:>6}  {len(ia):>8}쌍  "
                     f"{pct10:>9.1%}  {med:>7.1f}°  {pct5:>9.1%}")
        print(f"  [{factor:.1f}x {label}] 쌍={len(ia)}, ±10°={pct10:.1%}, 중앙={med:.1f}°, ±5°={pct5:.1%}")

lines.append("")

# ── [ori_change] step2→step3 orientation 변화 → 매칭 손실 ─────────────────────
print("\n[ori_change] orientation 변화 → 매칭 손실 분석")
lines += [SEP2,
          "[ori_change] step2→step3 dominant orientation이 바뀐 img_a kp(>10°)에서",
          "            step2 정답 → step3 오답/미매칭으로 바뀐 개수 (downscale별)",
          "",
          f"  img_a orientation 변화 kp 수: {n_changed_a}/{len(xy0_2)} "
          f"({n_changed_a/max(len(xy0_2),1):.1%})",
          "",
          f"  {'배율':>4}  "
          f"{'step2정답':>9}  {'변화kp관여step2정답':>18}  "
          f"{'step3정답':>9}  {'변화kp관여step3정답':>18}  "
          f"{'손실(정답→오답/미매칭)':>22}"]

changed_a_idxs = set(np.where(changed_a_mask)[0])

for factor in (1.5, 2.0, 3.0):
    img_b, T = downscaled_copy(gray0, factor)

    # step2 매칭
    xy_b2, desc_b2, _, _ = _pipeline(img_b, ori_gauss=False)
    m2   = ratio_test_match(desc0_2, desc_b2)
    ok2  = correct_matches(xy0_2, xy_b2, m2, T) if len(m2) else np.zeros(0, bool)
    # 정답 매칭의 img_a kp 인덱스 → set
    correct2_pairs  = set(map(tuple, m2[ok2].tolist())) if len(m2) else set()
    correct2_a_idxs = {pair[0] for pair in correct2_pairs}

    # step3 매칭
    xy_b3, desc_b3, _, _ = _pipeline(img_b, ori_gauss=True)
    m3   = ratio_test_match(desc0_3, desc_b3)
    ok3  = correct_matches(xy0_3, xy_b3, m3, T) if len(m3) else np.zeros(0, bool)
    correct3_pairs  = set(map(tuple, m3[ok3].tolist())) if len(m3) else set()
    correct3_a_idxs = {pair[0] for pair in correct3_pairs}

    # 변화 kp 중 step2 정답에 관여한 것
    changed_in_correct2 = changed_a_idxs & correct2_a_idxs
    # 그 중 step3에서 더 이상 정답이 아닌 것
    lost = changed_in_correct2 - correct3_a_idxs

    # 변화 kp 중 step3 정답에 새로 관여한 것 (보너스 정보)
    changed_in_correct3 = changed_a_idxs & correct3_a_idxs

    n_ok2 = int(ok2.sum()) if len(ok2) else 0
    n_ok3 = int(ok3.sum()) if len(ok3) else 0

    lines.append(
        f"  {factor:.1f}x  "
        f"{n_ok2:>9}  {len(changed_in_correct2):>18}  "
        f"{n_ok3:>9}  {len(changed_in_correct3):>18}  "
        f"{len(lost):>22}")
    print(f"  [{factor:.1f}x] step2정답={n_ok2}, 변화kp관여={len(changed_in_correct2)}, "
          f"step3정답={n_ok3}, 변화kp관여={len(changed_in_correct3)}, 손실={len(lost)}")

lines += ["",
          "  손실: (step2 정답 & 변화 kp 관여) → step3에서 해당 img_a kp가 정답 매칭 없음",
          "  img_a kp orientation 변화 임계값: 10°",
          ""]

# ── img_a orientation 변화 분포 ───────────────────────────────────────────────
lines += [SEP2,
          "[img_a orientation 변화 분포] step2→step3 각도 변화량",
          f"  전체 kp: {len(xy0_2)}"]
deg_diffs = np.rad2deg(np.abs(ang_diff_a))
for lo, hi in [(0,5),(5,10),(10,20),(20,45),(45,90),(90,180)]:
    n = int(((deg_diffs >= lo) & (deg_diffs < hi)).sum())
    lines.append(f"  [{lo:>3}°, {hi:>3}°): {n:>5} ({n/len(xy0_2):.1%})")
lines.append("")

# ── 저장 ─────────────────────────────────────────────────────────────────────
txt_path = os.path.join(OUT_DIR, 'diag_ds.txt')
out = "\n".join(lines)
print("\n" + SEP)
print(out)
with open(txt_path, 'w', encoding='utf-8') as f:
    f.write(out + "\n")
print(f"\n저장: {txt_path}")
