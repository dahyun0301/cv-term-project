# experiments/diag_e1b_wrongdist.py
# baseline(전 플래그 OFF) 2x/3x 축소에서 오답 매칭이 정답 위치에서
# 얼마나 떨어져 있는지 거리 분포를 출력한다.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, correct_matches

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                       'set1_take4', 'frame_000.jpg')

# baseline: 모든 플래그 OFF
BASELINE = dict(rotate_grid=False, subpixel=False, contrast_kps=False, edge_kps=False,
                trilinear=False, multi_ori=False, clip_desc=False)

BINS = [2, 8, 20, 50]  # 경계값; 첫 bin은 tol=2px 이상이므로 2~8px부터

def dist_bins(dists, bins):
    """bins = [b0, b1, b2, ...] → [b0,b1), [b1,b2), [b2,b3), [b3,∞) 카운트"""
    edges = bins + [np.inf]
    counts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        counts.append(int(np.sum((dists >= lo) & (dists < hi))))
    return counts

def wrong_dists(gray_a, factor):
    img_b, T = downscaled_copy(gray_a, factor)
    xy_a, d_a = sift(gray_a, **BASELINE)
    xy_b, d_b = sift(img_b,  **BASELINE)
    matches = ratio_test_match(d_a, d_b)
    if len(matches) == 0:
        return np.array([])

    ok = correct_matches(xy_a, xy_b, matches, T, tol=2.0)
    wrong = matches[~ok]
    if len(wrong) == 0:
        return np.array([])

    # 각 오답 매칭: T로 투영한 위치 vs 실제 매칭된 위치
    p  = xy_a[wrong[:, 0]].astype(np.float64)           # (K, 2)
    ph = np.c_[p, np.ones(len(p))] @ T.T                # (K, 3) homogeneous
    proj   = ph[:, :2] / ph[:, 2:3]                     # (K, 2) projected
    actual = xy_b[wrong[:, 1]].astype(np.float64)       # (K, 2) matched

    dists = np.linalg.norm(proj - actual, axis=1)
    return dists, len(matches), int(ok.sum())

print("=" * 60)
print("베이스라인 오답 매칭 거리 분포 (tol=2px 기준)")
print("=" * 60)

for factor in (2.0, 3.0):
    result = wrong_dists(cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE), factor)
    if isinstance(result, tuple):
        dists, n_match, n_ok = result
    else:
        print(f"\n[{factor:.0f}x] 매칭 없음")
        continue

    n_wrong = len(dists)
    counts = dist_bins(dists, BINS)
    labels = ["2~8px", "8~20px", "20~50px", "50px+"]

    print(f"\n[{factor:.0f}x 축소]  전체 매칭={n_match}  정답={n_ok}  오답={n_wrong}")
    print(f"  {'구간':<10}  {'개수':>6}  {'비율':>7}  {'누적':>7}")
    cum = 0
    for lab, cnt in zip(labels, counts):
        cum += cnt
        pct  = cnt / max(n_wrong, 1) * 100
        cpct = cum / max(n_wrong, 1) * 100
        print(f"  {lab:<10}  {cnt:>6}  {pct:>6.1f}%  {cpct:>6.1f}%")

    # 중앙값·평균
    med  = float(np.median(dists))
    mean = float(np.mean(dists))
    p90  = float(np.percentile(dists, 90))
    print(f"  중앙값={med:.1f}px  평균={mean:.1f}px  90th pct={p90:.1f}px")

print()
print("해석 힌트:")
print("  2~8px 집중 → 짝은 맞으나 위치 어긋남 (서브픽셀 보정 근거)")
print("  8px+ 다수  → 디스크립터 오매칭 (다른 특징점이 비슷하게 보임)")
