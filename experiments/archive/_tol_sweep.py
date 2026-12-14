import json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

from src.pano.homography import dlt
from src.pano.sift_desc import sift, harris_sift
from src.pano.match import ratio_test_match
from test_pairs import correct_matches
import cv2

ROOT = os.path.join(os.path.dirname(__file__), '..')

def apply_H(H, xy):
    h = np.c_[xy, np.ones(len(xy))] @ H.T
    return h[:, :2] / h[:, 2:3]

def loo_errors(src, dst):
    n = len(src)
    errs = np.zeros(n)
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        H_loo = dlt(src[idx], dst[idx])
        proj = apply_H(H_loo, src[[i]])[0]
        errs[i] = np.linalg.norm(proj - dst[i])
    return errs

# ── [1] 0-1 8점 LOO ──────────────────────────────────────────────────────────
with open(os.path.join(ROOT, 'data', 'checkpoints_dense.json')) as f:
    dense = json.load(f)

c01 = np.array(dense['0-1'])
H8  = dlt(c01[:, :2], c01[:, 2:])
loo8 = loo_errors(c01[:, :2], c01[:, 2:])

print("[1] 0-1 8점 H LOO 오차:")
for i, l in enumerate(loo8):
    print(f"  점{i+1}: {l:.2f}px")
print(f"  평균={loo8.mean():.2f}px  최대={loo8.max():.2f}px")

# ── [2] tol sweep ─────────────────────────────────────────────────────────────
print()
SIFT_F = dict(rotate_grid=True, contrast_kps=True, subpixel=True, edge_kps=True,
              ori_gauss=True, trilinear=True, multi_ori=True, ori_parabola=True, clip_desc=True)
DESC_F = dict(rotate_grid=True, trilinear=True, multi_ori=True, ori_parabola=True, clip_desc=True)

g0 = cv2.imread(os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_000.jpg'), 0)
g1 = cv2.imread(os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_001.jpg'), 0)
g2 = cv2.imread(os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_002.jpg'), 0)

print("키포인트 계산 중...")
xy0s, d0s = sift(g0, **SIFT_F);     xy1s, d1s = sift(g1, **SIFT_F)
xy2s, d2s = sift(g2, **SIFT_F)
xy0h, d0h = harris_sift(g0, **DESC_F); xy1h, d1h = harris_sift(g1, **DESC_F)
xy2h, d2h = harris_sift(g2, **DESC_F)

c12  = np.array(dense['1-2'])
H10  = dlt(c12[:, :2], c12[:, 2:])

m01s = ratio_test_match(d0s, d1s);  m01h = ratio_test_match(d0h, d1h)
m12s = ratio_test_match(d1s, d2s);  m12h = ratio_test_match(d1h, d2h)

TOLS = (2, 4, 6, 8)
print("\n[2] tol별 precision (인접 프레임 두 쌍, dense H 기준)")
hdr = f"  {'쌍':<6}  {'검출기':<7}  {'매칭':>5}" + "".join(f"  tol={t}px" for t in TOLS)
print(hdr)
print("  " + "-" * (len(hdr) - 2))

cases = [
    ("0-1", m01s, H8,  xy0s, xy1s, "SIFT  "),
    ("0-1", m01h, H8,  xy0h, xy1h, "Harris"),
    ("1-2", m12s, H10, xy1s, xy2s, "SIFT  "),
    ("1-2", m12h, H10, xy1h, xy2h, "Harris"),
]
for pair, matches, H, xa, xb, label in cases:
    precs = [correct_matches(xa, xb, matches, H, tol=t).mean() for t in TOLS]
    row = f"  {pair:<6}  {label:<7}  {len(matches):>5}"
    row += "".join(f"  {p:>8.1%}" for p in precs)
    print(row)
