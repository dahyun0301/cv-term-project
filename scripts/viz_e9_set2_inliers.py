"""
viz_e9_set2_inliers.py — E9 Set 2 inlier 시각화 (기존 결과 파일 미수정)
저장:
  results/E9/set2_inliers.jpg  — 두 프레임 나란히 + inlier 선
  results/E9/set2_inliers.csv  — inlier 9개 좌표

E9와 완전히 동일한 조건:
  set2_take5, SIFT_FINAL_FLAGS, ratio=0.75, ransac n_iter=500 tau=3.0 seed=0
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2
import csv
import glob as _glob

from src.pano.sift_desc  import sift
from src.pano.match      import ratio_test_match
from src.pano.homography import ransac

ROOT     = os.path.join(os.path.dirname(__file__), '..')
SET2_DIR = os.path.join(ROOT, 'data', 'frames', 'set2_take5')
OUT_DIR  = os.path.join(ROOT, 'results', 'E9')

SIFT_FINAL_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=True, edge_kps=True, subpixel=True,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)
RATIO       = 0.75
RANSAC_ITER = 500
RANSAC_TAU  = 3.0
SEED        = 0   # E9에서 pair i=0 → seed=i=0

frames = sorted(_glob.glob(os.path.join(SET2_DIR, '*.jpg')))
assert len(frames) >= 2, f"set2_take5 프레임 부족: {SET2_DIR}"

bgr_a = cv2.imread(frames[0])
bgr_b = cv2.imread(frames[1])
gray_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2GRAY)
gray_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2GRAY)

xy_a, da = sift(gray_a, **SIFT_FINAL_FLAGS)
xy_b, db = sift(gray_b, **SIFT_FINAL_FLAGS)
m = ratio_test_match(da, db, RATIO)
print(f"matches: {len(m)}")

H, inliers = ransac(xy_a[m[:, 0]], xy_b[m[:, 1]],
                    n_iter=RANSAC_ITER, tau=RANSAC_TAU, seed=SEED)
print(f"inliers: {int(inliers.sum())}")
assert len(m) == 26 and int(inliers.sum()) == 9, \
    f"재현 불일치: matches={len(m)}, inliers={inliers.sum()}"

src_inl = xy_a[m[:, 0]][inliers]   # (9, 2)
dst_inl = xy_b[m[:, 1]][inliers]   # (9, 2)

# ── CSV 저장 ──────────────────────────────────────────────────────────────────
csv_path = os.path.join(OUT_DIR, 'set2_inliers.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['idx', 'frame0_x', 'frame0_y', 'frame1_x', 'frame1_y'])
    for i, (s, d) in enumerate(zip(src_inl, dst_inl)):
        wr.writerow([i + 1, f'{s[0]:.2f}', f'{s[1]:.2f}',
                             f'{d[0]:.2f}', f'{d[1]:.2f}'])
print(f"저장: {csv_path}")

# ── 시각화 ───────────────────────────────────────────────────────────────────
h_a, w_a = bgr_a.shape[:2]
h_b, w_b = bgr_b.shape[:2]
h_out = max(h_a, h_b)
canvas = np.zeros((h_out, w_a + w_b, 3), dtype=np.uint8)
canvas[:h_a, :w_a]        = bgr_a
canvas[:h_b, w_a:w_a+w_b] = bgr_b

# 구분선
canvas[:, w_a - 1 : w_a + 1] = (60, 60, 60)

rng = np.random.default_rng(42)
for s, d in zip(src_inl, dst_inl):
    col = tuple(int(c) for c in rng.integers(80, 230, 3))
    pt_a = (int(round(s[0])), int(round(s[1])))
    pt_b = (int(round(d[0])) + w_a, int(round(d[1])))
    cv2.line(canvas, pt_a, pt_b, col, 1, cv2.LINE_AA)
    cv2.circle(canvas, pt_a, 5, col, -1)
    cv2.circle(canvas, pt_b, 5, col, -1)

# 레이블
cv2.putText(canvas, f'frame_000  ({w_a}x{h_a})',
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(canvas, f'frame_001  ({w_b}x{h_b})',
            (w_a + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(canvas, f'inliers: 9 / 26 matches  (ratio=0.75, tau=3.0px)',
            (10, h_out - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

jpg_path = os.path.join(OUT_DIR, 'set2_inliers.jpg')
cv2.imwrite(jpg_path, canvas)
print(f"저장: {jpg_path}")
