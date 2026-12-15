"""
eval_set2_checkpoints.py — Set 2 체크포인트 reprojection error 계산

사전 조건: data/checkpoints_set2.json 가 존재해야 함.
  (python scripts/make_checkpoints_set2.py 로 생성)

E9와 완전히 동일한 H 사용:
  set2_take5, SIFT_FINAL_FLAGS, ratio=0.75, ransac n_iter=500 tau=3.0 seed=0

검증: matches=26, inliers=9, mean_residual=0.7348px — 불일치 시 종료.

저장 (기존 E9 파일 미수정):
  results/E9/set2_checkpoint_error.csv
  results/E9/set2_checkpoint_error.jpg

사용법:
  python scripts/eval_set2_checkpoints.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import json
import numpy as np
import cv2
import csv
import glob as _glob

from src.pano.sift_desc  import sift
from src.pano.match      import ratio_test_match
from src.pano.homography import ransac, reproj_error

ROOT      = os.path.join(os.path.dirname(__file__), '..')
SET2_DIR  = os.path.join(ROOT, 'data', 'frames', 'set2_take5')
CKPT_PATH = os.path.join(ROOT, 'data', 'checkpoints_set2.json')
OUT_DIR   = os.path.join(ROOT, 'results', 'E9')

SIFT_FINAL_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=True, edge_kps=True, subpixel=True,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)
RATIO       = 0.75
RANSAC_ITER = 500
RANSAC_TAU  = 3.0
SEED        = 0

# ── 체크포인트 로드 ───────────────────────────────────────────────────────────
if not os.path.exists(CKPT_PATH):
    print(f"오류: {CKPT_PATH} 없음.")
    print("먼저 실행: python scripts/make_checkpoints_set2.py")
    sys.exit(1)

with open(CKPT_PATH, 'r', encoding='utf-8') as f:
    ckpts = json.load(f)
pts_raw = ckpts["0-1"]   # [[x,y,x',y'], ...]
src_ck  = np.array([[p[0], p[1]] for p in pts_raw], dtype=np.float64)
dst_ck  = np.array([[p[2], p[3]] for p in pts_raw], dtype=np.float64)
print(f"체크포인트 로드: {len(pts_raw)}점")

# ── H 재계산 (E9와 동일) ───────────────────────────────────────────────────────
frames = sorted(_glob.glob(os.path.join(SET2_DIR, '*.jpg')))
assert len(frames) >= 2, f"프레임 부족: {SET2_DIR}"

bgr_a  = cv2.imread(frames[0])
bgr_b  = cv2.imread(frames[1])
gray_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2GRAY)
gray_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2GRAY)

xy_a, da = sift(gray_a, **SIFT_FINAL_FLAGS)
xy_b, db = sift(gray_b, **SIFT_FINAL_FLAGS)
m = ratio_test_match(da, db, RATIO)
H, inliers = ransac(xy_a[m[:, 0]], xy_b[m[:, 1]],
                    n_iter=RANSAC_ITER, tau=RANSAC_TAU, seed=SEED)

n_matches = len(m)
n_inliers = int(inliers.sum())
mean_res  = float(reproj_error(H, xy_a[m[:, 0]][inliers],
                                   xy_b[m[:, 1]][inliers]).mean())

print(f"재현 확인: matches={n_matches}, inliers={n_inliers}, mean_residual={mean_res:.4f}px")

EXPECT_MATCHES  = 26
EXPECT_INLIERS  = 9
EXPECT_RESIDUAL = 0.7348

ok = (n_matches == EXPECT_MATCHES and
      n_inliers == EXPECT_INLIERS and
      abs(mean_res - EXPECT_RESIDUAL) < 0.001)
if not ok:
    print(f"오류: 재현 불일치 — "
          f"예상 matches={EXPECT_MATCHES} inliers={EXPECT_INLIERS} "
          f"residual={EXPECT_RESIDUAL}")
    print("H 계산을 중단합니다. E9 설정과 다릅니다.")
    sys.exit(1)
print("재현 확인 통과.")

# ── reprojection error 계산 ───────────────────────────────────────────────────
errs = reproj_error(H, src_ck, dst_ck)
mean_err = float(errs.mean())
max_err  = float(errs.max())

print(f"\n체크포인트 reproj error:")
print(f"  {'#':>2}  {'src_x':>7}  {'src_y':>7}  {'dst_x':>7}  {'dst_y':>7}  {'err(px)':>9}")
print(f"  {'-'*52}")
for i, (err, (xa,ya), (xb,yb)) in enumerate(zip(errs, src_ck, dst_ck), 1):
    print(f"  {i:>2}  {xa:>7.1f}  {ya:>7.1f}  {xb:>7.1f}  {yb:>7.1f}  {err:>9.2f}")
print(f"  {'-'*52}")
print(f"  mean={mean_err:.2f}px  max={max_err:.2f}px")

# ── CSV 저장 ─────────────────────────────────────────────────────────────────
csv_path = os.path.join(OUT_DIR, 'set2_checkpoint_error.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['ckpt_id', 'src_x', 'src_y', 'dst_x', 'dst_y', 'reproj_err_px'])
    for i, (err, (xa,ya), (xb,yb)) in enumerate(zip(errs, src_ck, dst_ck), 1):
        wr.writerow([i, f'{xa:.2f}', f'{ya:.2f}', f'{xb:.2f}', f'{yb:.2f}', f'{err:.4f}'])
    wr.writerow(['mean', '', '', '', '', f'{mean_err:.4f}'])
    wr.writerow(['max',  '', '', '', '', f'{max_err:.4f}'])
print(f"\n저장: {csv_path}")

# ── 시각화: frame_001 위에 dst(클릭) + H(예측) 점 + 연결선 ───────────────────
def _proj(H, pts):
    h = np.c_[pts, np.ones(len(pts))] @ H.T
    return h[:, :2] / h[:, 2:3]

pred_ck = _proj(H, src_ck)   # H로 예측한 frame_001 좌표

vis = bgr_b.copy()
for i, (d, p, err) in enumerate(zip(dst_ck, pred_ck, errs), 1):
    dx, dy = int(round(d[0])), int(round(d[1]))
    px, py = int(round(p[0])), int(round(p[1]))
    # 연결선
    cv2.line(vis, (dx, dy), (px, py), (0, 165, 255), 1, cv2.LINE_AA)
    # 클릭한 점 (파랑)
    cv2.circle(vis, (dx, dy), 7, (255, 100, 0), -1)
    cv2.circle(vis, (dx, dy), 7, (255, 255, 255), 1)
    # 예측 점 (빨강)
    cv2.drawMarker(vis, (px, py), (0, 0, 220), cv2.MARKER_CROSS, 14, 2)
    # 번호·오차
    cv2.putText(vis, f'{i}:{err:.1f}px', (dx + 8, dy - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(vis, f'{i}:{err:.1f}px', (dx + 8, dy - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

# 범례
cv2.circle(vis, (12, vis.shape[0]-40), 7, (255, 100, 0), -1)
cv2.putText(vis, 'clicked (dst)', (24, vis.shape[0]-36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
cv2.putText(vis, 'clicked (dst)', (24, vis.shape[0]-36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
cv2.drawMarker(vis, (12, vis.shape[0]-18), (0,0,220), cv2.MARKER_CROSS, 14, 2)
cv2.putText(vis, f'H projected  mean={mean_err:.2f}px  max={max_err:.2f}px',
            (24, vis.shape[0]-14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
cv2.putText(vis, f'H projected  mean={mean_err:.2f}px  max={max_err:.2f}px',
            (24, vis.shape[0]-14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

jpg_path = os.path.join(OUT_DIR, 'set2_checkpoint_error.jpg')
cv2.imwrite(jpg_path, vis)
print(f"저장: {jpg_path}")
