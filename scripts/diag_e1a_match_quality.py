"""
진단: final SIFT 매칭 품질 — 오차 색상 + checkpoint 위치
  - pair 0-1, 1-2 각각 frame A 위에 점 색칠 (0-4px 초록, 4-16px 노랑, 16+px 빨강)
  - checkpoint 위치를 흰 ×로 표시
  - 오차 vs 이미지 중심까지 거리 상관계수 출력
  저장: results/E1a/diag/
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2
from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match
from src.pano.homography import dlt, reproj_error

FRAME_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4')
CKPT_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints.json')
CKPT_DENSE = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints_dense.json')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1a', 'diag')
os.makedirs(OUT_DIR, exist_ok=True)

SIFT_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=True, edge_kps=True, subpixel=True,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)

import json
# checkpoint 로드 (dense 우선, 없으면 sparse)
ckpt_path = CKPT_DENSE if os.path.exists(CKPT_DENSE) else CKPT_PATH
with open(ckpt_path, encoding='utf-8') as f:
    ckpt_all = json.load(f)
print(f"checkpoint: {os.path.basename(ckpt_path)}")


def load_frame(idx):
    p = os.path.join(FRAME_DIR, f"frame_{idx:03d}.jpg")
    bgr = cv2.imread(p)
    assert bgr is not None, f"파일 없음: {p}"
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return bgr, gray


def checkpoint_H(pair_key):
    corr = np.array(ckpt_all[pair_key], dtype=np.float64)
    return dlt(corr[:, :2], corr[:, 2:]), corr


def draw_match_quality(frame_bgr_a, frame_bgr_b,
                       xy_a, xy_b, matches, H, ckpt_corr, pair_key):
    """
    frame A 위에 매칭 src 점을 오차 크기로 색칠, checkpoint 위치를 × 표시.
    Returns: canvas (BGR image), errors array, distances array
    """
    h, w = frame_bgr_a.shape[:2]
    canvas = frame_bgr_a.copy()

    src = xy_a[matches[:, 0]]   # (K, 2)  x,y
    dst = xy_b[matches[:, 1]]   # (K, 2)

    errs = reproj_error(H, src, dst)   # (K,) px

    # 이미지 중심까지 거리
    cx, cy = w / 2, h / 2
    dists = np.sqrt((src[:, 0] - cx) ** 2 + (src[:, 1] - cy) ** 2)

    # 색칠: 초록(0-4) 노랑(4-16) 빨강(16+)
    for i, (e, (x, y)) in enumerate(zip(errs, src)):
        x, y = int(round(x)), int(round(y))
        if e < 4:
            col = (0, 200, 0)      # 초록
        elif e < 16:
            col = (0, 220, 220)    # 노랑 (BGR에서 노랑 = 0,220,220)
        else:
            col = (0, 0, 220)      # 빨강

        cv2.circle(canvas, (x, y), 3, col, -1)

    # checkpoint 위치: 흰 ×
    ckpt_src_pts = ckpt_corr[:, :2].astype(int)
    for (cx_p, cy_p) in ckpt_src_pts:
        s = 8
        cv2.line(canvas, (cx_p - s, cy_p - s), (cx_p + s, cy_p + s), (255, 255, 255), 2)
        cv2.line(canvas, (cx_p + s, cy_p - s), (cx_p - s, cy_p + s), (255, 255, 255), 2)

    # 범례
    n = len(errs)
    n04  = int((errs < 4).sum())
    n416 = int(((errs >= 4) & (errs < 16)).sum())
    n16p = int((errs >= 16).sum())
    cv2.putText(canvas, f"{pair_key}  n={n}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(canvas, f"<4px: {n04} ({n04/n:.0%})", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 1)
    cv2.putText(canvas, f"4-16px: {n416} ({n416/n:.0%})", (8, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 220), 1)
    cv2.putText(canvas, f"16+px: {n16p} ({n16p/n:.0%})", (8, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 1)
    cv2.putText(canvas, "x = checkpoint", (8, 114),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    return canvas, errs, dists


pairs = [("0-1", 0, 1), ("1-2", 1, 2)]

for pair_key, ia, ib in pairs:
    if pair_key not in ckpt_all:
        print(f"{pair_key}: checkpoint 없음 — 건너뜀")
        continue

    bgr_a, gray_a = load_frame(ia)
    bgr_b, gray_b = load_frame(ib)

    xy_a, d_a = sift(gray_a, **SIFT_FLAGS)
    xy_b, d_b = sift(gray_b, **SIFT_FLAGS)
    matches = ratio_test_match(d_a, d_b, ratio=0.75)
    print(f"{pair_key}: {len(xy_a)} kps_a, {len(xy_b)} kps_b, {len(matches)} matches")

    H, ckpt_corr = checkpoint_H(pair_key)

    canvas, errs, dists = draw_match_quality(
        bgr_a, bgr_b, xy_a, xy_b, matches, H, ckpt_corr, pair_key)

    # 상관계수 (전체 매칭)
    if len(errs) > 1:
        r = float(np.corrcoef(errs, dists)[0, 1])
        print(f"  오차 vs 중심거리 상관계수 r = {r:.4f}")
        cv2.putText(canvas,
                    f"corr(err,dist) = {r:.3f}",
                    (8, canvas.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # err<32px 매칭만으로 한 번 더 계산
        mask_lt32 = errs < 32
        if mask_lt32.sum() > 1:
            r_lt32 = float(np.corrcoef(errs[mask_lt32], dists[mask_lt32])[0, 1])
            print(f"  err<32px 매칭만 ({mask_lt32.sum()}개): r = {r_lt32:.4f}")
            cv2.putText(canvas,
                        f"corr(err<32px) = {r_lt32:.3f}  n={mask_lt32.sum()}",
                        (8, canvas.shape[0] - 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    out_path = os.path.join(OUT_DIR, f"match_quality_{pair_key}.jpg")
    cv2.imwrite(out_path, canvas)
    print(f"  저장: {out_path}")
    print(f"  err: mean={errs.mean():.2f}px median={np.median(errs):.2f}px max={errs.max():.2f}px")

print("완료")
