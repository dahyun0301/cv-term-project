# experiments/diag_ransac.py — RANSAC 검증 + 겹침 시각화
# 실행: python experiments/diag_ransac.py
#
# 확인 항목:
#   1. RANSAC 설정 (τ, 정규화, refit 여부)
#   2. refit 전·후 체크포인트 오차 비교
#   3. 인라이어/아웃라이어 공간 분포 그림
#   4. frame_a → frame_b 역방향 최근접 워프 겹침 그림
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2

from src.pano.sift_desc  import sift
from src.pano.match      import ratio_test_match
from src.pano.homography import dlt, reproj_error

FRAMES_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4')
CKPT_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints.json')
OUT_DIR    = os.path.join(os.path.dirname(__file__), '..', 'results', 'debug')

SIFT_FLAGS = dict(rotate_grid=True, contrast_kps=True, subpixel=True, edge_kps=True,
                  ori_gauss=True, trilinear=True, multi_ori=True, ori_parabola=True, clip_desc=True)

TAU     = 3.0    # RANSAC 인라이어 판정 임계값 (px)
N_ITER  = 500
SEED    = 0


# ── RANSAC (refit 전·후 모두 반환) ───────────────────────────────────────────

def ransac_with_before(src, dst, n_iter=N_ITER, tau=TAU, seed=SEED):
    """
    표준 RANSAC.  refit 전 best_H 도 함께 반환해 비교에 쓴다.

    Returns
    -------
    H_before : (3,3) — RANSAC 루프에서 고른 최선 H (refit 없음)
    H_after  : (3,3) — 인라이어 전체로 정규화 DLT 재적합
    inliers  : (K,) bool — H_after 기준 인라이어 마스크
    """
    rng = np.random.default_rng(seed)
    n   = len(src)
    best_inliers = np.zeros(n, dtype=bool)
    best_count   = 0
    best_H       = None

    for _ in range(n_iter):
        idx = rng.choice(n, 4, replace=False)
        try:
            H_cand = dlt(src[idx], dst[idx])
        except Exception:
            continue
        errs = reproj_error(H_cand, src, dst)
        mask = errs < tau
        if mask.sum() > best_count:
            best_count   = int(mask.sum())
            best_inliers = mask
            best_H       = H_cand

    H_before = best_H if best_H is not None else dlt(src, dst)

    # refit: 인라이어 전체로 정규화 DLT
    if best_count >= 4:
        H_after   = dlt(src[best_inliers], dst[best_inliers])
        in_after  = reproj_error(H_after, src, dst) < tau
    else:
        H_after  = H_before
        in_after = best_inliers

    return H_before, H_after, in_after


# ── 헬퍼 ─────────────────────────────────────────────────────────────────────

def ckpt_errors(H, pair_key):
    with open(CKPT_PATH, 'r', encoding='utf-8') as f:
        ckpts = json.load(f)
    if pair_key not in ckpts:
        return None
    corr = np.array(ckpts[pair_key], dtype=np.float64)
    return reproj_error(H, corr[:, :2], corr[:, 2:])


def nearest_warp_onto(src_color, H, dst_shape):
    H_inv  = np.linalg.inv(np.asarray(H, dtype=np.float64))
    h_d, w_d = dst_shape[:2]
    h_s, w_s = src_color.shape[:2]
    us = np.arange(w_d); vs = np.arange(h_d)
    uu, vv = np.meshgrid(us, vs)
    pts  = np.stack([uu.ravel(), vv.ravel(), np.ones(h_d * w_d)], axis=1)  # (N,3)
    proj = (H_inv @ pts.T).T
    w_   = proj[:, 2]
    safe = np.abs(w_) > 1e-8
    x0   = np.full(h_d * w_d, -1, dtype=int)
    y0   = np.full(h_d * w_d, -1, dtype=int)
    x0[safe] = np.round(proj[safe, 0] / w_[safe]).astype(int)
    y0[safe] = np.round(proj[safe, 1] / w_[safe]).astype(int)
    x0 = x0.reshape(h_d, w_d); y0 = y0.reshape(h_d, w_d)
    valid = (x0 >= 0) & (x0 < w_s) & (y0 >= 0) & (y0 < h_s)
    warped = np.zeros((h_d, w_d, 3), dtype=np.uint8)
    warped[valid] = src_color[y0[valid], x0[valid]]
    return warped, valid


def blend_overlay(base, warp, mask, alpha=0.5):
    out = base.copy()
    out[mask] = (alpha * warp[mask] + (1 - alpha) * base[mask]).astype(np.uint8)
    return out


# ── 인라이어 공간 분포 그림 ───────────────────────────────────────────────────

def save_inlier_distribution(gray_a, gray_b, src_pts, dst_pts, inliers, pair_key, out_dir):
    """
    두 프레임 각각에 인라이어(초록)·아웃라이어(빨강) 위치를 점으로 표시.
    좌: frame_a 위 src 좌표,  우: frame_b 위 dst 좌표.
    분포가 겹침 영역을 균형 있게 덮는지 확인하는 용도.
    """
    h0, w0 = gray_a.shape
    h1, w1 = gray_b.shape
    h = max(h0, h1)
    canvas = np.zeros((h, w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
    canvas[:h1, w0:] = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)

    for idx in range(len(src_pts)):
        col = (0, 220, 0) if inliers[idx] else (0, 0, 200)
        r   = 4 if inliers[idx] else 3
        cv2.circle(canvas, (int(src_pts[idx, 0]),      int(src_pts[idx, 1])),      r, col, -1)
        cv2.circle(canvas, (int(dst_pts[idx, 0]) + w0, int(dst_pts[idx, 1])),      r, col, -1)

    n_in  = int(inliers.sum())
    label = (f"{pair_key} | inliers={n_in}/{len(inliers)}={n_in/len(inliers):.0%}"
             f" | GREEN=inlier  RED=outlier")
    cv2.putText(canvas, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1)

    path = os.path.join(out_dir, f"inlier_dist_{pair_key.replace('-','_')}.jpg")
    cv2.imwrite(path, canvas)
    return path


# ── 메인 처리 ─────────────────────────────────────────────────────────────────

def process_pair(gray_a, gray_b, color_a, color_b, pair_key):
    sep = '=' * 60
    print(f"\n{sep}")
    print(f"쌍: {pair_key}")
    print(f"{sep}")

    # ── RANSAC 설정 출력 ─────────────────────────────────────
    print(f"  [RANSAC 설정]")
    print(f"    τ (인라이어 임계값) : {TAU} px")
    print(f"    반복 횟수           : {N_ITER}")
    print(f"    좌표 정규화         : dlt() 내부에서 항상 적용 (Hartley 1997)")
    print(f"    refit               : RANSAC 루프 후 인라이어 전체로 DLT 재적합 (있음)")

    # ── SIFT + 매칭 ──────────────────────────────────────────
    print("  SIFT 계산 중...")
    xy_a, desc_a = sift(gray_a, **SIFT_FLAGS)
    xy_b, desc_b = sift(gray_b, **SIFT_FLAGS)
    matches = ratio_test_match(desc_a, desc_b, ratio=0.75)
    print(f"  키포인트: A={len(xy_a)}, B={len(xy_b)}")
    print(f"  매칭(ratio=0.75): {len(matches)}개")

    if len(matches) < 4:
        print("  경고: 매칭 부족 — 건너뜀")
        return

    src_pts = xy_a[matches[:, 0]]
    dst_pts = xy_b[matches[:, 1]]

    # ── RANSAC (refit 전·후) ─────────────────────────────────
    H_before, H_after, inliers = ransac_with_before(src_pts, dst_pts)

    n_in  = int(inliers.sum())
    n_all = len(matches)
    print(f"\n  [결과]")
    print(f"    인라이어: {n_in} / {n_all}  ({n_in/n_all:.1%})")

    # ── 체크포인트 오차: refit 전 vs 후 ─────────────────────
    e_before = ckpt_errors(H_before, pair_key)
    e_after  = ckpt_errors(H_after,  pair_key)

    print(f"\n  [체크포인트 오차 비교]  ({pair_key})")
    if e_before is not None:
        print(f"    refit 전  : 평균={e_before.mean():.2f}px  최대={e_before.max():.2f}px")
        for i, e in enumerate(e_before):
            print(f"      점{i+1}: {e:.2f}px")
    if e_after is not None:
        print(f"    refit 후  : 평균={e_after.mean():.2f}px  최대={e_after.max():.2f}px")
        for i, e in enumerate(e_after):
            print(f"      점{i+1}: {e:.2f}px")
        if e_before is not None:
            delta = e_before.mean() - e_after.mean()
            print(f"    개선량: {delta:+.2f}px (양수=refit이 더 좋음)")

    # ── 인라이어 분포 그림 ───────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    dist_path = save_inlier_distribution(
        gray_a, gray_b, src_pts, dst_pts, inliers, pair_key, OUT_DIR)
    print(f"\n  [그림] 인라이어 분포: {dist_path}")

    # ── 겹침 오버레이 ────────────────────────────────────────
    warped, mask = nearest_warp_onto(color_a, H_after, color_b.shape)
    overlay      = blend_overlay(color_b, warped, mask, alpha=0.5)

    # 체크포인트: 실제(녹)·투영(황) 표시
    with open(CKPT_PATH, 'r', encoding='utf-8') as f:
        ckpts = json.load(f)
    if pair_key in ckpts:
        corr = np.array(ckpts[pair_key], dtype=np.float64)
        h_   = np.c_[corr[:, :2], np.ones(len(corr))] @ H_after.T
        proj = h_[:, :2] / h_[:, 2:3]
        for (_, __, x1, y1), (px, py) in zip(corr, proj):
            cv2.circle(overlay, (int(x1), int(y1)), 8, (0, 255, 0),   2)
            cv2.circle(overlay, (int(px), int(py)), 8, (0, 255, 255), 2)
            cv2.line(overlay, (int(x1), int(y1)), (int(px), int(py)), (0, 180, 255), 1)

    label = (f"{pair_key} | inliers={n_in}/{n_all} | tau={TAU}px | refit=ON"
             + (f" | ckpt_after={e_after.mean():.1f}px" if e_after is not None else ""))
    cv2.putText(overlay, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.60, (255, 255, 255), 2)

    ov_path = os.path.join(OUT_DIR, f"ransac_overlay_{pair_key.replace('-','_')}.jpg")
    cv2.imwrite(ov_path, overlay)
    print(f"  [그림] 겹침 오버레이:   {ov_path}")
    print(f"         ※ 녹색원=체크포인트 실제, 황색원=H 투영  (두 원이 붙을수록 좋음)")


def main():
    frames = []
    for i in range(3):
        p     = os.path.join(FRAMES_DIR, f"frame_00{i}.jpg")
        gray  = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        color = cv2.imread(p, cv2.IMREAD_COLOR)
        assert gray is not None, f"파일 없음: {p}"
        frames.append((gray, color))

    process_pair(frames[0][0], frames[1][0], frames[0][1], frames[1][1], "0-1")
    process_pair(frames[1][0], frames[2][0], frames[1][1], frames[2][1], "1-2")


if __name__ == "__main__":
    main()
