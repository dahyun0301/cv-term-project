# experiments/diag_e1a.py — E1a 채점 경로 5가지 검증 (수정 없음, 숫자만 확인)
import json, os, sys
import numpy as np
import cv2

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))

from src.pano.homography import dlt, reproj_error
from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match
from test_pairs import correct_matches

FRAME0 = os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_000.jpg')
FRAME1 = os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_001.jpg')
FRAME2 = os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_002.jpg')
CKPT_PATH = os.path.join(ROOT, 'data', 'checkpoints.json')
OUT_DIR   = os.path.join(ROOT, 'results', 'debug')
os.makedirs(OUT_DIR, exist_ok=True)

SIFT_FLAGS = dict(rotate_grid=True, contrast_kps=True, subpixel=True, edge_kps=True,
                  ori_gauss=True, trilinear=True, multi_ori=True, ori_parabola=True, clip_desc=True)
CKPT_TOL = 4.0


# ── H 계산 헬퍼 ───────────────────────────────────────────────────────────────

def load_H_ckpt(key):
    """checkpoints.json → DLT H.  (run.py와 동일한 코드 경로)"""
    with open(CKPT_PATH, 'r', encoding='utf-8') as f:
        ckpt = json.load(f)
    corr    = np.array(ckpt[key], dtype=np.float64)  # (N,4)
    pts_src = corr[:, :2]
    pts_dst = corr[:, 2:]
    H       = dlt(pts_src, pts_dst)
    errs    = reproj_error(H, pts_src, pts_dst)
    return H, pts_src, pts_dst, errs


def get_opencv_H(gray_a, gray_b):
    """OpenCV SIFT + findHomography (run.py get_reference_H 와 동일)."""
    sift_cv = cv2.SIFT_create()
    kp_a, da = sift_cv.detectAndCompute(gray_a, None)
    kp_b, db = sift_cv.detectAndCompute(gray_b, None)
    bf   = cv2.BFMatcher(cv2.NORM_L2)
    knn  = bf.knnMatch(da, db, k=2)
    good = [m for m, n in knn if m.distance < 0.75 * n.distance]
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    H, _  = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 3.0)
    return H


def apply_H(H, xy):
    """(N,2) 점들을 H로 변환 → (N,2)."""
    h = np.c_[xy, np.ones(len(xy))] @ H.T
    return h[:, :2] / h[:, 2:3]


# ── 쌍별 분석 ─────────────────────────────────────────────────────────────────

def analyze_pair(pair_key, gray_a, gray_b):
    h_a, w_a = gray_a.shape
    h_b, w_b = gray_b.shape

    H_ck, pts_src, pts_dst, ck_errs = load_H_ckpt(pair_key)
    H_cv = get_opencv_H(gray_a, gray_b)

    sep = '─' * 62
    print(f"\n{'━'*62}")
    print(f"  쌍: {pair_key}   frame_a={w_a}×{h_a}  frame_b={w_b}×{h_b}")
    print(f"{'━'*62}")

    # ── [1] 채점 경로 검증 ────────────────────────────────────────────────────
    print(f"\n[1] H_ckpt를 체크포인트 점에 correct_matches 적용 (tol={CKPT_TOL}px)")
    n_pts       = len(pts_src)
    fake_m      = np.column_stack([np.arange(n_pts), np.arange(n_pts)])
    ok_ck_self  = correct_matches(pts_src, pts_dst, fake_m, H_ck, tol=CKPT_TOL)
    proj_pts    = apply_H(H_ck, pts_src)
    print(f"  {'#':>2}  {'src(x,y)':>18}  {'proj(x,y)':>18}  {'dst(x,y)':>18}  {'dist':>6}  OK?")
    for i in range(n_pts):
        d = np.linalg.norm(proj_pts[i] - pts_dst[i])
        print(f"  {i+1:>2}  ({pts_src[i,0]:6.1f},{pts_src[i,1]:6.1f})"
              f"  ({proj_pts[i,0]:6.1f},{proj_pts[i,1]:6.1f})"
              f"  ({pts_dst[i,0]:6.1f},{pts_dst[i,1]:6.1f})"
              f"  {d:6.2f}px  {'OK' if d < CKPT_TOL else 'NG'}")
    print(f"  → {ok_ck_self.sum()}/{n_pts}점 통과  (reproj 평균={ck_errs.mean():.2f}px 최대={ck_errs.max():.2f}px)")

    # ── [2] 두 H 비교 ─────────────────────────────────────────────────────────
    print(f"\n[2] 두 H 비교 — frame_a 5개 점에서 H_ckpt vs OpenCV H 위치 차이")
    test_pts   = np.array([[0.,0.],[w_a-1.,0.],[0.,h_a-1.],[w_a-1.,h_a-1.],[w_a/2.,h_a/2.]])
    names      = ["좌상", "우상", "좌하", "우하", "중앙"]
    proj_ck    = apply_H(H_ck, test_pts)
    proj_cv    = apply_H(H_cv, test_pts)
    diffs      = np.linalg.norm(proj_ck - proj_cv, axis=1)
    print(f"  {'위치':<4}  {'src':>16}  {'→H_ckpt':>16}  {'→H_cv':>16}  {'차이':>7}")
    for name, src, pc, pv, d in zip(names, test_pts, proj_ck, proj_cv, diffs):
        print(f"  {name:<4}  ({src[0]:5.0f},{src[1]:5.0f})  "
              f"({pc[0]:6.1f},{pc[1]:6.1f})  ({pv[0]:6.1f},{pv[1]:6.1f})  {d:6.1f}px")
    print(f"  → 평균 차이: {diffs.mean():.1f}px   최대: {diffs.max():.1f}px")

    # ── [3+4] SIFT 매칭 계산 ─────────────────────────────────────────────────
    print(f"\n[3+4] SIFT 매칭 → 정답/오답 분석  (최종 플래그 ①~⑥)")
    xy_a, desc_a = sift(gray_a, **SIFT_FLAGS)
    xy_b, desc_b = sift(gray_b, **SIFT_FLAGS)
    matches = ratio_test_match(desc_a, desc_b)
    n_m = len(matches)
    print(f"  kps_a={len(xy_a)}  kps_b={len(xy_b)}  매칭={n_m}")

    if n_m == 0:
        print("  매칭 없음 — 이후 항목 건너뜀")
        return

    ok_ck      = correct_matches(xy_a, xy_b, matches, H_ck, tol=CKPT_TOL)
    ok_cv_2px  = correct_matches(xy_a, xy_b, matches, H_cv, tol=2.0)
    ok_cv_4px  = correct_matches(xy_a, xy_b, matches, H_cv, tol=CKPT_TOL)
    ok_ck_2px  = correct_matches(xy_a, xy_b, matches, H_ck, tol=2.0)

    print(f"\n  채점 행렬 (H × tol):")
    print(f"  {'':14}  tol=2px          tol=4px")
    print(f"  H_ckpt   :  {ok_ck_2px.sum():4d}/{n_m} = {ok_ck_2px.mean():.1%}    "
          f"{ok_ck.sum():4d}/{n_m} = {ok_ck.mean():.1%}")
    print(f"  H_cv     :  {ok_cv_2px.sum():4d}/{n_m} = {ok_cv_2px.mean():.1%}    "
          f"{ok_cv_4px.sum():4d}/{n_m} = {ok_cv_4px.mean():.1%}")

    # ── [4] 겹치는 영역만 ────────────────────────────────────────────────────
    proj_a = apply_H(H_ck, xy_a[matches[:, 0]])
    in_b   = ((proj_a[:, 0] >= 0) & (proj_a[:, 0] < w_b) &
              (proj_a[:, 1] >= 0) & (proj_a[:, 1] < h_b))
    n_in = in_b.sum()
    ok_in     = ok_ck[in_b]
    ok_in_cv2 = ok_cv_2px[in_b]
    ok_in_cv4 = ok_cv_4px[in_b]

    print(f"\n[4] frame_a → H_ckpt → frame_b 내부 매칭: {n_in}/{n_m}개")
    print(f"  겹치는 영역만 채점:")
    print(f"  H_ckpt tol=4px : {ok_in.sum():4d}/{n_in} = {ok_in.mean():.1%}")
    print(f"  H_cv   tol=2px : {ok_in_cv2.sum():4d}/{n_in} = {ok_in_cv2.mean():.1%}")
    print(f"  H_cv   tol=4px : {ok_in_cv4.sum():4d}/{n_in} = {ok_in_cv4.mean():.1%}")

    # H-distance 분포
    proj_all = apply_H(H_ck, xy_a[matches[:, 0]])
    dist_all  = np.linalg.norm(proj_all - xy_b[matches[:, 1]], axis=1)
    dist_in   = dist_all[in_b]
    print(f"\n  H_ckpt 재투영 거리 (전체 {n_m}개):")
    print(f"    평균={dist_all.mean():.1f}px  중앙={np.median(dist_all):.1f}px  "
          f"std={dist_all.std():.1f}px")
    for t in (2, 4, 10, 20):
        print(f"    <{t:3d}px: {(dist_all < t).sum():4d}/{n_m} = {(dist_all < t).mean():.1%}")
    print(f"\n  H_ckpt 재투영 거리 (겹치는 영역 {n_in}개):")
    if n_in > 0:
        print(f"    평균={dist_in.mean():.1f}px  중앙={np.median(dist_in):.1f}px  "
              f"std={dist_in.std():.1f}px")
        for t in (2, 4, 10, 20):
            print(f"    <{t:3d}px: {(dist_in < t).sum():4d}/{n_in} = {(dist_in < t).mean():.1%}")

    # ── [3] 시각화 저장 ───────────────────────────────────────────────────────
    canvas_h = max(h_a, h_b)
    canvas   = np.zeros((canvas_h, w_a + w_b, 3), dtype=np.uint8)
    canvas[:h_a, :w_a]   = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
    canvas[:h_b, w_a:]   = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)

    GREEN = (0, 200, 0)
    RED   = (0, 0, 220)
    GRAY  = (100, 100, 100)

    for idx, (i, j) in enumerate(matches):
        x0_ = int(xy_a[i, 0]); y0_ = int(xy_a[i, 1])
        x1_ = int(xy_b[j, 0]) + w_a; y1_ = int(xy_b[j, 1])
        if not in_b[idx]:
            color = GRAY
        elif ok_ck[idx]:
            color = GREEN
        else:
            color = RED
        cv2.line(canvas, (x0_, y0_), (x1_, y1_), color, 1)
    for idx, (i, j) in enumerate(matches):
        x0_ = int(xy_a[i, 0]); y0_ = int(xy_a[i, 1])
        x1_ = int(xy_b[j, 0]) + w_a; y1_ = int(xy_b[j, 1])
        color = GRAY if not in_b[idx] else (GREEN if ok_ck[idx] else RED)
        r = 4 if ok_ck[idx] else 3
        cv2.circle(canvas, (x0_, y0_), r, color, -1)
        cv2.circle(canvas, (x1_, y1_), r, color, -1)

    # 체크포인트 점 표시
    for src, dst in zip(pts_src, pts_dst):
        cv2.circle(canvas, (int(src[0]), int(src[1])), 8, (0, 255, 255), 2)
        cv2.circle(canvas, (int(dst[0]) + w_a, int(dst[1])), 8, (0, 255, 255), 2)
        cv2.line(canvas, (int(src[0]), int(src[1])),
                 (int(dst[0]) + w_a, int(dst[1])), (0, 255, 255), 1)

    label = (f"{pair_key}: {ok_ck.sum()}/{n_m} OK(ckpt,4px) | "
             f"GREEN=ok RED=wrong GRAY=outside CYAN=ckpt")
    cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
    out_path = os.path.join(OUT_DIR, f"diag_{pair_key.replace('-','_')}_matches.jpg")
    cv2.imwrite(out_path, canvas)
    print(f"\n[3] 매칭 그림: {out_path}")
    print(f"    녹색=정답(H_ckpt 4px이내)  적색=오답  회색=frame_b 밖  청록=체크포인트")


# ── 메인 ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
    gray1 = cv2.imread(FRAME1, cv2.IMREAD_GRAYSCALE)
    gray2 = cv2.imread(FRAME2, cv2.IMREAD_GRAYSCALE)
    assert gray0 is not None and gray1 is not None and gray2 is not None, "프레임 로드 실패"

    with open(CKPT_PATH, 'r') as f:
        ckpt_keys = list(json.load(f).keys())
    print(f"체크포인트 키: {ckpt_keys}")

    analyze_pair('0-1', gray0, gray1)

    if '1-2' in ckpt_keys:
        analyze_pair('1-2', gray1, gray2)
    else:
        print("\n'1-2' 체크포인트 없음 — 건너뜀")
