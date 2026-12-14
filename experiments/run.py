# experiments/run.py — 실험 실행 엔트리포인트
# 사용법: python experiments/run.py --exp E1a
#          python experiments/run.py --exp E1b
import argparse, csv, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2

EXPERIMENTS = ["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]

FRAME_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4')
FRAME0 = os.path.join(FRAME_DIR, 'frame_000.jpg')
FRAME1 = os.path.join(FRAME_DIR, 'frame_001.jpg')
FRAME2 = os.path.join(FRAME_DIR, 'frame_002.jpg')


# ── 헬퍼 ─────────────────────────────────────────────────────────────────────

def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"파일을 읽을 수 없음: {path}"
    return img


def save_matches_img(gray_a, gray_b, xy_a, xy_b, matches, path, label=""):
    """두 프레임을 가로로 붙이고 매칭 선을 그려 저장."""
    h0, w0 = gray_a.shape
    h1, w1 = gray_b.shape
    h = max(h0, h1)
    canvas = np.zeros((h, w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
    canvas[:h1, w0:] = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(42)
    for i, j in matches[:200]:
        x0_, y0_ = int(xy_a[i, 0]), int(xy_a[i, 1])
        x1_, y1_ = int(xy_b[j, 0]) + w0, int(xy_b[j, 1])
        color = tuple(int(c) for c in rng.integers(80, 230, 3))
        cv2.line(canvas, (x0_, y0_), (x1_, y1_), color, 1)
        cv2.circle(canvas, (x0_, y0_), 3, color, -1)
        cv2.circle(canvas, (x1_, y1_), 3, color, -1)
    if label:
        cv2.putText(canvas, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, canvas)


def save_matches_colored(gray_a, gray_b, xy_a, xy_b, matches, ok, path, label="",
                         max_draw=300):
    """정답(초록)/오답(빨강) 매칭을 구분해 저장. ok: bool array (K,)"""
    h0, w0 = gray_a.shape
    h1, w1 = gray_b.shape
    h = max(h0, h1)
    canvas = np.zeros((h, w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
    canvas[:h1, w0:] = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)
    GREEN = (0, 200, 0)
    RED   = (0, 0, 210)
    # 오답 먼저 그려서 정답이 위에 오도록
    for pass_ok in (False, True):
        drawn = 0
        for idx, (i, j) in enumerate(matches):
            if bool(ok[idx]) != pass_ok:
                continue
            if drawn >= max_draw:
                break
            x0_ = int(xy_a[i, 0]); y0_ = int(xy_a[i, 1])
            x1_ = int(xy_b[j, 0]) + w0; y1_ = int(xy_b[j, 1])
            col = GREEN if pass_ok else RED
            cv2.line(canvas, (x0_, y0_), (x1_, y1_), col, 1)
            cv2.circle(canvas, (x0_, y0_), 3, col, -1)
            cv2.circle(canvas, (x1_, y1_), 3, col, -1)
            drawn += 1
    n_ok  = int(ok.sum())
    n_all = len(ok)
    full_label = f"{label}  OK={n_ok}/{n_all}={n_ok/max(n_all,1):.0%}  GREEN=ok RED=wrong"
    cv2.putText(canvas, full_label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (220, 220, 220), 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, canvas)


CHECKPOINTS_PATH       = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints.json')
DENSE_CHECKPOINTS_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints_dense.json')
# 체크포인트 기반 채점 허용 오차:
#   클릭 오차 ~1-2px + DLT 잔차 ~1px → 합산 ~3px → 여유 포함 4px
CHECKPOINT_TOL = 4.0


def load_checkpoint_H(pair_key):
    """
    H 추정 우선순위:
      1) checkpoints_dense.json (전체 10점 최소제곱 DLT) — 존재하면 우선 사용
      2) checkpoints.json (5점 DLT) — fallback

    각 점의 재투영 오차를 출력하여 편향 여부를 확인할 수 있음.

    Returns (H, tol) or (None, None)
    """
    from src.pano.homography import dlt, reproj_error

    # dense 우선
    for path, label in [(DENSE_CHECKPOINTS_PATH, "dense"), (CHECKPOINTS_PATH, "sparse")]:
        if not os.path.exists(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            ckpt = json.load(f)
        if pair_key not in ckpt:
            continue

        corr    = np.array(ckpt[pair_key], dtype=np.float64)  # (N, 4)
        pts_src = corr[:, :2]
        pts_dst = corr[:, 2:]

        H    = dlt(pts_src, pts_dst)
        errs = reproj_error(H, pts_src, pts_dst)

        print(f"  체크포인트 H [{pair_key}] ({label}, {len(corr)}점 DLT)  "
              f"평균={errs.mean():.2f}px 최대={errs.max():.2f}px")
        for i, e in enumerate(errs):
            print(f"    점{i+1:>2}: {e:.2f}px")
        return H, CHECKPOINT_TOL

    return None, None


def get_reference_H(gray_a, gray_b):
    """
    OpenCV SIFT + findHomography로 인접 프레임의 참조 변환 추정.

    checkpoints.json이 없을 때만 사용하는 fallback.
    (cv2.findHomography, cv2.BFMatcher는 experiments/에서 허용)
    """
    sift_cv = cv2.SIFT_create()
    kp_a, da = sift_cv.detectAndCompute(gray_a, None)
    kp_b, db = sift_cv.detectAndCompute(gray_b, None)
    if da is None or db is None or len(kp_a) < 4 or len(kp_b) < 4:
        return None
    bf   = cv2.BFMatcher(cv2.NORM_L2)
    knn  = bf.knnMatch(da, db, k=2)
    good = [m for m, n in knn if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    H, _ = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 3.0)
    return H


def eval_pair(xy_a, desc_a, xy_b, desc_b, T, ratio=0.75, tol=2.0):
    """매칭 → 정답 개수·precision 반환. tol: correct_matches 허용 오차(px)."""
    from src.pano.match import ratio_test_match
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import correct_matches
    matches = ratio_test_match(desc_a, desc_b, ratio)
    if len(matches) == 0 or T is None:
        return matches, 0, 0, 0.0
    ok = correct_matches(xy_a, xy_b, matches, T, tol=tol)
    return matches, len(matches), int(ok.sum()), float(ok.mean())


# ── SIFT 최종 설정 (E2~E9에서 공통 사용) ────────────────────────────────────
# E1b stepwise 완료 후 최종 플래그로 업데이트. 현재 = A안 step3 (ori_gauss+edge_kps+subpixel).
SIFT_FINAL_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=True, edge_kps=True, subpixel=True,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)

RATIO_DEFAULT  = 0.75   # E2 기본 ratio
RANSAC_ITERS   = 500    # E4 기본 RANSAC 반복
RANSAC_TAU     = 3.0    # E4 기본 inlier threshold (px)
BLEND_BAND     = 50     # E6 기본 blend band 폭 (px)
FRAME_INTERVAL = 15     # E7 기본 프레임 간격


# ── E1a ──────────────────────────────────────────────────────────────────────

def run_e1a():
    """
    E1a: Harris vs SIFT 검출기 비교.
    둘 다 같은 기술자(최종 버전: 모든 플래그 True)를 붙여 비교.
    조건: set1_take4 인접 프레임 쌍 + frame_000 대 1.5/2/3× 축소본.
    """
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import downscaled_copy
    from src.pano.sift_desc import sift, harris_sift

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1a')
    os.makedirs(out_dir, exist_ok=True)

    # 최종 버전 플래그 (⑦ upsample 제외 — 속도 문제)
    sift_flags = dict(rotate_grid=True, subpixel=True, contrast_kps=True,
                      edge_kps=True, ori_gauss=True,
                      trilinear=True, multi_ori=True, ori_parabola=True, clip_desc=True)
    # harris_sift()는 탐색 단계 없이 기술자 플래그만 받음
    desc_flags = dict(rotate_grid=True, ori_gauss=True, trilinear=True,
                      multi_ori=True, ori_parabola=True, clip_desc=True)

    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)

    print("E1a: 키포인트 계산 중 (최종 버전 SIFT)...")
    xy0_sift, d0_sift = sift(gray0, **sift_flags)
    xy0_harr, d0_harr = harris_sift(gray0, **desc_flags)
    print(f"  SIFT kps: {len(xy0_sift)}, Harris kps: {len(xy0_harr)}")

    rows = []

    # ─ 인접 프레임 (frame0 ↔ frame1) ─
    # 우선순위: ① checkpoints.json DLT H (tol=4px) → ② OpenCV SIFT fallback (tol=2px)
    H_01, tol_01 = load_checkpoint_H('0-1')
    if H_01 is not None:
        h_source = "체크포인트 DLT"
    else:
        print("  checkpoints.json '0-1' 없음 → OpenCV SIFT fallback 사용")
        H_01 = get_reference_H(gray0, gray1)
        tol_01 = 2.0
        h_source = "OpenCV SIFT+findHomography*"
        if H_01 is None:
            print("  경고: 인접 프레임 참조 H 추정 실패.")
            tol_01 = 2.0

    xy1_sift, d1_sift = sift(gray1, **sift_flags)
    xy1_harr, d1_harr = harris_sift(gray1, **desc_flags)

    pair_label = f"frame0↔frame1 ({h_source})"
    for det_name, xy_a, desc_a, xy_b, desc_b in [
        ("SIFT",   xy0_sift, d0_sift, xy1_sift, d1_sift),
        ("Harris", xy0_harr, d0_harr, xy1_harr, d1_harr),
    ]:
        matches, n_m, n_ok, prec = eval_pair(
            xy_a, desc_a, xy_b, desc_b, H_01, tol=tol_01)
        rows.append((pair_label, det_name, len(xy_a), len(xy_b), n_m, n_ok, prec))
        img_path = os.path.join(out_dir, f"matches_adj_{det_name.lower()}.jpg")
        save_matches_img(gray0, gray1, xy_a, xy_b, matches, img_path,
                         f"adj {det_name}")
        print(f"  {det_name:6s}: kps_b={len(xy_b):4d}  매칭={n_m:4d}  "
              f"정답={n_ok:4d}  precision={prec:.1%}  (tol={tol_01:.0f}px)")

    # ─ 인접 프레임 (frame1 ↔ frame2) ─
    gray2 = load_gray(FRAME2)
    H_12, tol_12 = load_checkpoint_H('1-2')
    if H_12 is not None:
        h_source_12 = "체크포인트 DLT"
    else:
        print("  checkpoints '1-2' 없음 → OpenCV SIFT fallback 사용")
        H_12 = get_reference_H(gray1, gray2)
        tol_12 = 2.0
        h_source_12 = "OpenCV SIFT+findHomography*"

    xy2_sift, d2_sift = sift(gray2, **sift_flags)
    xy2_harr, d2_harr = harris_sift(gray2, **desc_flags)

    pair_label_12 = f"frame1↔frame2 ({h_source_12})"
    for det_name, xy_a, desc_a, xy_b, desc_b in [
        ("SIFT",   xy1_sift, d1_sift, xy2_sift, d2_sift),
        ("Harris", xy1_harr, d1_harr, xy2_harr, d2_harr),
    ]:
        matches, n_m, n_ok, prec = eval_pair(
            xy_a, desc_a, xy_b, desc_b, H_12, tol=tol_12)
        rows.append((pair_label_12, det_name, len(xy_a), len(xy_b), n_m, n_ok, prec))
        img_path = os.path.join(out_dir, f"matches_adj12_{det_name.lower()}.jpg")
        save_matches_img(gray1, gray2, xy_a, xy_b, matches, img_path,
                         f"adj12 {det_name}")
        print(f"  {det_name:6s}: kps_b={len(xy_b):4d}  매칭={n_m:4d}  "
              f"정답={n_ok:4d}  precision={prec:.1%}  (tol={tol_12:.0f}px)")

    # ─ 다운스케일 쌍 ─
    for factor in (1.5, 2.0, 3.0):
        pair_name = f"frame0 vs {factor:.1f}x"
        small, T = downscaled_copy(gray0, factor)
        print(f"E1a: {pair_name}...")

        xy_b_sift, d_b_sift = sift(small, **sift_flags)
        xy_b_harr, d_b_harr = harris_sift(small, **desc_flags)

        for det_name, xy_a, desc_a, xy_b, desc_b in [
            ("SIFT",   xy0_sift, d0_sift, xy_b_sift, d_b_sift),
            ("Harris", xy0_harr, d0_harr, xy_b_harr, d_b_harr),
        ]:
            matches, n_m, n_ok, prec = eval_pair(xy_a, desc_a, xy_b, desc_b, T)
            rows.append((pair_name, det_name, len(xy_a), len(xy_b), n_m, n_ok, prec))
            img_path = os.path.join(out_dir,
                f"matches_ds{factor:.0f}_{det_name.lower()}.jpg")
            save_matches_img(gray0, small, xy_a, xy_b, matches, img_path,
                             f"{factor:.1f}x {det_name}")
            print(f"  {det_name:6s}: kps_b={len(xy_b):4d}  매칭={n_m:4d}  "
                  f"정답={n_ok:4d}  precision={prec:.1%}")

    # ─ 결과 저장 ─
    summary_lines = [
        "=== E1a: Harris vs SIFT 검출기 (기술자: 최종 버전 플래그 ①~⑥) ===",
        f"  인접 프레임 0-1 T: {h_source}  (tol={tol_01:.0f}px)",
        f"  인접 프레임 1-2 T: {h_source_12}  (tol={tol_12:.0f}px)",
        "  다운스케일 T: test_pairs.downscaled_copy 정확한 행렬 (tol=2px)",
        "",
        f"{'쌍':<20} {'검출기':<8} {'kps_a':>6} {'kps_b':>6} "
        f"{'매칭':>6} {'정답':>6} {'precision':>10}",
        "-" * 70,
    ]
    for pair, det, ka, kb, nm, nok, prec in rows:
        summary_lines.append(
            f"{pair:<20} {det:<8} {ka:>6} {kb:>6} {nm:>6} {nok:>6} {prec:>9.1%}"
        )

    txt_path = os.path.join(out_dir, 'summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines) + '\n')

    csv_path = os.path.join(out_dir, 'results.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['pair', 'detector', 'kps_a', 'kps_b',
                     'matches', 'correct', 'precision'])
        for r in rows:
            wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])

    print('\n' + '\n'.join(summary_lines))
    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: SIFT가 Harris보다 축소 쌍에서 precision이 높으면 "
          "스케일 불변성이 효과적임을 확인할 수 있음.")


# ── E1b ──────────────────────────────────────────────────────────────────────

def run_e1b():
    """
    E1b: 강의 버전 베이스라인 → 7단계 누적 개선 → ablation.

    베이스라인: rotate_grid=True, contrast_kps=True (강의 필수 요소)
    개선 순서: ori_gauss → ⑤b multi_ori → ② subpixel → ③ edge_kps
               → ④ trilinear → ⑦ upsample → ⑥ clip_desc
    """
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import downscaled_copy, rotated_copy, correct_matches
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise')
    os.makedirs(out_dir, exist_ok=True)

    gray0 = load_gray(FRAME0)

    # ─ 평가 조건 (cond_name, img_b, T, ascii_slug) ─
    conditions = []
    for f in (1.5, 2.0, 3.0):
        img_b, T = downscaled_copy(gray0, f)
        conditions.append((f"{f:.1f}x 축소", img_b, T, f"ds{f:.1f}x".replace('.', '_')))
    for a in (15, 30, 90):
        img_b, T = rotated_copy(gray0, a)
        conditions.append((f"{a}deg 회전", img_b, T, f"rot{a}deg"))
    cond_names = [c[0] for c in conditions]

    # ─ 개별 평가 함수 ─
    def eval_flags(flags_dict, label, save_vis=False, vis_slug="run"):
        flag_str = ', '.join(k for k, v in flags_dict.items() if v) or '없음(베이스라인)'
        print(f"\n--- {label} ---")
        print(f"  활성 플래그: {flag_str}")
        xy_a, desc_a = sift(gray0, **flags_dict)
        print(f"  frame0 kps: {len(xy_a)}")

        rows = []
        for cond_name, img_b, T, cond_slug in conditions:
            xy_b, desc_b = sift(img_b, **flags_dict)
            matches = ratio_test_match(desc_a, desc_b)
            if len(matches) > 0:
                ok   = correct_matches(xy_a, xy_b, matches, T)
                n_ok = int(ok.sum())
                prec = float(ok.mean())
            else:
                ok   = np.zeros(0, bool)
                n_ok, prec = 0, 0.0
            n_m = len(matches)
            print(f"  {cond_name:<12}: 매칭={n_m:4d}  정답={n_ok:4d}  precision={prec:.1%}")
            rows.append((label, cond_name, len(xy_a), len(xy_b), n_m, n_ok, prec))
            if save_vis and n_m > 0:
                img_path = os.path.join(out_dir, f"{vis_slug}_{cond_slug}.jpg")
                save_matches_colored(gray0, img_b, xy_a, xy_b, matches, ok,
                                     img_path, label=f"{cond_name} | {label}")
        return rows

    # ─ 직전 단계와 나란히 비교표 출력 ─
    def print_diff(prev_rows, curr_rows, prev_label, curr_label):
        pl = prev_label[:18]; cl = curr_label[:18]
        print(f"\n{'조건':<13}  {'정답':>4} {'prec':>7}  |  {'정답':>4} {'prec':>7}  {'Δprec':>7}")
        print(f"{'':13}  {pl:>11}  |  {cl:>11}")
        print("  " + "─" * 54)
        for p, c in zip(prev_rows, curr_rows):
            d = c[6] - p[6]
            sign = '+' if d >= 0 else ''
            print(f"  {p[1]:<11}  {p[5]:>4} {p[6]:>7.1%}  |  {c[5]:>4} {c[6]:>7.1%}  {sign}{d:>6.1%}")

    # ══════════════════════════════════════════════════════════════════════════
    # 누적 개선 단계 정의: (레이블, 플래그 dict, vis_slug)
    # 베이스라인 = 강의 필수: rotate_grid + contrast_kps
    # ══════════════════════════════════════════════════════════════════════════
    steps = [
        ("베이스라인",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=False, subpixel=False,
              edge_kps=False, trilinear=False,  multi_ori=False, clip_desc=False, upsample=False),
         "s0_baseline"),
        ("+⑤a ori_gauss",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=False,
              edge_kps=False, trilinear=False,  multi_ori=False, clip_desc=False, upsample=False),
         "s1_ori_gauss"),
        ("+⑤b multi_ori",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=False,
              edge_kps=False, trilinear=False,  multi_ori=True,  ori_parabola=False, clip_desc=False, upsample=False),
         "s2_multi_ori"),
        ("+⑤c ori_parabola",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=False,
              edge_kps=False, trilinear=False,  multi_ori=True,  ori_parabola=True,  clip_desc=False, upsample=False),
         "s3_ori_parabola"),
        ("+② subpixel",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=True,
              edge_kps=False, trilinear=False,  multi_ori=True,  ori_parabola=True,  clip_desc=False, upsample=False),
         "s4_subpixel"),
        ("+③ edge_kps",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=True,
              edge_kps=True,  trilinear=False,  multi_ori=True,  ori_parabola=True,  clip_desc=False, upsample=False),
         "s5_edge_kps"),
        ("+④ trilinear",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=True,
              edge_kps=True,  trilinear=True,   multi_ori=True,  ori_parabola=True,  clip_desc=False, upsample=False),
         "s6_trilinear"),
        ("+⑦ upsample",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=True,
              edge_kps=True,  trilinear=True,   multi_ori=True,  ori_parabola=True,  clip_desc=False, upsample=True),
         "s7_upsample"),
        ("+⑥ clip_desc (최종)",
         dict(rotate_grid=True,  contrast_kps=True,  ori_gauss=True,  subpixel=True,
              edge_kps=True,  trilinear=True,   multi_ori=True,  ori_parabola=True,  clip_desc=True,  upsample=True),
         "s8_final"),
    ]

    # ── 단계별 실행 ───────────────────────────────────────────────────────────
    all_step_rows = []   # 각 단계의 rows (list of rows)
    all_csv_rows  = []

    for i, (label, flags, slug) in enumerate(steps):
        # 최종 단계만 vis 저장 (중간 단계는 용량 절약)
        save_vis = (i == len(steps) - 1)
        rows = eval_flags(flags, label, save_vis=save_vis, vis_slug=slug)
        all_step_rows.append(rows)
        all_csv_rows.extend(rows)
        if i > 0:
            print_diff(all_step_rows[i-1], rows,
                       steps[i-1][0], label)

    final_flags = steps[-1][1]
    final_rows  = all_step_rows[-1]

    # ══════════════════════════════════════════════════════════════════════════
    # Ablation: 최종에서 하나씩 끄기
    # ══════════════════════════════════════════════════════════════════════════
    ablation_defs = [
        ("최종 -⑤a ori_gauss",  {**final_flags, 'ori_gauss':  False}, "abl_ori_gauss"),
        ("최종 -⑤b multi_ori",   {**final_flags, 'multi_ori':   False}, "abl_multi_ori"),
        ("최종 -⑤c ori_parabola", {**final_flags, 'ori_parabola': False}, "abl_ori_parabola"),
        ("최종 -② subpixel",    {**final_flags, 'subpixel':   False}, "abl_subpixel"),
        ("최종 -③ edge_kps",    {**final_flags, 'edge_kps':   False}, "abl_edge_kps"),
        ("최종 -④ trilinear",   {**final_flags, 'trilinear':  False}, "abl_trilinear"),
        ("최종 -⑦ upsample",    {**final_flags, 'upsample':   False}, "abl_upsample"),
        ("최종 -⑥ clip_desc",   {**final_flags, 'clip_desc':  False}, "abl_clip_desc"),
    ]

    print("\n\n" + "═" * 60)
    print("Ablation (최종에서 플래그 하나씩 OFF)")
    print("═" * 60)
    abl_rows_all = []
    for label, flags, slug in ablation_defs:
        rows = eval_flags(flags, label)
        abl_rows_all.append(rows)
        all_csv_rows.extend(rows)
        print_diff(final_rows, rows, "+⑥ clip_desc (최종)", label)

    # ── 결과 저장 ────────────────────────────────────────────────────────────
    # CSV
    csv_path = os.path.join(out_dir, 'e1b_all.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['version', 'condition', 'kps_a', 'kps_b',
                     'matches', 'correct', 'precision'])
        for r in all_csv_rows:
            wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])

    # 전체 요약 텍스트 (조건 × 버전 행렬)
    all_labels = [s[0] for s in steps] + [a[0] for a in ablation_defs]
    all_data   = all_step_rows + abl_rows_all

    txt_lines = ["=== E1b 전체 요약 (정답/precision) ===", ""]
    # 헤더
    hdr = f"{'조건':<13}" + "".join(f"  {lb[:10]:>10}" for lb in all_labels)
    txt_lines.append(hdr)
    txt_lines.append("─" * len(hdr))
    for ci, cname in enumerate(cond_names):
        row_str = f"{cname:<13}"
        for version_rows in all_data:
            r = version_rows[ci]
            row_str += f"  {r[5]:>4}/{r[6]:>6.1%}"
        txt_lines.append(row_str)

    txt_path = os.path.join(out_dir, 'e1b_summary.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt_lines) + '\n')

    print(f"\n\n결과 저장: {out_dir}/")
    print(f"  e1b_all.csv    — 전 버전 raw 수치")
    print(f"  e1b_summary.txt — 조건×버전 행렬")
    print(f"  s7_final_*.jpg  — 최종 버전 정답/오답 시각화 (6개)")


# ── E2: ratio test 임계값 (off / 0.6 / 0.75 / 0.9) ─────────────────────────

def run_e2():
    """
    E2: ratio test threshold 비교.
    조건: set1 frame0↔frame1, frame0↔1.5/2/3× 축소본 (최종 SIFT_FINAL_FLAGS).
    변수: ratio ∈ {off(1.0), 0.6, 0.75, 0.9}
    지표: 매칭 수, 정답 수, precision, 처리 시간
    """
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import downscaled_copy, correct_matches
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E2')
    os.makedirs(out_dir, exist_ok=True)

    RATIOS = [1.0, 0.6, 0.75, 0.9]   # 1.0 = ratio test 비활성
    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)
    H_01, tol_01 = load_checkpoint_H('0-1')

    xy0, d0 = sift(gray0, **SIFT_FINAL_FLAGS)
    xy1, d1 = sift(gray1, **SIFT_FINAL_FLAGS)

    conditions = [("frame0↔frame1", gray1, xy1, d1, H_01, tol_01 or 2.0)]
    for f in (1.5, 2.0, 3.0):
        img_b, T = downscaled_copy(gray0, f)
        xy_b, d_b = sift(img_b, **SIFT_FINAL_FLAGS)
        conditions.append((f"frame0 vs {f:.1f}x", img_b, xy_b, d_b, T, 2.0))

    rows = []
    for ratio in RATIOS:
        label = f"ratio={'off' if ratio == 1.0 else ratio}"
        for cname, img_b, xy_b, d_b, T, tol in conditions:
            if T is None:
                continue
            matches = ratio_test_match(d0, d_b, ratio)
            ok = correct_matches(xy0, xy_b, matches, T, tol=tol) if len(matches) else np.zeros(0, bool)
            rows.append((label, cname, len(matches), int(ok.sum()),
                         float(ok.mean()) if len(ok) else 0.0))
            print(f"  [{label}] {cname}: m={len(matches)}, ok={ok.sum()}, prec={ok.mean() if len(ok) else 0:.1%}")

    # 결과 저장
    csv_path = os.path.join(out_dir, 'e2_ratio.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['ratio', 'condition', 'matches', 'correct', 'precision'])
        for r in rows:
            wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])
    print(f"\n결과 저장: {out_dir}/")


# ── E3: 4-pt DLT vs inlier refit × normalization (checkpoints 기반) ──────────

def run_e3():
    """
    E3: 호모그래피 추정 방식 비교.
    조건: set1 frame0↔frame1 (checkpoints.json GT).
    변수1: DLT(4점) vs inlier_refit (RANSAC 후 inlier 전체 재추정)
    변수2: 정규화 ON/OFF → 2×2 = 4 조건
    지표: 체크포인트 대응점에 대한 재투영 오차 (mean / max)
    """
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import dlt, ransac, refit_inliers, reproj_error

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E3')
    os.makedirs(out_dir, exist_ok=True)

    # GT 체크포인트 대응점 로드 (H 추정과 무관한 독립 평가 세트)
    if not os.path.exists(CHECKPOINTS_PATH):
        raise FileNotFoundError(f"체크포인트 파일 없음: {CHECKPOINTS_PATH}")
    with open(CHECKPOINTS_PATH, encoding='utf-8') as f:
        ckpt_data = json.load(f)
    if '0-1' not in ckpt_data:
        raise ValueError("checkpoints.json에 '0-1' 키가 없음")
    corr = np.array(ckpt_data['0-1'], dtype=np.float64)  # (N, 4): [x, y, x', y']
    ckpt_src = corr[:, :2]
    ckpt_dst = corr[:, 2:]
    print(f"E3: 체크포인트 GT 대응점 {len(corr)}개 로드")

    # SIFT 매칭 → H 추정용 대응점 소스
    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)
    xy0, d0 = sift(gray0, **SIFT_FINAL_FLAGS)
    xy1, d1 = sift(gray1, **SIFT_FINAL_FLAGS)
    matches = ratio_test_match(d0, d1)
    src_pts = xy0[matches[:, 0]]
    dst_pts = xy1[matches[:, 1]]
    print(f"  SIFT 매칭 {len(matches)}개")

    # 정규화 없는 DLT — norm=OFF 조건용
    def _dlt_raw(src, dst):
        N = len(src)
        A = np.zeros((2 * N, 9))
        for i in range(N):
            xs, ys = src[i, 0], src[i, 1]
            xd, yd = dst[i, 0], dst[i, 1]
            A[2 * i]     = [-xs, -ys, -1,   0,   0,  0, xd * xs, xd * ys, xd]
            A[2 * i + 1] = [  0,   0,  0, -xs, -ys, -1, yd * xs, yd * ys, yd]
        _, _, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)
        d22 = H[2, 2]
        if abs(d22) > 1e-10:
            H /= d22
        return H

    # 디스크립터 거리 기준 상위 4개 매칭 선택
    dist = np.linalg.norm(d0[matches[:, 0]].astype(np.float64)
                          - d1[matches[:, 1]].astype(np.float64), axis=1)
    top4 = np.argsort(dist)[:4]
    best4_src = src_pts[top4]
    best4_dst = dst_pts[top4]

    rows = []

    # 조건 1: 4-pt DLT, norm=OFF
    H = _dlt_raw(best4_src, best4_dst)
    errs = reproj_error(H, ckpt_src, ckpt_dst)
    rows.append(("4-pt DLT", "OFF", 4, errs.mean(), errs.max()))

    # 조건 2: 4-pt DLT, norm=ON (normalize_points 적용)
    H = dlt(best4_src, best4_dst)
    errs = reproj_error(H, ckpt_src, ckpt_dst)
    rows.append(("4-pt DLT + norm", "ON", 4, errs.mean(), errs.max()))

    # 조건 3: inlier_refit, norm=OFF — RANSAC 루프 직접 구현
    rng = np.random.default_rng(0)
    n_pts = len(src_pts)
    best_mask = np.zeros(n_pts, bool)
    for _ in range(RANSAC_ITERS):
        idx = rng.choice(n_pts, 4, replace=False)
        try:
            H_c = _dlt_raw(src_pts[idx], dst_pts[idx])
        except Exception:
            continue
        mask = reproj_error(H_c, src_pts, dst_pts) < RANSAC_TAU
        if mask.sum() > best_mask.sum():
            best_mask = mask
    n_in = int(best_mask.sum())
    H = (_dlt_raw(src_pts[best_mask], dst_pts[best_mask]) if n_in >= 4
         else _dlt_raw(src_pts, dst_pts))
    errs = reproj_error(H, ckpt_src, ckpt_dst)
    rows.append(("inlier_refit (no norm)", "OFF", n_in, errs.mean(), errs.max()))

    # 조건 4: inlier_refit, norm=ON — ransac() + refit_inliers() 사용
    H_r, inliers = ransac(src_pts, dst_pts, n_iter=RANSAC_ITERS, tau=RANSAC_TAU, seed=0)
    H = refit_inliers(src_pts, dst_pts, inliers)
    n_in_norm = int(inliers.sum())
    errs = reproj_error(H, ckpt_src, ckpt_dst)
    rows.append(("inlier_refit + norm", "ON", n_in_norm, errs.mean(), errs.max()))

    # 콘솔 출력
    print(f"\n  {'방식':<26} {'norm':>5} {'n_pts':>7} {'reproj_mean':>12} {'reproj_max':>12}")
    print("  " + "-" * 65)
    for label, norm, n_in, mean_e, max_e in rows:
        print(f"  {label:<26} {norm:>5} {n_in:>7d} {mean_e:>11.2f}px {max_e:>11.2f}px")

    # CSV
    csv_path = os.path.join(out_dir, 'e3_homography.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['method', 'normalize', 'n_points', 'reproj_mean_px', 'reproj_max_px'])
        for label, norm, n_in, mean_e, max_e in rows:
            wr.writerow([label, norm, n_in, f"{mean_e:.4f}", f"{max_e:.4f}"])

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: norm=ON이 OFF보다 reproj 오차가 낮으면 "
          "정규화의 수치 안정성 효과가 확인됨.")


# ── E4: RANSAC iters × tau 그리드 (10 runs) ─────────────────────────────────

def run_e4():
    """
    E4: RANSAC 파라미터 그리드 탐색.
    변수: iters ∈ {20, 100, 500} × tau ∈ {1, 3, 10} → 9 조건
    반복: 조건별 10 run (seed 0~9)
    지표: inlier 수 mean/std, 체크포인트 재투영 오차 mean/std
    """
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac, reproj_error

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E4')
    os.makedirs(out_dir, exist_ok=True)

    # GT 체크포인트 로드
    if not os.path.exists(CHECKPOINTS_PATH):
        raise FileNotFoundError(f"체크포인트 파일 없음: {CHECKPOINTS_PATH}")
    with open(CHECKPOINTS_PATH, encoding='utf-8') as f:
        ckpt_data = json.load(f)
    corr = np.array(ckpt_data['0-1'], dtype=np.float64)
    ckpt_src = corr[:, :2]
    ckpt_dst = corr[:, 2:]

    # SIFT 매칭 (한 번만)
    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)
    xy0, d0 = sift(gray0, **SIFT_FINAL_FLAGS)
    xy1, d1 = sift(gray1, **SIFT_FINAL_FLAGS)
    matches = ratio_test_match(d0, d1)
    src_pts = xy0[matches[:, 0]]
    dst_pts = xy1[matches[:, 1]]
    print(f"E4: SIFT 매칭 {len(matches)}개  체크포인트 GT {len(corr)}개")

    ITERS_LIST = [20, 100, 500]
    TAU_LIST   = [1.0, 3.0, 10.0]
    N_RUNS     = 10

    rows = []
    print(f"\n  {'iters':>6} {'tau':>5}  {'inliers mean':>13} {'±std':>7}  "
          f"{'reproj mean':>12} {'±std':>7}")
    print("  " + "-" * 60)
    for iters in ITERS_LIST:
        for tau in TAU_LIST:
            inliers_runs = []
            reproj_runs  = []
            for seed in range(N_RUNS):
                H, inliers = ransac(src_pts, dst_pts,
                                    n_iter=iters, tau=tau, seed=seed)
                inliers_runs.append(int(inliers.sum()))
                errs = reproj_error(H, ckpt_src, ckpt_dst)
                reproj_runs.append(float(errs.mean()))
            m_in  = float(np.mean(inliers_runs))
            s_in  = float(np.std(inliers_runs))
            m_rep = float(np.mean(reproj_runs))
            s_rep = float(np.std(reproj_runs))
            rows.append((iters, tau, m_in, s_in, m_rep, s_rep))
            print(f"  {iters:>6d} {tau:>5.0f}  "
                  f"{m_in:>13.1f} {s_in:>7.2f}  "
                  f"{m_rep:>11.3f}px {s_rep:>6.3f}px")

    csv_path = os.path.join(out_dir, 'e4_ransac.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['n_iter', 'tau', 'inliers_mean', 'inliers_std',
                     'reproj_mean_px', 'reproj_std_px'])
        for r in rows:
            wr.writerow([r[0], r[1],
                         f"{r[2]:.2f}", f"{r[3]:.2f}",
                         f"{r[4]:.4f}", f"{r[5]:.4f}"])

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: iters가 늘수록 inlier std가 줄고, "
          "tau가 클수록 inlier 수는 늘지만 reproj 오차도 커짐.")


# ── E5: forward vs inverse × nearest vs bilinear, 홀 시각화 ─────────────────

def run_e5():
    """
    E5: 왜핑 방식 비교.
    변수1: forward_warp vs inverse_warp
    변수2: nearest vs bilinear
    출력: 왜핑 이미지 4장 + 홀(mask False) 픽셀 비율 표
    """
    from src.pano.warp import inverse_warp, forward_warp

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E5')
    os.makedirs(out_dir, exist_ok=True)

    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)
    H_01, _ = load_checkpoint_H('0-1')
    if H_01 is None:
        raise RuntimeError("E5: checkpoints.json에 0-1 항목이 필요합니다.")

    h, w = gray0.shape
    out_shape = (h, w * 2)   # 단순 2배 폭 캔버스 (합성 목적)

    rows = []
    for warp_fn, warp_name in [(inverse_warp, 'inverse'), (forward_warp, 'forward')]:
        for mode in (['nearest', 'bilinear'] if warp_name == 'inverse' else [None]):
            kw = dict(mode=mode) if mode else {}
            tag = f"{warp_name}_{mode or ''}"
            src_bgr = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)
            if warp_name == 'inverse':
                warped, mask = warp_fn(src_bgr, H_01, out_shape, **kw)
            else:
                warped, mask = warp_fn(src_bgr, H_01, out_shape)
            hole_rate = float((~mask).mean())
            rows.append((tag, hole_rate))
            cv2.imwrite(os.path.join(out_dir, f"warp_{tag}.jpg"), warped)
            print(f"  [{tag}] hole_rate={hole_rate:.1%}")

    csv_path = os.path.join(out_dir, 'e5_warp.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['method', 'hole_rate'])
        for r in rows:
            wr.writerow(r)
    print(f"\n결과 저장: {out_dir}/")


# ── E6: blend band 폭 (0 / 10 / 50 / 200 / whole) ───────────────────────────

def run_e6():
    """
    E6: 블렌딩 경계 폭 비교.
    변수: band_width ∈ {0, 10, 50, 200, 'whole'}
    출력: 각 조건의 파노라마 이미지 (5장) + CSV
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E6')
    os.makedirs(out_dir, exist_ok=True)

    BAND_WIDTHS = [0, 10, 50, 200, 'whole']
    frame_paths = sorted(_glob.glob(os.path.join(FRAME_DIR, '*.jpg')))
    if len(frame_paths) < 2:
        raise RuntimeError(f"E6: 프레임 부족 ({len(frame_paths)}개). extract_frames.py로 추출 필요.")
    print(f"E6: 프레임 {len(frame_paths)}개  band_width 조건 {BAND_WIDTHS}")

    rows = []
    for bw in BAND_WIDTHS:
        tag = f"band{bw}"
        print(f"  blend_band={bw} 실행 중...")
        pano, _ = run_panorama(
            frame_paths, SIFT_FINAL_FLAGS,
            ratio=RATIO_DEFAULT, ransac_iter=RANSAC_ITERS, ransac_tau=RANSAC_TAU,
            blend_band=bw, seed=0,
        )
        save_path = os.path.join(out_dir, f"pano_{tag}.jpg")
        cv2.imwrite(save_path, pano)
        rows.append((str(bw), pano.shape[0], pano.shape[1]))
        print(f"    저장: {save_path}")

    csv_path = os.path.join(out_dir, 'e6_blend.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['band_width', 'pano_h', 'pano_w'])
        for r in rows:
            wr.writerow(r)

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: band=0은 경계선이 선명하게 보이고, "
          "'whole'은 넓게 흐릿하게 블렌딩됨. 50~200이 최적 절충점.")


# ── E7: 프레임 간격 (5 / 15 / 30 / 60) ─────────────────────────────────────

def run_e7():
    """
    E7: 파노라마 프레임 샘플링 간격 비교.
    변수: frame_interval ∈ {5, 15, 30, 60}
      → 디렉토리에 있는 프레임 목록에서 every-N 샘플링으로 구현.
      → 목표 간격에 맞는 충분한 프레임 수가 없으면 가능한 간격으로 대체.
      → 더 많은 프레임은 tools/extract_frames.py 로 추출 후 재실행.
    지표: 선택 프레임 수, 파노라마 크기, 시각 품질 (파일로 저장해 비교)
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E7')
    os.makedirs(out_dir, exist_ok=True)

    all_frames = sorted(_glob.glob(os.path.join(FRAME_DIR, '*.jpg')))
    n_total = len(all_frames)
    print(f"E7: 가용 프레임 {n_total}개 발견")

    TARGET_INTERVALS = [5, 15, 30, 60]
    # 간격 N 적용 시 선택 프레임 수 = floor((n_total-1)/N) + 1 >= 2 이면 유효
    intervals = [i for i in TARGET_INTERVALS if (n_total - 1) // i + 1 >= 2]

    if not intervals:
        # 프레임 부족 → 가능한 간격 (1 ~ n_total-1)으로 대체
        intervals = [i for i in range(1, n_total) if (n_total - 1) // i + 1 >= 2]
        if intervals:
            print(f"  경고: 목표 간격 {TARGET_INTERVALS} 적용 불가 (프레임 부족).")
            print(f"  가능한 간격: {intervals}")
            print("  → tools/extract_frames.py 로 더 많은 프레임 추출 후 재실행 권장.")
        else:
            raise RuntimeError(f"E7: 프레임 부족 ({n_total}개). 최소 2개 필요.")

    rows = []
    for interval in intervals:
        selected = all_frames[::interval]
        if len(selected) < 2:
            print(f"  interval={interval}: 선택 {len(selected)}개 — 건너뜀")
            continue
        print(f"\nE7: interval={interval} ({len(selected)}개 프레임)...")
        pano, _ = run_panorama(
            selected, SIFT_FINAL_FLAGS,
            ratio=RATIO_DEFAULT, ransac_iter=RANSAC_ITERS, ransac_tau=RANSAC_TAU,
            blend_band=BLEND_BAND, seed=0,
        )
        save_path = os.path.join(out_dir, f"pano_interval{interval}.jpg")
        cv2.imwrite(save_path, pano)
        rows.append((interval, len(selected), pano.shape[0], pano.shape[1]))
        print(f"  저장: {save_path}  크기={pano.shape[1]}x{pano.shape[0]}")

    csv_path = os.path.join(out_dir, 'e7_interval.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['interval', 'n_frames', 'pano_h', 'pano_w'])
        for r in rows:
            wr.writerow(r)

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: 간격이 클수록 프레임 수는 줄고 겹침이 줄어 "
          "매칭 실패 가능성 증가. 최적 간격 확인.")


# ── E8: 참조 프레임 — first vs middle ───────────────────────────────────────

def run_e8():
    """
    E8: 체인 참조 프레임 선택 비교.
    변수: ref_idx = 0 (first) vs ref_idx = n//2 (middle)
    지표: 파노라마 크기, 양 끝 프레임의 corner displacement (왜곡량)
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac
    from src.pano.chain import chain_to_reference

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E8')
    os.makedirs(out_dir, exist_ok=True)

    frame_paths = sorted(_glob.glob(os.path.join(FRAME_DIR, '*.jpg')))
    n = len(frame_paths)
    if n < 2:
        raise RuntimeError(f"E8: 프레임 부족 ({n}개).")

    # H_pairs 한 번만 계산 (두 ref 조건 공통)
    gray_list = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY) for p in frame_paths]
    kps_list  = [sift(g, **SIFT_FINAL_FLAGS) for g in gray_list]
    H_pairs   = []
    for i in range(n - 1):
        xy_a, da = kps_list[i]
        xy_b, db = kps_list[i + 1]
        m = ratio_test_match(da, db, RATIO_DEFAULT)
        H, _ = ransac(xy_a[m[:, 0]], xy_b[m[:, 1]],
                      n_iter=RANSAC_ITERS, tau=RANSAC_TAU, seed=i)
        H_pairs.append(H)

    src_hw = gray_list[0].shape   # (h, w)
    h_f, w_f = src_hw
    # 모서리 4개 (동차 좌표)
    corners_h = np.array([[0, 0, 1], [w_f - 1, 0, 1],
                           [0, h_f - 1, 1], [w_f - 1, h_f - 1, 1]],
                          dtype=np.float64).T  # (3, 4)

    ref_configs = [("first", 0), ("middle", n // 2)]
    rows = []

    for name, ref_idx in ref_configs:
        print(f"\nE8: ref={name} (ref_idx={ref_idx})...")
        pano, _ = run_panorama(
            frame_paths, SIFT_FINAL_FLAGS,
            ratio=RATIO_DEFAULT, ransac_iter=RANSAC_ITERS, ransac_tau=RANSAC_TAU,
            blend_band=BLEND_BAND, ref_idx=ref_idx, seed=0,
        )
        save_path = os.path.join(out_dir, f"pano_{name}.jpg")
        cv2.imwrite(save_path, pano)

        # 양 끝 프레임의 corner displacement 계산
        chain = chain_to_reference(H_pairs, ref_idx=ref_idx)
        disps = []
        for k in [0, n - 1]:
            if k == ref_idx:
                disps.append(0.0)
                continue
            p = chain[k] @ corners_h       # (3, 4)
            p_xy = p[:2] / p[2]            # (2, 4) — 참조 좌표계에서의 위치
            orig_xy = corners_h[:2]        # (2, 4) — 원본 위치
            disp = float(np.linalg.norm(p_xy - orig_xy, axis=0).mean())
            disps.append(disp)

        rows.append((name, ref_idx, pano.shape[0], pano.shape[1],
                     disps[0], disps[-1]))
        print(f"  저장: {save_path}  크기={pano.shape[1]}x{pano.shape[0]}")
        print(f"  corner displacement — frame0: {disps[0]:.1f}px  "
              f"frame{n-1}: {disps[-1]:.1f}px")

    csv_path = os.path.join(out_dir, 'e8_ref.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['ref_mode', 'ref_idx', 'pano_h', 'pano_w',
                     'disp_first_px', 'disp_last_px'])
        for r in rows:
            wr.writerow(r)

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: middle ref에서 양 끝 displacement가 균형 잡히는지 확인.")


# ── E9: Set 2 (parallax 처리) ────────────────────────────────────────────────

def run_e9():
    """
    E9: 두 번째 촬영 세트(Set 2) — 시차(parallax)가 있는 환경에서 품질 평가.
    지표: 각 쌍의 SIFT 매칭 수·RANSAC inlier 수, 최종 파노라마 (시각 비교)
    Set 2 프레임이 없으면 준비 방법을 안내하고 종료.
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac

    SET2_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set2')
    out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results', 'E9')
    os.makedirs(out_dir, exist_ok=True)

    set2_frames = sorted(_glob.glob(os.path.join(SET2_DIR, '*.jpg')))
    if len(set2_frames) < 2:
        print("E9: Set 2 프레임이 없거나 부족합니다.")
        print(f"  경로: {SET2_DIR}")
        print("  준비 방법:")
        print("    1) 시차 환경에서 촬영한 영상(mp4/mov)을 data/ 에 넣기")
        print("    2) python tools/extract_frames.py \\")
        print(f"           --src data/<set2_video>.mp4 --out {SET2_DIR} --fps 15")
        print("    3) python experiments/run.py --exp E9 으로 재실행")
        return

    # Set 1과 Set 2 각각 파노라마 생성 후 비교
    set1_frames = sorted(_glob.glob(os.path.join(FRAME_DIR, '*.jpg')))
    datasets = [("set1", set1_frames), ("set2", set2_frames)]

    rows = []
    for set_name, frames in datasets:
        if len(frames) < 2:
            print(f"  {set_name}: 프레임 부족 ({len(frames)}개) — 건너뜀")
            continue
        print(f"\nE9: {set_name} ({len(frames)}개 프레임)...")

        # 인접 쌍별 매칭 통계 (parallax 영향 측정)
        for i in range(len(frames) - 1):
            g_a = cv2.cvtColor(cv2.imread(frames[i]),     cv2.COLOR_BGR2GRAY)
            g_b = cv2.cvtColor(cv2.imread(frames[i + 1]), cv2.COLOR_BGR2GRAY)
            xy_a, da = sift(g_a, **SIFT_FINAL_FLAGS)
            xy_b, db = sift(g_b, **SIFT_FINAL_FLAGS)
            m = ratio_test_match(da, db, RATIO_DEFAULT)
            if len(m) >= 4:
                _, inliers = ransac(xy_a[m[:, 0]], xy_b[m[:, 1]],
                                    n_iter=RANSAC_ITERS, tau=RANSAC_TAU, seed=i)
                n_in = int(inliers.sum())
            else:
                n_in = 0
            print(f"  pair {i}-{i+1}: matches={len(m)}  inliers={n_in}")

        # 전체 파노라마
        try:
            pano, _ = run_panorama(
                frames, SIFT_FINAL_FLAGS,
                ratio=RATIO_DEFAULT, ransac_iter=RANSAC_ITERS, ransac_tau=RANSAC_TAU,
                blend_band=BLEND_BAND, seed=0,
            )
            save_path = os.path.join(out_dir, f"pano_{set_name}.jpg")
            cv2.imwrite(save_path, pano)
            rows.append((set_name, len(frames), pano.shape[0], pano.shape[1]))
            print(f"  저장: {save_path}  크기={pano.shape[1]}x{pano.shape[0]}")
        except Exception as e:
            print(f"  파노라마 생성 오류: {e}")
            rows.append((set_name, len(frames), -1, -1))

    csv_path = os.path.join(out_dir, 'e9_parallax.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['set', 'n_frames', 'pano_h', 'pano_w'])
        for r in rows:
            wr.writerow(r)

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: Set 2에서 inlier 비율 감소, 파노라마 고스팅/얼라인 오류 확인.")


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="파노라마 실험 실행")
    parser.add_argument("--exp", choices=EXPERIMENTS, required=True, help="실험 ID")
    args = parser.parse_args()

    dispatch = {
        "E1a": run_e1a,
        "E1b": run_e1b,
        "E2":  run_e2,
        "E3":  run_e3,
        "E4":  run_e4,
        "E5":  run_e5,
        "E6":  run_e6,
        "E7":  run_e7,
        "E8":  run_e8,
        "E9":  run_e9,
    }
    dispatch[args.exp]()


if __name__ == "__main__":
    main()
