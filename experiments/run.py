# experiments/run.py — 실험 실행 엔트리포인트
# 사용법: python experiments/run.py --exp E1a
#          python experiments/run.py --exp E1b
import argparse, csv, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2

EXPERIMENTS = ["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4', 'frame_000.jpg')
FRAME1 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4', 'frame_001.jpg')
FRAME2 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4', 'frame_002.jpg')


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


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="파노라마 실험 실행")
    parser.add_argument("--exp", choices=EXPERIMENTS, required=True, help="실험 ID")
    args = parser.parse_args()

    if args.exp == "E1a":
        run_e1a()
    elif args.exp == "E1b":
        run_e1b()
    else:
        raise NotImplementedError(f"실험 {args.exp} 미구현")


if __name__ == "__main__":
    main()
