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


CHECKPOINTS_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints.json')
# 체크포인트 기반 채점 허용 오차:
#   클릭 오차 ~1-2px + DLT 잔차 ~1px → 합산 ~3px → 여유 포함 4px
CHECKPOINT_TOL = 4.0


def load_checkpoint_H(pair_key):
    """
    checkpoints.json에서 대응점을 읽어 NumPy DLT로 H 계산.

    Returns (H, tol) or (None, None)
    H  : (3,3) float64 — src→dst 호모그래피
    tol: float — 채점 허용 오차 (px)
    """
    if not os.path.exists(CHECKPOINTS_PATH):
        return None, None
    with open(CHECKPOINTS_PATH, 'r', encoding='utf-8') as f:
        ckpt = json.load(f)
    if pair_key not in ckpt:
        return None, None

    corr = np.array(ckpt[pair_key], dtype=np.float64)  # (N, 4)
    pts_src = corr[:, :2]   # (x, y) 앞 프레임
    pts_dst = corr[:, 2:]   # (x', y') 뒤 프레임

    from src.pano.homography import dlt, reproj_error
    H = dlt(pts_src, pts_dst)
    errs = reproj_error(H, pts_src, pts_dst)
    print(f"  체크포인트 H [{pair_key}]: {len(corr)}점 DLT  "
          f"재투영 오차 평균={errs.mean():.2f}px 최대={errs.max():.2f}px")
    return H, CHECKPOINT_TOL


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
    # sift()는 탐색(subpixel, filter_kps) + 기술자 플래그 모두 받음
    sift_flags = dict(rotate_grid=True, subpixel=True, filter_kps=True,
                      trilinear=True, multi_ori=True, clip_desc=True)
    # harris_sift()는 탐색 단계 없이 기술자 플래그만 받음
    desc_flags = dict(rotate_grid=True, trilinear=True, multi_ori=True, clip_desc=True)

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
        f"  인접 프레임 T 출처: {h_source}  (tol={tol_01:.0f}px)",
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
    E1b: 강의 버전 베이스라인 평가 + 개선 누적 ablation 스캐폴딩.

    현재 단계: 강의 버전(모든 플래그 False) 베이스라인만 평가.
    개선 추가 순서는 학생이 베이스라인 결과를 보고 결정.
    """
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import downscaled_copy, rotated_copy, correct_matches
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b')
    os.makedirs(out_dir, exist_ok=True)

    gray0 = load_gray(FRAME0)

    # ─ 평가 조건 목록 ─
    conditions = []
    for f in (1.5, 2.0, 3.0):
        img_b, T = downscaled_copy(gray0, f)
        conditions.append((f"{f:.1f}x 축소", img_b, T))
    for a in (15, 30, 90):
        img_b, T = rotated_copy(gray0, a)
        conditions.append((f"{a}deg 회전", img_b, T))

    def eval_flags(flags_dict, label):
        """주어진 플래그 조합으로 모든 조건을 평가해 결과 반환."""
        flag_names = [k for k, v in flags_dict.items() if v]
        flag_str   = ', '.join(flag_names) if flag_names else '없음(베이스라인)'
        print(f"\n--- {label} ---")
        print(f"  활성 플래그: {flag_str}")

        xy_a, desc_a = sift(gray0, **flags_dict)
        print(f"  frame0 kps: {len(xy_a)}")

        section_rows = []
        for cond_name, img_b, T in conditions:
            xy_b, desc_b = sift(img_b, **flags_dict)
            matches = ratio_test_match(desc_a, desc_b)
            if len(matches) > 0:
                ok   = correct_matches(xy_a, xy_b, matches, T)
                n_ok = int(ok.sum())
                prec = float(ok.mean())
            else:
                n_ok, prec = 0, 0.0
            n_m = len(matches)
            print(f"  {cond_name:<12}: 매칭={n_m:4d}  정답={n_ok:4d}  precision={prec:.1%}")
            section_rows.append((label, cond_name, len(xy_a), len(xy_b), n_m, n_ok, prec))
        return section_rows

    all_rows = []

    # ─ 베이스라인 (강의 버전: 모든 플래그 False) ─
    baseline_flags = dict(rotate_grid=False, subpixel=False, filter_kps=False,
                          trilinear=False, multi_ori=False, clip_desc=False,
                          upsample=False)
    baseline_rows = eval_flags(baseline_flags, "강의 버전 베이스라인 (모든 플래그 OFF)")
    all_rows.extend(baseline_rows)

    # ─ 개선 추가 위치 ─
    # TODO: 베이스라인 결과를 보고 개선 순서를 결정한 뒤 아래에 추가.
    # 각 개선: eval_flags(dict(**baseline_flags, flag_name=True), "설명") 형태로.
    # 예시 (주석 해제해서 사용):
    #
    # rows = eval_flags(dict(**baseline_flags, rotate_grid=True),
    #                   "① rotate_grid 추가")
    # all_rows.extend(rows)
    #
    # rows = eval_flags(dict(**baseline_flags, rotate_grid=True, clip_desc=True),
    #                   "① + ⑥ clip_desc 추가")
    # all_rows.extend(rows)
    #
    # ... 최종 플래그까지 누적한 뒤 ablation(하나씩 제거)도 추가 가능.

    # ─ 베이스라인 텍스트 저장 ─
    summary_lines = [
        "=== E1b: 강의 버전 베이스라인 (모든 개선 플래그 OFF) ===",
        "",
        f"{'조건':<14} {'kps_a':>6} {'kps_b':>6} {'매칭':>6} {'정답':>6} {'precision':>10}",
        "-" * 55,
    ]
    for _, cond_name, ka, kb, n_m, n_ok, prec in baseline_rows:
        summary_lines.append(
            f"{cond_name:<14} {ka:>6} {kb:>6} {n_m:>6} {n_ok:>6} {prec:>9.1%}")

    txt_path = os.path.join(out_dir, 'baseline.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary_lines) + '\n')

    csv_path = os.path.join(out_dir, 'baseline.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['version', 'condition', 'kps_a', 'kps_b',
                     'matches', 'correct', 'precision'])
        for r in all_rows:
            wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])

    print('\n' + '\n'.join(summary_lines))
    print(f"\n결과 저장: {out_dir}/")
    print("  → 다음 단계: 베이스라인 결과를 보고 개선 플래그 추가 순서를 결정하세요.")
    print("    run_e1b() 내 TODO 블록에 eval_flags() 호출을 순서대로 추가합니다.")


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
