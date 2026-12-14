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
    E1a: Harris vs SIFT 검출기 비교 — 두 가지 설정.
    (a) baseline : rotate_grid=True, contrast_kps=True (나머지 False)
        → results/E1a/baseline/
    (b) final    : SIFT_FINAL_FLAGS
        → results/E1a/final/
    각 설정에서 kps / 매칭 / correct matches(tol 2/4/6/8 px) × pair × detector.
    그림: 정답(초록)/오답(빨강) 시각화 10장 + correct matches 막대그래프.
    """
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import downscaled_copy, correct_matches
    from src.pano.sift_desc import sift, harris_sift
    from src.pano.match import ratio_test_match

    # ─ 설정 ─────────────────────────────────────────────────────────────────
    # (a) baseline: 강의 필수 2가지만 ON
    BASELINE_SIFT = dict(
        rotate_grid=True, contrast_kps=True,
        ori_gauss=False, edge_kps=False, subpixel=False,
        trilinear=False, multi_ori=False, ori_parabola=False,
        clip_desc=False, upsample=False,
    )
    # harris_sift가 받는 descriptor 플래그 (검출 무관 — rotate_grid/ori_gauss 등만)
    BASELINE_HARRIS = dict(rotate_grid=True,
                           ori_gauss=False, trilinear=False,
                           multi_ori=False, ori_parabola=False, clip_desc=False)
    # (b) final: SIFT_FINAL_FLAGS
    FINAL_SIFT   = SIFT_FINAL_FLAGS
    FINAL_HARRIS = dict(rotate_grid=True, ori_gauss=True,  # SIFT_FINAL_FLAGS의 descriptor 플래그
                        trilinear=False, multi_ori=False, ori_parabola=False, clip_desc=False)

    TOLS = [2, 4, 6, 8]  # 복수 tolerance

    # ─ 프레임 + GT H ─────────────────────────────────────────────────────────
    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)
    gray2 = load_gray(FRAME2)

    H_01, _ = load_checkpoint_H('0-1')
    H_12, _ = load_checkpoint_H('1-2')
    h_src_01 = "체크포인트 DLT"
    h_src_12 = "체크포인트 DLT"
    if H_01 is None:
        print("  checkpoints '0-1' 없음 → OpenCV SIFT fallback")
        H_01 = get_reference_H(gray0, gray1)
        h_src_01 = "OpenCV fallback*"
    if H_12 is None:
        print("  checkpoints '1-2' 없음 → OpenCV SIFT fallback")
        H_12 = get_reference_H(gray1, gray2)
        h_src_12 = "OpenCV fallback*"

    # 다운스케일 쌍 (한 번만 계산)
    ds_data = {}
    for factor in [1.5, 2.0, 3.0]:
        small, T = downscaled_copy(gray0, factor)
        ds_data[factor] = (small, T)

    # ─ 헬퍼: 한 쌍 × 한 검출기 평가 ─────────────────────────────────────────
    def _eval_det(xa, da, xb, db, T):
        m = ratio_test_match(da, db)
        tol_data = {}
        ok4 = None
        for tol in TOLS:
            if len(m) > 0 and T is not None:
                ok = correct_matches(xa, xb, m, T, tol=float(tol))
                tol_data[tol] = (int(ok.sum()), float(ok.mean()))
                if tol == 4:
                    ok4 = ok
            else:
                tol_data[tol] = (0, 0.0)
        return m, tol_data, ok4

    # E1b step0 참조값 (재현성 비교용, tol=2px 기준)
    E1B_STEP0_REF = {1.5: (487, 0.802), 2.0: (377, 0.887), 3.0: (152, 0.764)}

    all_config_results = {}

    for config_name, sift_flags, harris_flags in [
        ("baseline", BASELINE_SIFT, BASELINE_HARRIS),
        ("final",    FINAL_SIFT,    FINAL_HARRIS),
    ]:
        out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1a', config_name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n{'='*62}\nE1a ({config_name})\n{'='*62}")

        # 키포인트 계산
        xy0s, d0s = sift(gray0, **sift_flags)
        xy0h, d0h = harris_sift(gray0, **harris_flags)
        xy1s, d1s = sift(gray1, **sift_flags)
        xy1h, d1h = harris_sift(gray1, **harris_flags)
        xy2s, d2s = sift(gray2, **sift_flags)
        xy2h, d2h = harris_sift(gray2, **harris_flags)
        print(f"  frame0: SIFT={len(xy0s):4d}  Harris={len(xy0h):4d}")
        print(f"  frame1: SIFT={len(xy1s):4d}  Harris={len(xy1h):4d}")
        print(f"  frame2: SIFT={len(xy2s):4d}  Harris={len(xy2h):4d}")

        # 평가할 (pair_name, gray_a, gray_b, xa_sift, da_s, xa_harr, da_h,
        #                               xb_sift, db_s, xb_harr, db_h, T, slug) 목록
        adj_specs = [
            ("frame0↔frame1", gray0, gray1,
             xy0s, d0s, xy0h, d0h, xy1s, d1s, xy1h, d1h, H_01, "adj01"),
            ("frame1↔frame2", gray1, gray2,
             xy1s, d1s, xy1h, d1h, xy2s, d2s, xy2h, d2h, H_12, "adj12"),
        ]
        rows = []
        bar_data = {}   # pair_name → {SIFT: n_ok@4, Harris: n_ok@4}

        for pname, ga, gb, xas, das, xah, dah, xbs, dbs, xbh, dbh, T, slug in adj_specs:
            if T is None:
                continue
            bar_data[pname] = {}
            for det, xa, da, xb, db in [
                ("SIFT",   xas, das, xbs, dbs),
                ("Harris", xah, dah, xbh, dbh),
            ]:
                m, tol_data, ok4 = _eval_det(xa, da, xb, db, T)
                rows.append({"pair": pname, "det": det, "kps_a": len(xa),
                             "kps_b": len(xb), "matches": len(m), "tol": tol_data})
                bar_data[pname][det] = tol_data[4][0]
                if len(m) > 0 and ok4 is not None:
                    img_p = os.path.join(out_dir, f"matches_{slug}_{det.lower()}.jpg")
                    save_matches_colored(ga, gb, xa, xb, m, ok4, img_p,
                                         label=f"{pname} | {det} | {config_name}")
                prec4 = tol_data[4][1]
                print(f"  {pname}: {det:<7} m={len(m):4d}  "
                      + "  ".join(f"t{t}={tol_data[t][1]:.0%}" for t in TOLS))

        for factor in [1.5, 2.0, 3.0]:
            small, T = ds_data[factor]
            xys_b, ds_b = sift(small, **sift_flags)
            xyh_b, dh_b = harris_sift(small, **harris_flags)
            pname = f"frame0 vs {factor:.1f}x"
            slug  = f"ds{factor:.1f}x".replace('.', '_')
            bar_data[pname] = {}
            for det, xa, da, xb, db in [
                ("SIFT",   xy0s, d0s, xys_b, ds_b),
                ("Harris", xy0h, d0h, xyh_b, dh_b),
            ]:
                m, tol_data, ok4 = _eval_det(xa, da, xb, db, T)
                rows.append({"pair": pname, "det": det, "kps_a": len(xa),
                             "kps_b": len(xb), "matches": len(m), "tol": tol_data})
                bar_data[pname][det] = tol_data[4][0]
                if len(m) > 0 and ok4 is not None:
                    img_p = os.path.join(out_dir, f"matches_{slug}_{det.lower()}.jpg")
                    save_matches_colored(gray0, small, xa, xb, m, ok4, img_p,
                                         label=f"{pname} | {det} | {config_name}")
                print(f"  {pname}: {det:<7} m={len(m):4d}  "
                      + "  ".join(f"t{t}={tol_data[t][1]:.0%}" for t in TOLS))

        all_config_results[config_name] = rows

        # CSV
        csv_path = os.path.join(out_dir, 'e1a_results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            wr = csv.writer(f)
            hdr = (['pair', 'detector', 'kps_a', 'kps_b', 'matches'] +
                   [f'correct_t{t}' for t in TOLS] +
                   [f'precision_t{t}' for t in TOLS])
            wr.writerow(hdr)
            for r in rows:
                wr.writerow([r['pair'], r['det'], r['kps_a'], r['kps_b'], r['matches']]
                            + [r['tol'][t][0] for t in TOLS]
                            + [f"{r['tol'][t][1]:.4f}" for t in TOLS])

        # TXT 요약
        txt_lines = [f"=== E1a ({config_name}) ===",
                     f"  인접 0-1 H: {h_src_01}  인접 1-2 H: {h_src_12}",
                     f"  downscale H: downscaled_copy (exact)",
                     ""]
        hdr = (f"{'pair':<20} {'det':<8} {'kps_a':>6} {'kps_b':>6} {'m':>5}"
               + "".join(f"  t{t}:ok/prec" for t in TOLS))
        txt_lines.append(hdr)
        txt_lines.append("-" * len(hdr))
        for r in rows:
            line = (f"{r['pair']:<20} {r['det']:<8} {r['kps_a']:>6} "
                    f"{r['kps_b']:>6} {r['matches']:>5}")
            for t in TOLS:
                ok, pr = r['tol'][t]
                line += f"  {ok:>3}/{pr:>4.0%}"
            txt_lines.append(line)
        txt_path = os.path.join(out_dir, 'summary.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_lines) + '\n')

        # 막대그래프 (tol=4px 기준 correct matches)
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            pairs_order = ["frame0↔frame1", "frame1↔frame2",
                           "frame0 vs 1.5x", "frame0 vs 2.0x", "frame0 vs 3.0x"]
            x = np.arange(len(pairs_order))
            w = 0.35
            sift_v   = [bar_data.get(p, {}).get("SIFT",   0) for p in pairs_order]
            harris_v = [bar_data.get(p, {}).get("Harris", 0) for p in pairs_order]

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(x - w / 2, sift_v,   w, label='SIFT',   color='steelblue')
            ax.bar(x + w / 2, harris_v, w, label='Harris', color='coral')
            ax.set_xticks(x)
            ax.set_xticklabels(["adj0-1", "adj1-2", "1.5x", "2x", "3x"], fontsize=9)
            ax.set_ylabel('Correct matches (tol=4px)')
            ax.set_title(f'E1a ({config_name}): Harris vs SIFT — correct matches')
            ax.legend()
            plt.tight_layout()
            fig_path = os.path.join(out_dir, 'bar_correct_t4.png')
            fig.savefig(fig_path, dpi=100)
            plt.close(fig)
            print(f"  bar chart -> {fig_path}")
        except Exception as e:
            print(f"  matplotlib 오류 ({e}) — 그래프 생략")

        print(f"  저장: {out_dir}/")

    # ─ 재현성 확인 (baseline SIFT downscale vs E1b step0) ───────────────────
    # E1b step0 diag_e1b_stepwise.py는 gray0_v(하단 절반)에서 실행 → 차이 예상
    print("\n[재현성 확인] E1a(a) baseline SIFT downscale vs E1b step0 (tol=2px)")
    print("  ※ E1b step0 diag는 gray0 하단 절반(gray0_v)을 사용 → 차이 있을 수 있음")
    print(f"  {'조건':<18} {'E1a(a) m':>8} {'prec@2':>7}  {'E1b ref m':>10} {'prec':>5}  판정")
    print("  " + "-" * 60)
    baseline_rows = all_config_results.get("baseline", [])
    for factor in [1.5, 2.0, 3.0]:
        pname = f"frame0 vs {factor:.1f}x"
        row   = next((r for r in baseline_rows
                      if r['pair'] == pname and r['det'] == 'SIFT'), None)
        ref_m, ref_p = E1B_STEP0_REF[factor]
        if row:
            m_now  = row['matches']
            prec2  = row['tol'][2][1]
            m_ok   = "OK" if m_now == ref_m else f"DIFF({m_now}!={ref_m})"
            p_ok   = "OK" if abs(prec2 - ref_p) < 0.01 else f"DIFF({prec2:.3f}!={ref_p:.3f})"
            print(f"  {pname:<18} {m_now:>8d} {prec2:>6.1%}  {ref_m:>10d} {ref_p:>4.1%}  {m_ok} {p_ok}")
        else:
            print(f"  {pname:<18} 데이터 없음  ref: m={ref_m} prec={ref_p:.1%}")

    print("\nE1a 완료.")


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
    조건: set1 frame0<->frame1, frame0<->1.5/2/3x 축소본 (최종 SIFT_FINAL_FLAGS).
    변수: ratio in {off(1.0), 0.6, 0.75, 0.9}
    지표: 매칭 수, 정답 수, precision,
          inlier_ratio (RANSAC tau=3px 기준),
          iters_needed = ceil(log(1-0.99) / log(1-w^4))  [w = inlier_ratio]
    """
    tools_dir = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from test_pairs import downscaled_copy, correct_matches
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E2')
    os.makedirs(out_dir, exist_ok=True)

    RATIOS = [1.0, 0.6, 0.75, 0.9]   # 1.0 = ratio test 비활성
    gray0 = load_gray(FRAME0)
    gray1 = load_gray(FRAME1)
    H_01, tol_01 = load_checkpoint_H('0-1')

    xy0, d0 = sift(gray0, **SIFT_FINAL_FLAGS)
    xy1, d1 = sift(gray1, **SIFT_FINAL_FLAGS)

    conditions = [("frame0-frame1", xy1, d1, H_01, tol_01 or 2.0)]
    for f in (1.5, 2.0, 3.0):
        img_b, T = downscaled_copy(gray0, f)
        xy_b, d_b = sift(img_b, **SIFT_FINAL_FLAGS)
        conditions.append((f"frame0 vs {f:.1f}x", xy_b, d_b, T, 2.0))

    def iters_needed(w: float, p: float = 0.99, s: int = 4) -> int:
        """N = ceil(log(1-p) / log(1-w^s)). w=0 -> inf, w=1 -> 1."""
        if w <= 0:
            return 999999
        if w >= 1:
            return 1
        import math
        return int(np.ceil(math.log(1 - p) / math.log(1 - w ** s)))

    rows = []
    for ratio in RATIOS:
        label = f"ratio={'off' if ratio == 1.0 else ratio}"
        for cname, xy_b, d_b, T, tol in conditions:
            if T is None:
                continue
            matches = ratio_test_match(d0, d_b, ratio)
            n_m = len(matches)
            ok = correct_matches(xy0, xy_b, matches, T, tol=tol) if n_m else np.zeros(0, bool)
            prec = float(ok.mean()) if n_m else 0.0

            # inlier_ratio via RANSAC (normalize=True, refit=False: 강의 외 추가)
            # n_iter=2000: w가 낮을 때 inlier_ratio 과소평가 방지
            if n_m >= 4:
                src_m = xy0[matches[:, 0]]
                dst_m = xy_b[matches[:, 1]]
                _, inliers = ransac(src_m, dst_m,
                                    n_iter=2000, tau=RANSAC_TAU, seed=0,
                                    normalize=True,    # 명시적
                                    refit=False)       # 명시적 — 4점 sample H 그대로
                w = float(inliers.sum()) / n_m
            else:
                w = 0.0
            n_needed = iters_needed(w)

            rows.append((label, cname, n_m, int(ok.sum()), prec, w, n_needed))
            print(f"  [{label}] {cname}: m={n_m}, ok={int(ok.sum())}, "
                  f"prec={prec:.1%}, w={w:.3f}, N_needed={n_needed}")

    # 결과 저장
    csv_path = os.path.join(out_dir, 'e2_ratio.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['ratio', 'condition', 'matches', 'correct', 'precision',
                     'inlier_ratio', 'iters_needed'])
        for label, cname, nm, nok, prec, w, nit in rows:
            wr.writerow([label, cname, nm, nok, f"{prec:.4f}", f"{w:.4f}", nit])
    print(f"\n결과 저장: {out_dir}/")


# ── E3: 4-pt DLT vs inlier refit × normalization (checkpoints 기반) ──────────

def run_e3():
    """
    E3: 호모그래피 추정 방식 비교 (normalize x refit 2x2 그리드).
    조건: set1 frame0<->frame1, SIFT 매칭 -> RANSAC -> H 추정.
    변수1: normalize (False=강의 기준, True=Hartley 1997 정규화)
    변수2: refit    (False=강의 기준/best 4점 sample H, True=inlier 전체 재추정)
    지표: 체크포인트 대응점 재투영 오차 (mean / max px)
    checkpoints.json 5점만 사용 (dense 사용 금지)

    ransac()의 normalize, refit은 기본값에 의존하지 않고 항상 명시적으로 전달.
    """
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac, reproj_error

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E3')
    os.makedirs(out_dir, exist_ok=True)

    # 체크포인트 대응점 로드 (SIFT 매칭과 완전히 독립된 GT)
    ckpt_path = CHECKPOINTS_PATH  # E3 평가는 checkpoints.json 5점만 사용
    with open(ckpt_path, encoding='utf-8') as f:
        ckpt_data = json.load(f)
    print(f"E3: 체크포인트 로드 ({os.path.basename(ckpt_path)})")

    # 4 조건: normalize x refit (기본값에 의존하지 않고 명시적으로 전달)
    conditions = [
        ("norm=F refit=F (강의 기준)", False, False),
        ("norm=T refit=F",             True,  False),
        ("norm=F refit=T",             False, True),
        ("norm=T refit=T (코드 기본)", True,  True),
    ]

    # 평가 쌍: (pair 이름, frame A 경로, frame B 경로)
    pair_list = [
        ("0-1", FRAME0, FRAME1),
        ("1-2", FRAME1, FRAME2),
    ]

    rows = []
    total_fallback = 0

    for pair_key, frame_a, frame_b in pair_list:
        if pair_key not in ckpt_data:
            print(f"  {pair_key}: 체크포인트 없음 — 건너뜀")
            continue
        corr     = np.array(ckpt_data[pair_key], dtype=np.float64)
        ckpt_src = corr[:, :2]
        ckpt_dst = corr[:, 2:]

        gray_a = load_gray(frame_a)
        gray_b = load_gray(frame_b)
        xy_a, d_a = sift(gray_a, **SIFT_FINAL_FLAGS)
        xy_b, d_b = sift(gray_b, **SIFT_FINAL_FLAGS)
        matches = ratio_test_match(d_a, d_b, ratio=RATIO_DEFAULT)
        src_pts = xy_a[matches[:, 0]]
        dst_pts = xy_b[matches[:, 1]]
        print(f"\n  pair {pair_key}: {len(corr)}점 체크포인트  SIFT 매칭 {len(matches)}개")
        print(f"  {'조건':<27} {'inlier':>7} {'ckpt mean':>10} {'ckpt max':>10}")
        print("  " + "-" * 57)

        fallback_count = 0
        for label, normalize, refit in conditions:
            H_est, inliers = ransac(src_pts, dst_pts,
                                    n_iter=RANSAC_ITERS, tau=RANSAC_TAU, seed=0,
                                    normalize=normalize,
                                    refit=refit)
            if inliers.sum() == 0:
                fallback_count += 1
                total_fallback += 1
            errs     = reproj_error(H_est, ckpt_src, ckpt_dst)
            mean_e   = float(errs.mean())
            max_e    = float(errs.max())
            n_inlier = int(inliers.sum())
            rows.append((pair_key, label, normalize, refit, n_inlier, mean_e, max_e, fallback_count))
            print(f"  {label:<27} {n_inlier:>7} {mean_e:>10.3f} {max_e:>10.3f}")

        if fallback_count > 0:
            print(f"  [경고] pair {pair_key}: RANSAC fallback {fallback_count}회 발동")

    if total_fallback > 0:
        print(f"\n  [경고] 전체 fallback {total_fallback}회")

    csv_path = os.path.join(out_dir, 'e3_homography.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['pair', 'condition', 'normalize', 'refit', 'n_inlier',
                     'ckpt_mean_px', 'ckpt_max_px', 'fallback_count'])
        for pair_key, label, norm, ref, ni, me, xe, fc in rows:
            wr.writerow([pair_key, label, norm, ref, ni, f"{me:.4f}", f"{xe:.4f}", fc])

    print(f"\n결과 저장: {out_dir}/")
    print("  -> norm=F,refit=F(강의)와 norm=T,refit=T(기본값)의 ckpt 오차 차이를 확인할 것.")


# ── E4: RANSAC iters × tau 그리드 (10 runs) ─────────────────────────────────

def run_e4():
    """
    E4: RANSAC 파라미터 그리드 탐색.
    변수: iters ∈ {20, 100, 500} × tau ∈ {1, 3, 10} → 9 조건
    반복: 조건별 10 run (seed 0~9, 모두 다름)
    지표: inlier 수 mean/std, 체크포인트 재투영 오차 mean/std
    normalize=True, refit=False: RANSAC 자체 효과만 측정 (inlier 재추정 없음)
    fallback_count: inliers.sum()==0 (RANSAC fallback 발동) 횟수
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
    print(f"\n  {'iters':>6} {'tau':>5}  {'inliers mean':>13} {'+-std':>6}  "
          f"{'reproj mean':>12} {'+-std':>7}  {'fallback':>8}")
    print("  " + "-" * 68)
    for iters in ITERS_LIST:
        for tau in TAU_LIST:
            inliers_runs  = []
            reproj_runs   = []
            fallback_count = 0
            for seed in range(N_RUNS):
                H, inliers = ransac(src_pts, dst_pts,
                                    n_iter=iters, tau=tau, seed=seed,
                                    normalize=True,    # 명시적 -- 기본값에 의존 금지
                                    refit=False)       # 명시적 -- RANSAC 자체 효과만 측정
                if inliers.sum() == 0:
                    fallback_count += 1
                inliers_runs.append(int(inliers.sum()))
                errs = reproj_error(H, ckpt_src, ckpt_dst)
                reproj_runs.append(float(errs.mean()))
            m_in  = float(np.mean(inliers_runs))
            s_in  = float(np.std(inliers_runs))
            m_rep = float(np.mean(reproj_runs))
            s_rep = float(np.std(reproj_runs))
            rows.append((iters, tau, m_in, s_in, m_rep, s_rep, fallback_count))
            print(f"  {iters:>6d} {tau:>5.0f}  "
                  f"{m_in:>13.1f} {s_in:>6.2f}  "
                  f"{m_rep:>11.3f}px {s_rep:>6.3f}px  {fallback_count:>8d}")

    csv_path = os.path.join(out_dir, 'e4_ransac.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['n_iter', 'tau', 'normalize', 'refit',
                     'inliers_mean', 'inliers_std',
                     'reproj_mean_px', 'reproj_std_px', 'fallback_count'])
        for r in rows:
            wr.writerow([r[0], r[1], True, False,
                         f"{r[2]:.2f}", f"{r[3]:.2f}",
                         f"{r[4]:.4f}", f"{r[5]:.4f}", r[6]])

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: iters가 늘수록 inlier std가 줄고, "
          "tau가 클수록 inlier 수는 늘지만 reproj 오차도 커짐.")


# ── E5: forward vs inverse × nearest vs bilinear, 홀 시각화 ─────────────────

def run_e5():
    """
    E5: 왜핑 방식 2x2 비교.
    변수1: inverse / forward
    변수2: nearest / bilinear
    지표: hole 수, hole 비율 (footprint 기준)
      hole = footprint 내부 AND 값을 받지 못한 픽셀
      footprint = src 4 모서리를 H로 투영한 볼록 사각형 ∩ canvas
      hole_rate = hole_count / footprint_area
    그림: 왜핑 4장 + hole 위치 4장 + nearest vs bilinear 확대 crop 비교 1장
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
    out_shape = (h, w)
    src_bgr = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)

    def _footprint_mask(H, src_shape, out_shape_hw):
        """src 4 모서리를 H로 투영한 볼록 사각형 내부를 canvas 위 bool mask로 반환."""
        H_s, W_s = src_shape[:2]
        H_o, W_o = out_shape_hw
        corners = np.array([[0, 0], [W_s-1, 0], [W_s-1, H_s-1], [0, H_s-1]],
                           dtype=np.float64)
        hc = np.c_[corners, np.ones(4)] @ H.T  # (4,3)
        pts = hc[:, :2] / hc[:, 2:3]           # (4,2) in (x,y)
        # canvas 그리드
        XX, YY = np.meshgrid(np.arange(W_o, dtype=np.float64),
                             np.arange(H_o, dtype=np.float64))
        pxy = np.stack([XX.ravel(), YY.ravel()], axis=1)   # (N, 2)
        # 볼록 다각형 내부 판정: 각 edge의 cross product 부호가 모두 같으면 내부
        cross = np.zeros((len(pxy), 4))
        for i in range(4):
            p1, p2 = pts[i], pts[(i + 1) % 4]
            d = p2 - p1
            to_p = pxy - p1
            cross[:, i] = d[0] * to_p[:, 1] - d[1] * to_p[:, 0]
        # CW(≤0) 또는 CCW(≥0) 모두 처리
        inside = ((cross >= -1e-6).all(axis=1)) | ((cross <= 1e-6).all(axis=1))
        return inside.reshape(H_o, W_o)

    # footprint는 H_01이 고정이므로 한 번만 계산
    footprint = _footprint_mask(H_01, src_bgr.shape, out_shape)
    footprint_area = int(footprint.sum())
    print(f"E5: footprint_area={footprint_area}px  canvas={h*w}px")

    rows = []
    warped_store = {}   # (method, interp) → warped image (crop 비교용)
    conditions = [
        ('inverse', 'nearest'),
        ('inverse', 'bilinear'),
        ('forward', 'nearest'),
        ('forward', 'bilinear'),
    ]

    for method, interp in conditions:
        tag = f"{method}_{interp}"
        if method == 'inverse':
            warped, mask = inverse_warp(src_bgr, H_01, out_shape, mode=interp)
        else:
            warped, mask = forward_warp(src_bgr, H_01, out_shape, mode=interp)

        # hole = footprint 안쪽 AND 값을 못 받은 픽셀
        hole_map   = footprint & ~mask
        hole_count = int(hole_map.sum())
        hole_rate  = float(hole_count) / footprint_area if footprint_area > 0 else 0.0

        cv2.imwrite(os.path.join(out_dir, f"warp_{tag}.jpg"), warped)

        hole_vis_bgr = cv2.cvtColor(
            cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        hole_vis_bgr[hole_map] = (0, 0, 255)
        cv2.imwrite(os.path.join(out_dir, f"hole_{tag}.jpg"), hole_vis_bgr)

        warped_store[(method, interp)] = warped
        rows.append((method, interp, hole_count, hole_rate))
        print(f"  [{tag}] hole={hole_count}  hole_rate(footprint)={hole_rate:.4f}")

    # ── nearest vs bilinear 확대 crop 비교 그림 (inverse warp) ──────────────
    warp_nn = warped_store.get(('inverse', 'nearest'))
    warp_bl = warped_store.get(('inverse', 'bilinear'))
    if warp_nn is not None and warp_bl is not None:
        # footprint 중심 근처 60×60 crop (경계선이 보이는 영역)
        fp_rows = np.where(footprint.any(axis=1))[0]
        fp_cols = np.where(footprint.any(axis=0))[0]
        cy = int(fp_rows.mean())
        # 오른쪽 가장자리 근처 (footprint 경계선이 명확한 곳)
        cx = int(fp_cols[-1]) - 40
        cx = max(40, min(w - 40, cx))
        CSIZE = 60
        cy0, cy1 = max(0, cy - CSIZE//2), min(h, cy + CSIZE//2)
        cx0, cx1 = max(0, cx - CSIZE//2), min(w, cx + CSIZE//2)
        crop_nn = warp_nn[cy0:cy1, cx0:cx1]
        crop_bl = warp_bl[cy0:cy1, cx0:cx1]
        # 4× 업스케일 (np.repeat — cv2.resize 사용 불가)
        UP = 4
        up_nn = np.repeat(np.repeat(crop_nn, UP, axis=0), UP, axis=1)
        up_bl = np.repeat(np.repeat(crop_bl, UP, axis=0), UP, axis=1)
        # 레이블 띠 추가
        lh = 24
        def _label(text, width):
            bar = np.zeros((lh, width, 3), dtype=np.uint8)
            cv2.putText(bar, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (200, 200, 200), 1)
            return bar
        col_nn = np.vstack([_label('inverse nearest', up_nn.shape[1]), up_nn])
        col_bl = np.vstack([_label('inverse bilinear', up_bl.shape[1]), up_bl])
        sep = np.full((col_nn.shape[0], 2, 3), 128, dtype=np.uint8)
        compare = np.hstack([col_nn, sep, col_bl])
        cv2.imwrite(os.path.join(out_dir, 'crop_interp_comparison.jpg'), compare)
        print(f"  저장: {out_dir}/crop_interp_comparison.jpg  "
              f"(crop {cy0}:{cy1},{cx0}:{cx1} → {UP}x)")

    csv_path = os.path.join(out_dir, 'e5_warp.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['method', 'interp', 'hole_count', 'hole_rate_footprint',
                     'footprint_area'])
        for method, interp, hc, hr in rows:
            wr.writerow([method, interp, hc, f"{hr:.6f}", footprint_area])
    print(f"\n결과 저장: {out_dir}/")
    print("  → inverse hole≈0, forward hole이 많음을 확인할 것.")
    print("  → crop_interp_comparison.jpg: nearest 계단 vs bilinear 부드러움 비교.")


# ── E6: blend band 폭 (0 / 10 / 50 / 200 / whole) ───────────────────────────

def run_e6():
    """
    E6: 블렌딩 경계 폭 비교.
    변수: band_width ∈ {0, 10, 50, 200, 'whole'}
    출력: 파노라마 이미지 5장 + overlap crop 비교 이미지 + CSV
    지표: pano 크기, seam_vis (seam 위 gradient / away gradient 비율),
          ghosting (overlap에서 alpha 가중 절대차)
    seam_vis, ghosting은 frame0–frame1 쌍에서만 계산 (전체 파노라마 아님).
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama
    from src.pano.warp import inverse_warp
    from src.pano.blend import alpha_blend, compute_alpha_map

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E6')
    os.makedirs(out_dir, exist_ok=True)

    BAND_WIDTHS = [0, 10, 50, 200, 'whole']
    frame_paths = sorted(_glob.glob(os.path.join(FRAME_DIR, '*.jpg')))
    if len(frame_paths) < 2:
        raise RuntimeError(f"E6: 프레임 부족 ({len(frame_paths)}개). extract_frames.py로 추출 필요.")
    print(f"E6: 프레임 {len(frame_paths)}개  band_width 조건 {BAND_WIDTHS}")

    # ── frame0, frame1 쌍 준비 (seam_vis + ghosting 계산용) ──────────────────
    bgr0 = cv2.imread(FRAME0)
    bgr1 = cv2.imread(FRAME1)
    gray0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)
    H_01, _ = load_checkpoint_H('0-1')
    if H_01 is None:
        raise RuntimeError("E6: checkpoints.json에 0-1 항목이 필요합니다.")

    h_f, w_f = gray0.shape
    pair_shape = (h_f, w_f)   # frame0, frame1 동일 크기로 왜핑

    # frame1을 frame0 좌표계로 warp (inverse, bilinear)
    warped_b, mask_b = inverse_warp(bgr1, H_01, pair_shape, mode='bilinear')
    # frame0은 identity warp (그 자체가 warped_a)
    mask_a = np.ones((h_f, w_f), dtype=bool)

    def _grad_x(img_gray):
        """x방향 유한차분 |∂I/∂x| (seam_vis 측정용)."""
        img = img_gray.astype(np.float64)
        gx = np.zeros_like(img)
        gx[:, 1:-1] = np.abs(img[:, 2:] - img[:, :-2]) / 2.0
        gx[:, 0]    = np.abs(img[:, 1] - img[:, 0])
        gx[:, -1]   = np.abs(img[:, -1] - img[:, -2])
        return gx

    # ── seam 위치 사전 계산 (band·α 무관, 모든 band 공통) ────────────────────
    # overlap = frame0 전체 AND frame1 warp 도달 영역
    overlap = mask_a & mask_b
    overlap_rows_pre = np.where(overlap.any(axis=1))[0]
    # 행마다 겹침 x 구간 중앙을 seam으로 고정
    seam_x_per_row = {}
    for _r in overlap_rows_pre:
        _ov = np.where(overlap[_r])[0]
        if len(_ov) < 5:
            continue
        _x_mid   = int((int(_ov[0]) + int(_ov[-1])) // 2)
        _x_left  = int(_ov[0])
        _x_right = int(_ov[-1])
        seam_x_per_row[_r] = (_x_mid, _x_left, _x_right)

    # ── 각 band 조건별 처리 ───────────────────────────────────────────────────
    rows      = []
    crop_imgs = []   # overlap crop 모음 (가로 이어붙임용)
    CROP_HALF = 200  # overlap 중심 ±200px

    for bw in BAND_WIDTHS:
        tag = f"band{bw}"
        print(f"  blend_band={bw} 실행 중...")

        # 전체 파노라마 (전체 프레임)
        pano, _ = run_panorama(
            frame_paths, SIFT_FINAL_FLAGS,
            ratio=RATIO_DEFAULT, ransac_iter=RANSAC_ITERS, ransac_tau=RANSAC_TAU,
            blend_band=bw, seed=0,
        )
        save_path = os.path.join(out_dir, f"pano_{tag}.jpg")
        cv2.imwrite(save_path, pano)
        print(f"    저장: {save_path}")

        # ── seam_vis + ghosting: frame0–frame1 쌍에서만 계산 ─────────────────
        blended_pair = alpha_blend(bgr0, mask_a, warped_b, mask_b, band_width=bw)

        # seam_vis: |gx| at 고정 seam 위치 (모든 band 동일 — band=0 포함)
        gray_blend = cv2.cvtColor(blended_pair, cv2.COLOR_BGR2GRAY)
        gx_map = _grad_x(gray_blend)
        seam_grads = []
        away_grads = []
        for _r, (_x_mid, _x_left, _x_right) in seam_x_per_row.items():
            _seam_cols = [c for c in [_x_mid - 1, _x_mid, _x_mid + 1]
                          if 0 <= c < w_f]
            _away_l = [c for c in [_x_mid - 21, _x_mid - 20, _x_mid - 19]
                       if _x_left <= c < w_f]
            _away_r = [c for c in [_x_mid + 19, _x_mid + 20, _x_mid + 21]
                       if 0 <= c <= _x_right]
            _away_cols = _away_l + _away_r
            if _seam_cols:
                seam_grads.append(float(gx_map[_r, _seam_cols].mean()))
            if _away_cols:
                away_grads.append(float(gx_map[_r, _away_cols].mean()))
        if seam_grads and away_grads:
            seam_vis = float(np.mean(seam_grads)) / (float(np.mean(away_grads)) + 1e-6)
        else:
            seam_vis = float('nan')

        # ghosting: α 가중 절대차
        # band=0은 alpha∈{0,1} → 2*min(alpha,1-alpha)=0 → 정의상 0.0
        if bw == 0:
            ghosting = 0.0
        else:
            alpha_map = compute_alpha_map(mask_a, mask_b, bw)
            gray_a_f  = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY).astype(np.float64)
            gray_b_f  = cv2.cvtColor(warped_b, cv2.COLOR_BGR2GRAY).astype(np.float64)
            alpha_ov  = alpha_map[overlap].astype(np.float64)
            diff_ov   = np.abs(gray_a_f[overlap] - gray_b_f[overlap])
            ghost_vals = 2.0 * np.minimum(alpha_ov, 1.0 - alpha_ov) * diff_ov
            ghosting   = float(ghost_vals.mean()) if len(ghost_vals) > 0 else float('nan')

        # ── overlap 중심 crop 저장 (crop_imgs에 추가) ─────────────────────────
        ov_cols_all = np.where(overlap.any(axis=0))[0]
        if len(ov_cols_all) > 0:
            x_center = int(ov_cols_all.mean())
            x_lo_c   = max(0, x_center - CROP_HALF)
            x_hi_c   = min(w_f, x_center + CROP_HALF)
            crop     = blended_pair[:, x_lo_c:x_hi_c]
        else:
            crop = blended_pair

        # 조건 레이블 추가
        label_crop = crop.copy()
        cv2.putText(label_crop, f"band={bw}", (4, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        crop_imgs.append(label_crop)

        rows.append((str(bw), pano.shape[0], pano.shape[1], seam_vis, ghosting))
        _sv = f"{seam_vis:.4f}" if not np.isnan(seam_vis) else "nan"
        _gh = f"{ghosting:.4f}" if not np.isnan(ghosting) else "nan (band=0 hard seam)"
        print(f"    seam_vis={_sv}  ghosting={_gh}")

    # ── crop 비교 이미지 저장 ─────────────────────────────────────────────────
    if crop_imgs:
        # 세로 크기 맞춰 가로 이어붙임
        max_h = max(c.shape[0] for c in crop_imgs)
        padded = []
        for c in crop_imgs:
            if c.shape[0] < max_h:
                pad = np.zeros((max_h - c.shape[0], c.shape[1], 3), dtype=np.uint8)
                c = np.vstack([c, pad])
            padded.append(c)
        crop_compare = np.hstack(padded)
        cv2.imwrite(os.path.join(out_dir, 'crop_band_comparison.jpg'), crop_compare)
        print(f"    저장: {out_dir}/crop_band_comparison.jpg")

    csv_path = os.path.join(out_dir, 'e6_blend.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['band_width', 'pano_h', 'pano_w', 'seam_vis', 'ghosting'])
        for bw_s, ph, pw, sv, gh in rows:
            sv_s = f"{sv:.6f}" if not (isinstance(sv, float) and np.isnan(sv)) else 'nan'
            gh_s = f"{gh:.6f}" if not (isinstance(gh, float) and np.isnan(gh)) else 'nan'
            wr.writerow([bw_s, ph, pw, sv_s, gh_s])

    print(f"\n결과 저장: {out_dir}/")
    print("  → band=0은 경계선이 선명하고 seam_vis↑, 'whole'은 ghosting↑ 경향 확인할 것.")


# ── E7: 비디오 프레임 간격 (5 / 15 / 30 / 60) ───────────────────────────────

def run_e7():
    """
    E7: 비디오 프레임 간격에 따른 체인 품질 비교.

    변수: N (비디오 프레임 간격) ∈ {5, 15, 30, 60}
    구간 0→1: src_frame {3, 3+N, 3+2N, ..., 451}  (양 끝 고정)
    구간 1→2: src_frame {451, 451+N, ..., 832}      (양 끝 고정)
    마지막 걸음은 N보다 짧을 수 있음.

    추출: tools/extract_frames.py 의 downsample() 을 그대로 import해 사용.
    검증: 비디오 frame 3/451/832 를 뽑아 기존 frame_000/001/002.jpg 와 픽셀 비교.
    지표:
      - pair당 inlier 수 (평균·최소)
      - 각 구간 끝 checkpoint 5점 reproj error (checkpoints.json)
        0→1은 참고, 1→2가 주 지표
    기록: 간격별 · 구간별 pair 수, 마지막 걸음 길이, 곱셈 횟수 (= pair 수)
    """
    _tools = os.path.join(os.path.dirname(__file__), '..', 'tools')
    if _tools not in sys.path:
        sys.path.insert(0, _tools)
    from extract_frames import downsample as _downsample

    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac, reproj_error

    VIDEO_PATH = os.path.join(os.path.dirname(__file__), '..',
                              'data', 'raw', 'videos', 'set1_take4.MOV')
    LONG_SIDE  = 1280
    # 기준 비디오 프레임 인덱스 (summary.json 기반)
    BASE_FRAMES = [3, 451, 832]   # → frame_000, frame_001, frame_002
    SEGMENTS = [
        ("0-1", BASE_FRAMES[0], BASE_FRAMES[1]),
        ("1-2", BASE_FRAMES[1], BASE_FRAMES[2]),
    ]

    with open(CHECKPOINTS_PATH, encoding='utf-8') as f:
        ckpt_data = json.load(f)

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E7')
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(VIDEO_PATH):
        print(f"E7: 비디오 없음 — {VIDEO_PATH}")
        print("  data/raw/videos/set1_take4.MOV 를 준비 후 재실행.")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"E7: 비디오 열기 실패 — {VIDEO_PATH}")
        return

    def _read_frame(src_idx):
        """비디오에서 src_idx 번 프레임을 읽어 downsample 적용."""
        cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"E7: frame {src_idx} 읽기 실패")
        return _downsample(frame, LONG_SIDE)

    # ── 픽셀 검증: ±1 이웃 비교로 중앙 frame이 최소 mean_diff임을 확인 ─────────
    # 각 기준 frame(3/451/832)의 ±1 이웃 3장을 frame_000/001/002.jpg와 비교.
    # 중앙 frame의 mean_diff가 가장 작으면 올바른 frame을 추출한 것.
    print("E7: 픽셀 검증 중 (±1 이웃 비교)...")
    ref_names   = ["frame_000.jpg", "frame_001.jpg", "frame_002.jpg"]
    pixel_ok    = True
    for base_idx, ref_name in zip(BASE_FRAMES, ref_names):
        ref_img = cv2.imread(os.path.join(FRAME_DIR, ref_name))
        if ref_img is None:
            print(f"  {ref_name}: 파일 없음 — 건너뜀")
            continue
        neighbors = [base_idx - 1, base_idx, base_idx + 1]
        diffs = {}
        for idx in neighbors:
            try:
                ext = _read_frame(idx)
                if ext.shape != ref_img.shape:
                    diffs[idx] = float('inf')
                else:
                    diffs[idx] = float(
                        np.abs(ext.astype(np.int32) - ref_img.astype(np.int32)).mean())
            except Exception:
                diffs[idx] = float('inf')
        min_idx = min(diffs, key=diffs.get)
        status = "OK" if min_idx == base_idx else "MISMATCH"
        for idx in neighbors:
            marker = " ← min" if idx == min_idx else ""
            print(f"    frame {idx}: mean_diff={diffs[idx]:.4f}{marker}")
        print(f"  {ref_name}: 최소 frame={min_idx}  기대={base_idx}  {status}")
        if min_idx != base_idx:
            pixel_ok = False
    if pixel_ok:
        print("  픽셀 검증 통과 — 모든 기준 frame이 ±1 중 최소 mean_diff.")
    else:
        print("  경고: 픽셀 불일치 — 추출 frame index 확인 필요. 계속 진행.")

    # ── 간격별 실험 ───────────────────────────────────────────────────────────
    TARGET_INTERVALS = [5, 15, 30, 60]
    csv_rows = []

    for N in TARGET_INTERVALS:
        print(f"\nE7: N={N} (비디오 프레임 간격)...")

        for seg_key, seg_start, seg_end in SEGMENTS:
            # 구간 내 src_frame 목록: seg_start, seg_start+N, ..., seg_end
            indices = list(range(seg_start, seg_end, N))
            if not indices or indices[-1] != seg_end:
                indices.append(seg_end)   # 마지막은 항상 seg_end
            # 중복 제거 (seg_start == seg_end 인 경우 방어)
            indices = sorted(set(indices))

            n_pairs   = len(indices) - 1
            last_step = indices[-1] - indices[-2]
            n_mults   = n_pairs    # H 체인에서 행렬 곱 횟수

            print(f"  구간 {seg_key}: {n_pairs}쌍  마지막걸음={last_step}  곱셈={n_mults}회")

            # 프레임 로드 + grayscale + SIFT
            frames_bgr  = [_read_frame(idx) for idx in indices]
            frames_gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
            kps_list    = [sift(g, **SIFT_FINAL_FLAGS) for g in frames_gray]

            # 인접 쌍별 H 추정
            H_pairs_seg    = []
            inlier_counts  = []
            for k in range(n_pairs):
                xy_a, da = kps_list[k]
                xy_b, db = kps_list[k + 1]
                m = ratio_test_match(da, db, RATIO_DEFAULT)
                if len(m) < 4:
                    print(f"    pair {k} (frames {indices[k]}-{indices[k+1]}): "
                          f"매칭 부족 ({len(m)}개)")
                    H_pairs_seg.append(np.eye(3))
                    inlier_counts.append(0)
                    continue
                H_pair, inliers = ransac(
                    xy_a[m[:, 0]], xy_b[m[:, 1]],
                    n_iter=RANSAC_ITERS, tau=RANSAC_TAU, seed=k,
                )
                n_in = int(inliers.sum())
                inlier_counts.append(n_in)
                H_pairs_seg.append(H_pair)
                print(f"    pair {k} (frames {indices[k]}-{indices[k+1]}): "
                      f"matches={len(m)}  inliers={n_in}")

            # H 체인: seg_start → seg_end
            # H_pair[k]: frames[k] → frames[k+1]
            # H_chain = H_pair[n-1] @ ... @ H_pair[0]
            H_chain = np.eye(3)
            for H_p in H_pairs_seg:
                H_chain = H_p @ H_chain

            # checkpoint 5점 reproj error
            if seg_key in ckpt_data:
                corr     = np.array(ckpt_data[seg_key], dtype=np.float64)
                errs     = reproj_error(H_chain, corr[:, :2], corr[:, 2:])
                ckpt_mean = float(errs.mean())
                ckpt_max  = float(errs.max())
            else:
                ckpt_mean = ckpt_max = float('nan')

            inlier_mean = float(np.mean(inlier_counts)) if inlier_counts else float('nan')
            inlier_min  = int(min(inlier_counts)) if inlier_counts else -1

            print(f"  구간 {seg_key}: inlier avg={inlier_mean:.1f} min={inlier_min}  "
                  f"ckpt mean={ckpt_mean:.2f}px max={ckpt_max:.2f}px")

            csv_rows.append({
                'N': N,
                'seg': seg_key,
                'n_pairs': n_pairs,
                'last_step': last_step,
                'n_mults': n_mults,
                'inlier_mean': inlier_mean,
                'inlier_min': inlier_min,
                'ckpt_reproj_mean': ckpt_mean,
                'ckpt_reproj_max': ckpt_max,
            })

    cap.release()

    csv_path = os.path.join(out_dir, 'e7_interval.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['N', 'seg', 'n_pairs', 'last_step', 'n_mults',
                     'inlier_mean', 'inlier_min',
                     'ckpt_reproj_mean', 'ckpt_reproj_max'])
        for r in csv_rows:
            def _fmt(v):
                if isinstance(v, float):
                    return 'nan' if np.isnan(v) else f"{v:.4f}"
                return str(v)
            wr.writerow([r['N'], r['seg'], r['n_pairs'], r['last_step'], r['n_mults'],
                         _fmt(r['inlier_mean']), r['inlier_min'],
                         _fmt(r['ckpt_reproj_mean']), _fmt(r['ckpt_reproj_max'])])

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: N 증가 → 쌍 수 감소, 마지막 걸음 단축, "
          "checkpoint reproj error(1-2 구간)로 체인 오차 비교.")


# ── E8: 참조 프레임 — first vs middle ───────────────────────────────────────

def run_e8():
    """
    E8: 체인 참조 프레임 선택 비교.
    변수: ref_idx = 0 (first) vs ref_idx = n//2 (middle)
    지표: 파노라마 크기, 양 끝 프레임의 area_stretch
      area_stretch = Shoelace 공식으로 투영된 4 모서리 넓이 / (W*H)
      1.0이면 왜곡 없음, 클수록 프레임이 많이 늘어남.
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac
    from src.pano.chain import chain_to_reference

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'results', 'E8')
    os.makedirs(out_dir, exist_ok=True)

    def shoelace_area(pts):
        """
        Shoelace 공식으로 순서대로 주어진 4 꼭짓점의 넓이 반환.

        Parameters
        ----------
        pts : (4, 2) 배열 — (x, y) 순서로 모서리 4개

        Returns
        -------
        area : float
        """
        n = len(pts)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += pts[i, 0] * pts[j, 1]
            area -= pts[j, 0] * pts[i, 1]
        return 0.5 * abs(area)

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

    h_f, w_f = gray_list[0].shape   # (H, W)
    orig_area = float(w_f * h_f)

    # 끝 프레임 모서리 4개 (x, y), 반시계 방향
    corners_xy = np.array([
        [0,       0      ],
        [w_f - 1, 0      ],
        [w_f - 1, h_f - 1],
        [0,       h_f - 1],
    ], dtype=np.float64)                   # (4, 2)
    corners_h = np.c_[corners_xy,
                      np.ones(4)].T        # (3, 4) 동차 좌표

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

        # 양 끝 프레임의 area_stretch 계산
        chain = chain_to_reference(H_pairs, ref_idx=ref_idx)
        stretches = []
        for k in [0, n - 1]:
            p = chain[k] @ corners_h       # (3, 4)
            p_xy = (p[:2] / p[2]).T        # (4, 2) — 참조 좌표계에서의 위치
            area = shoelace_area(p_xy)
            stretches.append(area / orig_area)

        rows.append((name, ref_idx, pano.shape[0], pano.shape[1],
                     stretches[0], stretches[-1]))
        print(f"  저장: {save_path}  크기={pano.shape[1]}x{pano.shape[0]}")
        print(f"  area_stretch — frame0: {stretches[0]:.4f}  "
              f"frame{n-1}: {stretches[-1]:.4f}")

    csv_path = os.path.join(out_dir, 'e8_ref.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['ref_mode', 'ref_idx', 'pano_h', 'pano_w',
                     'area_stretch_first', 'area_stretch_last'])
        for name, ri, ph, pw, sf, sl in rows:
            wr.writerow([name, ri, ph, pw, f"{sf:.6f}", f"{sl:.6f}"])

    print(f"\n결과 저장: {out_dir}/")
    print("  → 보기 포인트: middle ref에서 양 끝 area_stretch가 균형 잡히는지 확인.")
    print("    area_stretch=1.0이면 왜곡 없음, >1이면 프레임이 늘어남.")


# ── E9: Set 2 (parallax 처리) ────────────────────────────────────────────────

def run_e9():
    """
    E9: 두 번째 촬영 세트(Set 2) — 시차(parallax)가 있는 환경에서 품질 평가.
    지표:
      pair별: matches, inliers, inlier_ratio, inlier 평균 residual (px)
      set별: n_frames, pano 크기
    Set 2 프레임이 없으면 준비 방법을 안내하고 종료.
    """
    import glob as _glob
    from src.pano.pipeline import run_panorama
    from src.pano.sift_desc import sift
    from src.pano.match import ratio_test_match
    from src.pano.homography import ransac, reproj_error

    SET2_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set2_take5')
    out_dir  = os.path.join(os.path.dirname(__file__), '..', 'results', 'E9')
    os.makedirs(out_dir, exist_ok=True)

    set2_frames = sorted(_glob.glob(os.path.join(SET2_DIR, '*.jpg')))
    if len(set2_frames) < 2:
        print("E9: Set 2 (set2_take5) 프레임이 없거나 부족합니다.")
        print(f"  경로: {SET2_DIR}")
        print("  준비 방법:")
        print("    1) 시차 환경에서 촬영한 영상(mp4/mov)을 data/ 에 넣기")
        print("    2) python tools/extract_frames.py \\")
        print(f"           data/<set2_video>.mp4 --out {SET2_DIR}")
        print("    3) python experiments/run.py --exp E9 으로 재실행")
        return

    set1_frames = sorted(_glob.glob(os.path.join(FRAME_DIR, '*.jpg')))
    datasets = [("set1", set1_frames), ("set2", set2_frames)]

    set_rows  = []   # set 단위 CSV
    pair_rows = []   # pair 단위 CSV

    for set_name, frames in datasets:
        if len(frames) < 2:
            print(f"  {set_name}: 프레임 부족 ({len(frames)}개) — 건너뜀")
            continue
        print(f"\nE9: {set_name} ({len(frames)}개 프레임)...")

        # 인접 쌍별 매칭 통계
        for i in range(len(frames) - 1):
            g_a = cv2.cvtColor(cv2.imread(frames[i]),     cv2.COLOR_BGR2GRAY)
            g_b = cv2.cvtColor(cv2.imread(frames[i + 1]), cv2.COLOR_BGR2GRAY)
            xy_a, da = sift(g_a, **SIFT_FINAL_FLAGS)
            xy_b, db = sift(g_b, **SIFT_FINAL_FLAGS)
            m = ratio_test_match(da, db, RATIO_DEFAULT)
            n_m = len(m)
            if n_m >= 4:
                H_p, inliers = ransac(xy_a[m[:, 0]], xy_b[m[:, 1]],
                                      n_iter=RANSAC_ITERS, tau=RANSAC_TAU, seed=i)
                n_in = int(inliers.sum())
                inlier_ratio = float(n_in) / n_m
                if n_in > 0:
                    errs = reproj_error(H_p,
                                        xy_a[m[:, 0]][inliers],
                                        xy_b[m[:, 1]][inliers])
                    mean_residual = float(errs.mean())
                else:
                    mean_residual = float('nan')
            else:
                n_in = 0
                inlier_ratio = 0.0
                mean_residual = float('nan')
            print(f"  pair {i}-{i+1}: matches={n_m}  inliers={n_in}  "
                  f"ratio={inlier_ratio:.3f}  residual={mean_residual:.2f}px")
            pair_rows.append((set_name, i, i+1, n_m, n_in,
                              inlier_ratio, mean_residual))

        # 전체 파노라마
        try:
            pano, _ = run_panorama(
                frames, SIFT_FINAL_FLAGS,
                ratio=RATIO_DEFAULT, ransac_iter=RANSAC_ITERS, ransac_tau=RANSAC_TAU,
                blend_band=BLEND_BAND, seed=0,
            )
            save_path = os.path.join(out_dir, f"pano_{set_name}.jpg")
            cv2.imwrite(save_path, pano)
            set_rows.append((set_name, len(frames), pano.shape[0], pano.shape[1]))
            print(f"  저장: {save_path}  크기={pano.shape[1]}x{pano.shape[0]}")
        except Exception as e:
            print(f"  파노라마 생성 오류: {e}")
            set_rows.append((set_name, len(frames), -1, -1))

    # set 단위 CSV
    csv_set = os.path.join(out_dir, 'e9_parallax.csv')
    with open(csv_set, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['set', 'n_frames', 'pano_h', 'pano_w'])
        for r in set_rows:
            wr.writerow(r)

    # pair 단위 CSV
    csv_pair = os.path.join(out_dir, 'e9_pairs.csv')
    with open(csv_pair, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['set', 'pair_a', 'pair_b', 'matches', 'inliers',
                     'inlier_ratio', 'mean_residual_px'])
        for set_name, ia, ib, nm, ni, ir, mr in pair_rows:
            mr_s = f"{mr:.4f}" if not np.isnan(mr) else 'nan'
            wr.writerow([set_name, ia, ib, nm, ni, f"{ir:.4f}", mr_s])

    print(f"\n결과 저장: {out_dir}/")
    print("  → e9_pairs.csv: pair별 matches/inliers/ratio/residual")
    print("  → 보기 포인트: Set 2에서 inlier_ratio 감소, mean_residual 증가.")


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
