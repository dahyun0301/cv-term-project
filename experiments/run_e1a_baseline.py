# experiments/run_e1a_baseline.py — E1a 베이스라인 (강의 버전 descriptor)
# 실행: python experiments/run_e1a_baseline.py
#
# ============================================================
# 실제 사용 플래그 (sift / harris_sift 모두 동일하게 적용)
# ============================================================
# rotate_grid  = True   강의: 16x16 격자를 dominant orientation만큼 회전
# contrast_kps = True   강의: |DoG| < auto_thresh(≈4.38) 약한 키포인트 제거
#                        auto_thresh = 0.03 × 255 × (k5-1)/(k3-1)
#                        k5 = 2^(1/5)-1 ≈ 0.1487,  k3 = 2^(1/3)-1 ≈ 0.2599
#                        → 0.03 × 255 × 0.5721 ≈ 4.38
# subpixel     = False  (논문 플래그, 미사용)
# edge_kps     = False  (논문 플래그, 미사용)
# ori_gauss    = False  (논문 플래그, 미사용)
# trilinear    = False  (논문 플래그, 미사용)
# multi_ori    = False  (논문 플래그, 미사용)
# clip_desc    = False  (논문 플래그, 미사용)
# upsample     = False  (논문 플래그, 미사용)
#
# Harris 추가 설정:
#   harris_sigma=1.0, harris_k=0.05, harris_thresh=1e-6, harris_nms=5
#   desc_sigma=1.5  (고정 스케일)
#   방향 할당 방식은 SIFT와 동일 (_assign_oris_multi, multi_ori=False, ori_gauss=False)
# ============================================================
import os, sys, csv, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc  import sift, harris_sift
from src.pano.match      import ratio_test_match
from src.pano.homography import dlt, reproj_error
from test_pairs          import downscaled_copy, correct_matches

# ── 경로 ─────────────────────────────────────────────────────────────────────
FRAMES_DIR  = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4')
DENSE_CKPT  = os.path.join(os.path.dirname(__file__), '..', 'data', 'checkpoints_dense.json')
OUT_DIR     = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1a', 'baseline')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 플래그 (변경 금지: 이 블록이 결과 파일 헤더에 그대로 복사됨) ─────────────
SIFT_FLAGS = dict(
    rotate_grid  = True,   # 강의 버전
    contrast_kps = True,   # 강의 버전  (auto threshold ≈ 4.38)
    subpixel     = False,  # 논문 플래그
    edge_kps     = False,  # 논문 플래그
    ori_gauss    = False,  # 논문 플래그
    trilinear    = False,  # 논문 플래그
    multi_ori    = False,  # 논문 플래그
    clip_desc    = False,  # 논문 플래그
    upsample     = False,  # 논문 플래그
)

HARRIS_DESC_FLAGS = dict(
    rotate_grid  = True,   # 강의 버전  (SIFT와 동일)
    ori_gauss    = False,
    trilinear    = False,
    multi_ori    = False,
    clip_desc    = False,
)

RATIO     = 0.75
TOLS_ADJ  = [2, 4, 6, 8]   # 인접 프레임용 복수 tol
TOL_DS    = 2.0             # 축소본용 tol


# ── 헬퍼 ─────────────────────────────────────────────────────────────────────

def flags_header():
    lines = ["=" * 60, "실제 사용 플래그", "=" * 60]
    lines.append("SIFT:")
    for k, v in SIFT_FLAGS.items():
        lines.append(f"  {k:<14} = {str(v)}")
    lines.append("Harris descriptor (SIFT와 동일, contrast_kps 없음):")
    for k, v in HARRIS_DESC_FLAGS.items():
        lines.append(f"  {k:<14} = {str(v)}")
    lines.append(f"  harris_sigma   = 1.0")
    lines.append(f"  harris_k       = 0.05")
    lines.append(f"  harris_thresh  = 1e-6")
    lines.append(f"  harris_nms     = 5")
    lines.append(f"  desc_sigma     = 1.5  (고정 스케일)")
    lines.append(f"ratio = {RATIO},  tol_adj = {TOLS_ADJ},  tol_ds = {TOL_DS}")
    lines.append("=" * 60)
    return "\n".join(lines)


def checkpoint_H(pair_key):
    """dense checkpoint DLT H와 점별 재투영 오차 반환."""
    with open(DENSE_CKPT, 'r', encoding='utf-8') as f:
        ckpts = json.load(f)
    corr   = np.array(ckpts[pair_key], dtype=np.float64)
    H      = dlt(corr[:, :2], corr[:, 2:])
    errs   = reproj_error(H, corr[:, :2], corr[:, 2:])
    return H, len(corr), errs


def save_match_img(gray_a, gray_b, xy_a, xy_b, matches, ok, path, label="", max_draw=300):
    h0, w0 = gray_a.shape; h1, w1 = gray_b.shape
    h = max(h0, h1)
    canvas = np.zeros((h, w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = cv2.cvtColor(gray_a, cv2.COLOR_GRAY2BGR)
    canvas[:h1, w0:] = cv2.cvtColor(gray_b, cv2.COLOR_GRAY2BGR)
    for pass_ok in (False, True):
        drawn = 0
        for idx, (i, j) in enumerate(matches):
            if bool(ok[idx]) != pass_ok or drawn >= max_draw:
                continue
            x0_ = int(xy_a[i, 0]); y0_ = int(xy_a[i, 1])
            x1_ = int(xy_b[j, 0]) + w0; y1_ = int(xy_b[j, 1])
            col = (0, 200, 0) if pass_ok else (0, 0, 200)
            cv2.line(canvas, (x0_, y0_), (x1_, y1_), col, 1)
            cv2.circle(canvas, (x0_, y0_), 3, col, -1)
            cv2.circle(canvas, (x1_, y1_), 3, col, -1)
            drawn += 1
    n_ok = int(ok.sum())
    text = f"{label} ok={n_ok}/{len(ok)}={n_ok/max(len(ok),1):.0%}  GREEN=ok RED=wrong"
    cv2.putText(canvas, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    cv2.imwrite(path, canvas)


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    header = flags_header()
    print(header)

    # ── 프레임 로드 ───────────────────────────────────────────
    frames_gray = []
    frames_color = []
    for i in range(3):
        p = os.path.join(FRAMES_DIR, f"frame_00{i}.jpg")
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        c = cv2.imread(p, cv2.IMREAD_COLOR)
        assert g is not None, f"파일 없음: {p}"
        frames_gray.append(g)
        frames_color.append(c)

    # ── SIFT / Harris 검출·기술 ────────────────────────────────
    print("\nSIFT 계산 중...")
    sift_kps = []
    for i, g in enumerate(frames_gray):
        xy, desc = sift(g, **SIFT_FLAGS)
        sift_kps.append((xy, desc))
        print(f"  frame{i}: {len(xy)} 키포인트")

    print("Harris 계산 중...")
    harris_kps = []
    for i, g in enumerate(frames_gray):
        xy, desc = harris_sift(g, **HARRIS_DESC_FLAGS)
        harris_kps.append((xy, desc))
        print(f"  frame{i}: {len(xy)} 키포인트")

    # ── 체크포인트 H 출력 ─────────────────────────────────────
    print("\n체크포인트 DLT H:")
    H_01, n01, e01 = checkpoint_H("0-1")
    H_12, n12, e12 = checkpoint_H("1-2")
    print(f"  0-1 ({n01}점): mean={e01.mean():.2f}px max={e01.max():.2f}px")
    print(f"  1-2 ({n12}점): mean={e12.mean():.2f}px max={e12.max():.2f}px")

    # ── 결과 수집 ─────────────────────────────────────────────
    rows = []

    # ─ 인접 프레임: tol별 테이블 ─────────────────────────────
    print("\n인접 프레임 (복수 tol):")
    adj_rows = []
    for pair_key, (H_ref, n_ck), ia, ib in [
        ("0-1", (H_01, n01), 0, 1),
        ("1-2", (H_12, n12), 1, 2),
    ]:
        for det, kps in [("SIFT", sift_kps), ("Harris", harris_kps)]:
            xy_a, desc_a = kps[ia]
            xy_b, desc_b = kps[ib]
            matches = ratio_test_match(desc_a, desc_b, ratio=RATIO)
            if len(matches) == 0:
                for tol in TOLS_ADJ:
                    adj_rows.append(dict(pair=pair_key, detector=det,
                                         tol=tol, n_kps_a=len(xy_a), n_kps_b=len(xy_b),
                                         n_match=0, n_ok=0, precision=0.0))
                continue
            # H_ref를 사용한 정답 판별 (reproj_error < tol)
            # correct_matches 형식에 맞게: T = H_ref
            for tol in TOLS_ADJ:
                ok = correct_matches(xy_a, xy_b, matches, H_ref, tol=float(tol))
                n_ok = int(ok.sum())
                prec = float(ok.mean())
                adj_rows.append(dict(pair=pair_key, detector=det,
                                     tol=tol, n_kps_a=len(xy_a), n_kps_b=len(xy_b),
                                     n_match=len(matches), n_ok=n_ok, precision=prec))
                print(f"  {pair_key} {det:6s} tol={tol}px: "
                      f"kps=({len(xy_a)},{len(xy_b)}) match={len(matches)} "
                      f"ok={n_ok} prec={prec:.1%}")
            # 매칭 그림 (tol=4px 기준)
            ok4 = correct_matches(xy_a, xy_b, matches, H_ref, tol=4.0)
            img_path = os.path.join(OUT_DIR, f"adj_{pair_key.replace('-','_')}_{det.lower()}.jpg")
            save_match_img(frames_gray[ia], frames_gray[ib],
                           xy_a, xy_b, matches, ok4, img_path,
                           f"adj{pair_key} {det} tol=4px")
            # rows용 (tol=4px)
            rows.append(dict(condition=f"adj{pair_key}", detector=det,
                             n_kps_a=len(xy_a), n_kps_b=len(xy_b),
                             n_match=len(matches), n_ok=int(ok4.sum()),
                             precision=float(ok4.mean()), tol=4, source=f"dense{n_ck}pt"))

    # ─ 축소본: frame_000 vs 1.5/2/3x ─────────────────────────
    print("\n축소본 (tol=2px):")
    gray0 = frames_gray[0]
    for factor in (1.5, 2.0, 3.0):
        gray_ds, T = downscaled_copy(gray0, factor)

        for det, (xy_a, desc_a) in [("SIFT",  sift_kps[0]),
                                     ("Harris", harris_kps[0])]:
            if det == "SIFT":
                xy_b, desc_b = sift(gray_ds, **SIFT_FLAGS)
            else:
                xy_b, desc_b = harris_sift(gray_ds, **HARRIS_DESC_FLAGS)

            matches = ratio_test_match(desc_a, desc_b, ratio=RATIO)
            ok = (correct_matches(xy_a, xy_b, matches, T, tol=TOL_DS)
                  if len(matches) > 0 else np.zeros(0, bool))
            n_ok = int(ok.sum())
            prec = float(ok.mean()) if len(ok) > 0 else 0.0

            lbl = f"ds{factor:.0f}x" if factor != 1.5 else "ds1.5x"
            rows.append(dict(condition=lbl, detector=det,
                             n_kps_a=len(xy_a), n_kps_b=len(xy_b),
                             n_match=len(matches), n_ok=n_ok,
                             precision=prec, tol=int(TOL_DS), source="test_pairs_T"))
            print(f"  {factor:.1f}x {det:6s}: kps=({len(xy_a)},{len(xy_b)}) "
                  f"match={len(matches)} ok={n_ok} prec={prec:.1%}")

            img_path = os.path.join(OUT_DIR, f"ds{factor:.0f}x_{det.lower()}.jpg")
            save_match_img(gray0, gray_ds, xy_a, xy_b, matches, ok, img_path,
                           f"ds{factor:.1f}x {det}")

    # ── 저장: summary.txt ─────────────────────────────────────
    summary_path = os.path.join(OUT_DIR, "summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(header + "\n\n")

        f.write("== 인접 프레임 (복수 tol) ==\n")
        f.write(f"{'pair':>4} {'det':>6} {'tol':>4} {'kps_a':>6} {'kps_b':>6} "
                f"{'match':>6} {'ok':>5} {'prec':>7}\n")
        for r in adj_rows:
            f.write(f"{r['pair']:>4} {r['detector']:>6} {r['tol']:>4} "
                    f"{r['n_kps_a']:>6} {r['n_kps_b']:>6} "
                    f"{r['n_match']:>6} {r['n_ok']:>5} {r['precision']:>7.1%}\n")

        f.write("\n== 축소본 (tol=2px) + 인접 프레임 (tol=4px) ==\n")
        f.write(f"{'cond':>10} {'det':>6} {'kps_a':>6} {'kps_b':>6} "
                f"{'match':>6} {'ok':>5} {'prec':>7} {'tol':>4} {'ref':>12}\n")
        for r in rows:
            f.write(f"{r['condition']:>10} {r['detector']:>6} "
                    f"{r['n_kps_a']:>6} {r['n_kps_b']:>6} "
                    f"{r['n_match']:>6} {r['n_ok']:>5} {r['precision']:>7.1%} "
                    f"{r['tol']:>4} {r['source']:>12}\n")

    # ── 저장: results.csv ─────────────────────────────────────
    csv_path = os.path.join(OUT_DIR, "results.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        # 헤더 블록: 플래그 전체
        f.write("# " + header.replace("\n", "\n# ") + "\n")
        fieldnames = ["condition", "detector", "n_kps_a", "n_kps_b",
                      "n_match", "n_ok", "precision", "tol", "source"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k])
                        for k in fieldnames})

        # 인접 프레임 복수 tol도 별도 섹션
        f.write("\n# == 인접 프레임 복수 tol ==\n")
        adj_fields = ["pair", "detector", "tol", "n_kps_a", "n_kps_b",
                      "n_match", "n_ok", "precision"]
        w2 = csv.DictWriter(f, fieldnames=adj_fields)
        w2.writeheader()
        for r in adj_rows:
            w2.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k])
                         for k in adj_fields})

    print(f"\n저장 완료: {OUT_DIR}")
    print(f"  summary.txt, results.csv, 매칭 이미지 {len(rows) + len(adj_rows)//len(TOLS_ADJ)}개")
    print("\n" + header)


if __name__ == "__main__":
    main()
