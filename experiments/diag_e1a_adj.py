# diag_e1a_adj.py — E1a 이웃 프레임(0-1, 1-2) 매칭 오차 진단
# 실행: python experiments/diag_e1a_adj.py
#
# 분석 조건: baseline SIFT / final SIFT × pair 0-1 / 1-2 (4가지)
# 출력:
#   - 오차 히스토그램 (GT H 기준 reproj 오차, 0-2/2-4/4-8/8-16/16-32/32+ px)
#   - scatter: 오차 vs 가장 가까운 checkpoint까지 거리
#   - RANSAC(τ=3px, norm, refit, seed=0) inlier 수
#   - RANSAC H와 GT H의 checkpoint 위치에서의 차이 (px)
#   저장: results/E1a/diag/

import os
import sys
import json
import csv

_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _root)

import numpy as np
import cv2

from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match
from src.pano.homography import dlt, ransac, reproj_error

# ── 경로 ──────────────────────────────────────────────────────────────────────
_exp = os.path.dirname(__file__)
FRAME_DIR = os.path.join(_exp, '..', 'data', 'frames', 'set1_take4')
FRAME0 = os.path.join(FRAME_DIR, 'frame_000.jpg')
FRAME1 = os.path.join(FRAME_DIR, 'frame_001.jpg')
FRAME2 = os.path.join(FRAME_DIR, 'frame_002.jpg')
DENSE_CKPT = os.path.join(_exp, '..', 'data', 'checkpoints_dense.json')
SPARSE_CKPT = os.path.join(_exp, '..', 'data', 'checkpoints.json')
OUT_DIR = os.path.join(_exp, '..', 'results', 'E1a', 'diag')

# ── SIFT 플래그 ───────────────────────────────────────────────────────────────
BASELINE_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=False, edge_kps=False, subpixel=False,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)
FINAL_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=True, edge_kps=True, subpixel=True,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)

# ── 오차 히스토그램 구간 ──────────────────────────────────────────────────────
BINS = [(0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 1e9)]
BIN_LABELS = ['0-2', '2-4', '4-8', '8-16', '16-32', '32+']


def _load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"이미지 로드 실패: {path}"
    return img


def _load_ckpt(pair_key):
    """Dense 우선, 없으면 sparse. (src_xy, dst_xy, 출처 label) 반환."""
    for path, label in [(DENSE_CKPT, 'dense'), (SPARSE_CKPT, 'sparse')]:
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        if pair_key in data:
            arr = np.array(data[pair_key], dtype=np.float64)
            return arr[:, :2], arr[:, 2:], label, len(arr)
    return None, None, None, 0


def _make_H_gt(ckpt_src, ckpt_dst):
    """DLT(normalize=True)로 GT H 추정."""
    return dlt(ckpt_src, ckpt_dst, normalize=True)


def _proj(H, pts):
    """H @ [x,y,1] → (x', y') (N, 2)."""
    h = np.c_[pts, np.ones(len(pts))] @ H.T
    w = h[:, 2:3]
    safe = np.abs(w) > 1e-10
    w = np.where(safe, w, 1.0)
    return h[:, :2] / w


def _hist(errs):
    return [int(((errs >= lo) & (errs < hi)).sum()) for lo, hi in BINS]


def run_diag():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Matplotlib (없어도 CSV는 항상 저장)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        HAS_MPL = True
    except Exception:
        HAS_MPL = False
        print("[경고] matplotlib 없음 — CSV만 저장")

    # ── 프레임 로드 + SIFT ────────────────────────────────────────────────────
    print("프레임 로드 중...")
    gray0 = _load_gray(FRAME0)
    gray1 = _load_gray(FRAME1)
    gray2 = _load_gray(FRAME2)

    configs = [('baseline', BASELINE_FLAGS), ('final', FINAL_FLAGS)]

    # 먼저 각 config의 keypoints 계산 (두 pair가 공유하므로 한 번만)
    kps_cache = {}
    for cfg_name, flags in configs:
        print(f"  SIFT({cfg_name}) frame0 frame1 frame2 ...")
        xy0, d0 = sift(gray0, **flags)
        xy1, d1 = sift(gray1, **flags)
        xy2, d2 = sift(gray2, **flags)
        kps_cache[cfg_name] = (xy0, d0, xy1, d1, xy2, d2)

    # ── checkpoint 로드 ───────────────────────────────────────────────────────
    cs01, cd01, lab01, n01 = _load_ckpt('0-1')
    cs12, cd12, lab12, n12 = _load_ckpt('1-2')
    H_gt_01 = _make_H_gt(cs01, cd01) if cs01 is not None else None
    H_gt_12 = _make_H_gt(cs12, cd12) if cs12 is not None else None
    print(f"\nGT H 0-1: {lab01} {n01}점   GT H 1-2: {lab12} {n12}점")

    # ── 진단 루프 ─────────────────────────────────────────────────────────────
    summary_rows = []

    for cfg_name, flags in configs:
        xy0, d0, xy1, d1, xy2, d2 = kps_cache[cfg_name]

        pairs = [
            ('0-1', xy0, d0, xy1, d1, H_gt_01, cs01, cd01, '01'),
            ('1-2', xy1, d1, xy2, d2, H_gt_12, cs12, cd12, '12'),
        ]

        for pair_name, xa, da, xb, db, H_gt, ckpt_src, ckpt_dst, slug in pairs:
            print(f"\n{'='*58}")
            print(f"  {cfg_name}  pair {pair_name}")

            if H_gt is None:
                print("  GT H 없음 — 건너뜀")
                continue

            # 매칭
            matches = ratio_test_match(da, db)
            if len(matches) == 0:
                print("  매칭 없음 — 건너뜀")
                continue

            src_pts = xa[matches[:, 0]]
            dst_pts = xb[matches[:, 1]]
            n_m = len(matches)

            # 1) GT H 기준 매칭 오차
            errs = reproj_error(H_gt, src_pts, dst_pts)
            hist = _hist(errs)

            # 2) 체크포인트까지 최소 거리 (매칭 source point 기준)
            if ckpt_src is not None:
                diffs = src_pts[:, None, :] - ckpt_src[None, :, :]  # (N, K, 2)
                dists = np.linalg.norm(diffs, axis=2).min(axis=1)   # (N,)
            else:
                dists = None

            # 3) RANSAC
            H_ransac, inliers = ransac(src_pts, dst_pts,
                                       n_iter=500, tau=3.0, seed=0,
                                       normalize=True, refit=True)
            n_in = int(inliers.sum())

            # 4) checkpoint 위치에서 GT H residual / RANSAC H reproj / H 간 직접 거리
            if ckpt_src is not None:
                gt_res      = reproj_error(H_gt,     ckpt_src, ckpt_dst)
                ransac_repr = reproj_error(H_ransac, ckpt_src, ckpt_dst)
                # 두 H가 같은 source 점을 각각 어디로 보내는지 차이
                p_gt     = _proj(H_gt,     ckpt_src)
                p_ransac = _proj(H_ransac, ckpt_src)
                h_diff   = np.linalg.norm(p_ransac - p_gt, axis=1)
            else:
                gt_res = ransac_repr = h_diff = None

            # ── 콘솔 출력 ──────────────────────────────────────────────────
            print(f"  매칭: {n_m}개   RANSAC inliers: {n_in}개")
            print(f"  오차 히스토그램 (GT H 기준 reproj):")
            max_h = max(hist + [1])
            for lab, cnt in zip(BIN_LABELS, hist):
                bar = '#' * max(1, cnt * 30 // max_h) if cnt > 0 else ''
                print(f"    {lab:>6}px: {cnt:4d}  |{bar}")

            if gt_res is not None:
                print(f"  checkpoint 위치 오차:")
                print(f"    GT H residual:   mean={gt_res.mean():.2f}px  max={gt_res.max():.2f}px")
                print(f"    RANSAC H reproj: mean={ransac_repr.mean():.2f}px  max={ransac_repr.max():.2f}px")
                print(f"    H_ransac vs H_gt 직접 차이: mean={h_diff.mean():.2f}px  max={h_diff.max():.2f}px")

            # ── 개별 매칭 CSV ───────────────────────────────────────────────
            match_csv = os.path.join(OUT_DIR, f'matches_{cfg_name}_{slug}.csv')
            with open(match_csv, 'w', newline='', encoding='utf-8') as f:
                wr = csv.writer(f)
                wr.writerow(['i', 'xa', 'ya', 'xb', 'yb',
                             'reproj_err_px', 'nearest_ckpt_dist_px', 'is_inlier'])
                for k in range(n_m):
                    nd = f"{dists[k]:.2f}" if dists is not None else ''
                    wr.writerow([k,
                                 f"{src_pts[k,0]:.2f}", f"{src_pts[k,1]:.2f}",
                                 f"{dst_pts[k,0]:.2f}", f"{dst_pts[k,1]:.2f}",
                                 f"{errs[k]:.4f}", nd, int(inliers[k])])

            # ── checkpoint RANSAC 비교 CSV ──────────────────────────────────
            if ckpt_src is not None:
                ck_csv = os.path.join(OUT_DIR, f'ransac_ckpt_{cfg_name}_{slug}.csv')
                with open(ck_csv, 'w', newline='', encoding='utf-8') as f:
                    wr = csv.writer(f)
                    wr.writerow(['k', 'src_x', 'src_y', 'dst_x', 'dst_y',
                                 'gt_H_residual_px', 'ransac_H_reproj_px',
                                 'H_diff_at_src_px'])
                    for k in range(len(ckpt_src)):
                        wr.writerow([k,
                                     f"{ckpt_src[k,0]:.2f}", f"{ckpt_src[k,1]:.2f}",
                                     f"{ckpt_dst[k,0]:.2f}", f"{ckpt_dst[k,1]:.2f}",
                                     f"{gt_res[k]:.4f}",
                                     f"{ransac_repr[k]:.4f}",
                                     f"{h_diff[k]:.4f}"])

            # ── 그림 ────────────────────────────────────────────────────────
            if HAS_MPL:
                _save_hist(plt, cfg_name, pair_name, hist, n_m, n_in, slug)
                if dists is not None:
                    _save_scatter(plt, cfg_name, pair_name, dists, errs, slug)

            # 요약 행
            row = dict(
                config=cfg_name, pair=pair_name,
                n_matches=n_m, n_inliers=n_in,
            )
            for lab, cnt in zip(BIN_LABELS, hist):
                row[f'hist_{lab}'] = cnt
            if gt_res is not None:
                row['gt_res_mean'] = f"{gt_res.mean():.3f}"
                row['gt_res_max']  = f"{gt_res.max():.3f}"
                row['ransac_repr_mean'] = f"{ransac_repr.mean():.3f}"
                row['ransac_repr_max']  = f"{ransac_repr.max():.3f}"
                row['h_diff_mean'] = f"{h_diff.mean():.3f}"
                row['h_diff_max']  = f"{h_diff.max():.3f}"
            summary_rows.append(row)

    # ── 요약 CSV ─────────────────────────────────────────────────────────────
    if summary_rows:
        sum_csv = os.path.join(OUT_DIR, 'diag_summary.csv')
        fieldnames = list(summary_rows[0].keys())
        with open(sum_csv, 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=fieldnames)
            wr.writeheader()
            wr.writerows(summary_rows)
        print(f"\n요약 CSV: {sum_csv}")

    print(f"\n완료 → {OUT_DIR}/")


def _save_hist(plt, cfg_name, pair_name, hist, n_m, n_in, slug):
    colors = ['#2ca02c', '#98df8a', '#ffbb78', '#ff7f0e', '#d62728', '#8c0000']
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(BIN_LABELS)), hist, color=colors)
    ax.set_xticks(range(len(BIN_LABELS)))
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel('GT H reprojection error (px)')
    ax.set_ylabel('Match count')
    ax.set_title(
        f'E1a {cfg_name} pair {pair_name}: match error histogram\n'
        f'(N={n_m}, RANSAC inliers={n_in})'
    )
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f'hist_{cfg_name}_{slug}.png')
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"  저장: {out}")


def _save_scatter(plt, cfg_name, pair_name, dists, errs, slug):
    # y축 클리핑: 100px 초과는 outlier로 별도 표시
    CLIP = 100.0
    n_clip = int((errs > CLIP).sum())
    errs_clipped = np.clip(errs, 0, CLIP)
    colors = np.where(errs < 4.0, '#2ca02c', '#d62728')

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(dists, errs_clipped, c=colors, alpha=0.4, s=15)
    ax.axhline(4.0, color='orange', linestyle='--', linewidth=1, label='tol=4px')
    ax.set_xlabel('Distance to nearest checkpoint (px)')
    ax.set_ylabel('GT H reprojection error (px)')
    title = (f'E1a {cfg_name} pair {pair_name}: error vs checkpoint proximity')
    if n_clip > 0:
        title += f'\n(y clipped at {CLIP}px; {n_clip} pts above)'
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f'scatter_{cfg_name}_{slug}.png')
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"  저장: {out}")


if __name__ == '__main__':
    run_diag()
