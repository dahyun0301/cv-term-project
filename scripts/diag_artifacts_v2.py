"""
diag_artifacts_v2.py — A3/B4/C7 재측정 (최종 파노라마 건드리지 않음)
결과: results/diag_artifacts_v2/

A3: overlap y-band(40px)별 cross-correlation, lag ±40px, 검은 픽셀 마스크
    + inlier 매칭 y-히스토그램
    + checkpoint reprojection error 표
B4: y 구간(매칭 띠 안/밖)별 residual
C7: 크레인 canvas 좌표, A1 source map 값, frame_000 원본 crop
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from src.pano.sift_desc  import sift
from src.pano.match      import ratio_test_match
from src.pano.homography import ransac, reproj_error
from src.pano.chain      import chain_to_reference
from src.pano.warp       import inverse_warp, canvas_shape
from src.pano.blend      import compute_alpha_map

# ── 경로 ─────────────────────────────────────────────────────────────────────
ROOT      = os.path.join(os.path.dirname(__file__), '..')
FRAME_DIR = os.path.join(ROOT, 'data', 'frames', 'set1_take4')
FRAME0    = os.path.join(FRAME_DIR, 'frame_000.jpg')
FRAME1    = os.path.join(FRAME_DIR, 'frame_001.jpg')
FRAME2    = os.path.join(FRAME_DIR, 'frame_002.jpg')
CKPT_PATH = os.path.join(ROOT, 'data', 'checkpoints.json')
OUT_DIR   = os.path.join(ROOT, 'results', 'diag_artifacts_v2')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 최종 파노라마 동일 파라미터 ─────────────────────────────────────────────
SIFT_FLAGS = dict(
    rotate_grid=True, contrast_kps=True,
    ori_gauss=True, edge_kps=True, subpixel=True,
    trilinear=False, multi_ori=False, ori_parabola=False,
    clip_desc=False, upsample=False,
)
RATIO       = 0.75
RANSAC_ITER = 500
RANSAC_TAU  = 3.0
SEED        = 0
BLEND_BAND  = 50
REF_IDX     = 1

# ── 헬퍼 ─────────────────────────────────────────────────────────────────────
def _proj(H, pts):
    h = np.c_[pts, np.ones(len(pts))] @ H.T
    return h[:, :2] / h[:, 2:3]

def _save(path, img):
    cv2.imwrite(path, img)
    print(f"  저장: {path}")

def _savefig(path):
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  저장: {path}")

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: SIFT + RANSAC
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: SIFT + RANSAC")
print("=" * 60)

frames_bgr  = [cv2.imread(p) for p in (FRAME0, FRAME1, FRAME2)]
frames_gray = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in frames_bgr]
H_fw, W_fw  = frames_bgr[0].shape[:2]

kps   = [sift(g, **SIFT_FLAGS) for g in frames_gray]
pairs = [(0, 1), (1, 2)]

H_pairs    = []
all_matches = []  # (src_pts, dst_pts, inliers, m_idx)
for ia, ib in pairs:
    xy_a, d_a = kps[ia]; xy_b, d_b = kps[ib]
    m = ratio_test_match(d_a, d_b, RATIO)
    src = xy_a[m[:, 0]]; dst = xy_b[m[:, 1]]
    H, inl = ransac(src, dst, n_iter=RANSAC_ITER, tau=RANSAC_TAU,
                    seed=SEED + ia, normalize=True, refit=True)
    H_pairs.append(H)
    all_matches.append((src, dst, inl, m))
    print(f"  pair {ia}-{ib}: {len(m)} matches, {int(inl.sum())} inliers")

chain   = chain_to_reference(H_pairs, ref_idx=REF_IDX)
src_hw  = frames_bgr[0].shape[:2]
out_shape, (tx, ty) = canvas_shape(chain, src_hw)
T_off   = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
chain_c = [T_off @ C for C in chain]
print(f"  캔버스 {out_shape[1]}x{out_shape[0]},  tx={tx:.1f} ty={ty:.1f}")

warps, masks = [], []
for bgr, Hc in zip(frames_bgr, chain_c):
    w, m = inverse_warp(bgr, Hc, out_shape, mode='bilinear')
    warps.append(w); masks.append(m)

# A1 출처 맵 (C7에서 사용)
mask01   = masks[0] | masks[1]
alpha01  = compute_alpha_map(masks[0], masks[1], BLEND_BAND)
alpha12  = compute_alpha_map(mask01, masks[2], BLEND_BAND)
contrib  = np.zeros((*out_shape, 3), dtype=np.float32)
ov01     = masks[0] & masks[1]
only0    = masks[0] & ~masks[1]
only1    = masks[1] & ~masks[0]
contrib[only0, 0] = 1.0
contrib[only1, 1] = 1.0
contrib[ov01,  0] = alpha01[ov01]
contrib[ov01,  1] = 1.0 - alpha01[ov01]
mask_12_ov = mask01 & masks[2]
only2 = masks[2] & ~mask01
contrib[only2, 2] = 1.0
c_stage1 = contrib[mask_12_ov].copy()
a12_v    = alpha12[mask_12_ov, None]
contrib[mask_12_ov] = c_stage1 * a12_v + np.array([0, 0, 1], dtype=np.float32) * (1 - a12_v)
# source_map[r,c] = argmax(contrib[r,c]) → 0/1/2
any_mask   = masks[0] | masks[1] | masks[2]
source_map = np.full(out_shape, -1, dtype=np.int8)
source_map[any_mask] = np.argmax(contrib[any_mask], axis=1).astype(np.int8)

# ═══════════════════════════════════════════════════════════════════════════════
# A3 재측정: y-band별 cross-correlation + 매칭 y-히스토그램
# ═══════════════════════════════════════════════════════════════════════════════
print("\nA3: y-band 별 cross-correlation (lag ±40px, 검은 픽셀 마스크)...")

BAND_H  = 40    # y 띠 높이 (px)
MAX_LAG = 40    # 탐색 범위 ±40px

gray0_c = cv2.cvtColor(warps[0], cv2.COLOR_BGR2GRAY).astype(np.float64)
gray1_c = cv2.cvtColor(warps[1], cv2.COLOR_BGR2GRAY).astype(np.float64)

# frame0-frame1 overlap 열 범위
# frame1은 reference → canvas에서 ty~ty+H_fw
sculpt_y_lo = int(ty + 120); sculpt_y_hi = int(ty + 680)
sculpt_y_lo = max(0, sculpt_y_lo); sculpt_y_hi = min(out_shape[0], sculpt_y_hi)

overlap_01 = masks[0] & masks[1]
ov01_col_mask = overlap_01[sculpt_y_lo:sculpt_y_hi].any(axis=0)
ov01_cols     = np.where(ov01_col_mask)[0]

band_centers = []
band_lags    = []
band_valid   = []

if len(ov01_cols) > 0:
    cx_lo = int(ov01_cols[0])
    cx_hi = int(ov01_cols[-1])
    # canvas y 전체 범위를 BAND_H 단위로 분할
    y_start = max(0, int(ty))
    y_end   = min(out_shape[0], int(ty + H_fw))
    bands   = range(y_start, y_end, BAND_H)

    for y0 in bands:
        y1 = min(y0 + BAND_H, y_end)
        if y1 <= y0:
            continue
        # 마스크: 두 프레임 모두 valid인 픽셀만
        m0_band = masks[0][y0:y1, cx_lo:cx_hi].astype(np.float64)
        m1_band = masks[1][y0:y1, cx_lo:cx_hi].astype(np.float64)
        both    = (m0_band > 0) & (m1_band > 0)
        if both.sum() < 10:
            continue

        g0_band = gray0_c[y0:y1, cx_lo:cx_hi]
        g1_band = gray1_c[y0:y1, cx_lo:cx_hi]

        # 행별 mean (valid 픽셀만), 그 후 열 방향 1D 신호로 collapse
        # → valid 픽셀 가중 평균으로 각 열의 대표값
        col_cnt = both.sum(axis=0).clip(1)
        s0 = (g0_band * both).sum(axis=0) / col_cnt
        s1 = (g1_band * both).sum(axis=0) / col_cnt
        # valid column만 사용
        col_valid = col_cnt > 0
        if col_valid.sum() < 2 * MAX_LAG + 5:
            continue
        s0v = s0[col_valid]; s1v = s1[col_valid]
        s0v = s0v - s0v.mean(); s1v = s1v - s1v.mean()
        n0 = np.linalg.norm(s0v); n1 = np.linalg.norm(s1v)
        if n0 < 1e-6 or n1 < 1e-6:
            continue
        s0v /= n0; s1v /= n1

        n_cc = len(s0v)
        # FFT cross-correlation
        cc_full = np.real(np.fft.ifft(np.fft.fft(s0v) * np.conj(np.fft.fft(s1v))))
        # lag 배열 → 중심 ±MAX_LAG 만 탐색
        lags_all = np.arange(n_cc)
        lags_all[lags_all > n_cc // 2] -= n_cc
        # ±MAX_LAG 범위 인덱스
        win_mask = np.abs(lags_all) <= MAX_LAG
        if win_mask.sum() == 0:
            continue
        cc_win  = cc_full.copy()
        cc_win[~win_mask] = -np.inf
        peak_idx = int(np.argmax(cc_win))
        peak_lag = int(lags_all[peak_idx])

        band_centers.append((y0 + y1) / 2)
        band_lags.append(peak_lag)
        band_valid.append(both.sum())

band_centers = np.array(band_centers)
band_lags    = np.array(band_lags, dtype=np.float64)
print(f"  분석된 y-band 수: {len(band_centers)}")
if len(band_lags) > 0:
    print(f"  lag 범위: {band_lags.min():.0f} ~ {band_lags.max():.0f} px  "
          f"(평균 {band_lags.mean():.1f} px)")

# 매칭 inlier y 히스토그램 (pair 0-1, 1-2)
# → dst 좌표(frame1 좌표계) + ty 오프셋으로 canvas y 환산
# pair 0-1: inlier dst y → canvas y ≈ dst_y + ty
src01, dst01, inl01, _ = all_matches[0]
src12, dst12, inl12, _ = all_matches[1]
# pair 0-1: src는 frame0, dst는 frame1 (reference = canvas -ty)
# canvas y ≈ dst_y + ty  (frame1 warp는 T_off @ chain[1], chain[1]=I → ty 이동)
inl01_y_canvas = dst01[inl01, 1] + ty
# pair 1-2: src는 frame1, dst는 frame2
# frame1 canvas y ≈ src_y + ty
inl12_y_canvas = src12[inl12, 1] + ty

# ── 그래프 1: A3 shift + 매칭 히스토그램 ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 6),
                         sharey=True, gridspec_kw={'wspace': 0.08})

y_lo_plot = max(0, int(ty) - 20)
y_hi_plot = min(out_shape[0], int(ty + H_fw) + 20)
BIN_H = BAND_H  # 히스토그램 bin 높이 = 띠 높이
bins_y = np.arange(y_lo_plot, y_hi_plot + BIN_H, BIN_H)

# 왼쪽: pair 0-1 y-histogram
ax0 = axes[0]
ax0.hist(inl01_y_canvas, bins=bins_y, orientation='horizontal',
         color='steelblue', edgecolor='white', linewidth=0.3, alpha=0.85)
ax0.set_xlabel('inlier 수 (pair 0-1)', fontsize=10)
ax0.set_ylabel('canvas y (px)', fontsize=10)
ax0.set_title('pair 0-1\ninlier y 분포', fontsize=10)
ax0.invert_yaxis()
ax0.yaxis.set_major_locator(ticker.MultipleLocator(80))
ax0.grid(axis='x', alpha=0.3)

# 가운데: A3 lag vs y
ax1 = axes[1]
if len(band_centers) > 0:
    ax1.scatter(band_lags, band_centers, c='crimson', s=20, zorder=3)
    ax1.plot(band_lags, band_centers, 'r-', lw=0.8, alpha=0.6)
ax1.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
ax1.axvline(-MAX_LAG, color='gray', lw=0.5, ls=':')
ax1.axvline( MAX_LAG, color='gray', lw=0.5, ls=':')
ax1.set_xlabel('수평 어긋남 lag (px)\n(양수=frame0이 오른쪽에)', fontsize=9)
ax1.set_title(f'A3 y-band별 수평 어긋남\n(band={BAND_H}px, lag±{MAX_LAG}px)', fontsize=10)
ax1.set_xlim(-MAX_LAG - 5, MAX_LAG + 5)
ax1.grid(axis='y', alpha=0.3)

# 오른쪽: pair 1-2 y-histogram
ax2 = axes[2]
ax2.hist(inl12_y_canvas, bins=bins_y, orientation='horizontal',
         color='darkorange', edgecolor='white', linewidth=0.3, alpha=0.85)
ax2.set_xlabel('inlier 수 (pair 1-2)', fontsize=10)
ax2.set_title('pair 1-2\ninlier y 분포', fontsize=10)
ax2.grid(axis='x', alpha=0.3)

for ax in axes:
    ax.set_ylim(y_hi_plot, y_lo_plot)  # y 아래로 증가

fig.suptitle('A3 수평 어긋남(cross-corr) + inlier 매칭 y-분포', fontsize=12, y=1.01)
_savefig(os.path.join(OUT_DIR, 'A3_shift_and_match_hist.png'))

# ── Checkpoint reprojection error 표 (A3 교차 확인) ───────────────────────────
print("\nA3 체크포인트 교차 확인...")
with open(CKPT_PATH, 'r') as f:
    ckpts = json.load(f)

ckpt_rows = []
for pair_key, (ia, ib), in zip(['0-1', '1-2'], [(0, 1), (1, 2)]):
    H = H_pairs[0 if pair_key == '0-1' else 1]
    pts = ckpts[pair_key]
    for i, (x_a, y_a, x_b, y_b) in enumerate(pts):
        src_pt = np.array([[x_a, y_a]], dtype=np.float64)
        dst_pt = np.array([[x_b, y_b]], dtype=np.float64)
        err    = float(reproj_error(H, src_pt, dst_pt)[0])
        # src point → canvas y: pair 0-1 src=frame0, pair 1-2 src=frame1
        # frame0 canvas y: chain_c[0] 적용
        canvas_pt = _proj(chain_c[ia], src_pt)
        canvas_y  = float(canvas_pt[0, 1])
        ckpt_rows.append([pair_key, i + 1,
                          f'{x_a:.1f}', f'{y_a:.1f}',
                          f'{x_b:.1f}', f'{y_b:.1f}',
                          f'{canvas_y:.1f}', f'{err:.2f}'])
        print(f"  [{pair_key}] ckpt{i+1}: src=({x_a:.0f},{y_a:.0f}) "
              f"canvas_y={canvas_y:.0f}  reproj_err={err:.2f}px")

csv_ckpt = os.path.join(OUT_DIR, 'A3_checkpoint_reproj.csv')
with open(csv_ckpt, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['pair', 'ckpt_id',
                 'src_x', 'src_y', 'dst_x', 'dst_y',
                 'canvas_y', 'reproj_err_px'])
    for row in ckpt_rows:
        wr.writerow(row)
print(f"  저장: {csv_ckpt}")

# ─── checkpoint reproj error 텍스트 표 출력 ───────────────────────────────────
print(f"\n{'pair':>5} {'ckpt':>5} {'src_x':>7} {'src_y':>7} "
      f"{'canvas_y':>9} {'reproj_err(px)':>14}")
print("-" * 55)
for row in ckpt_rows:
    print(f"{row[0]:>5} {row[1]:>5} {row[2]:>7} {row[3]:>7} "
          f"{row[6]:>9} {row[7]:>14}")

# ═══════════════════════════════════════════════════════════════════════════════
# B4 재측정: y 구간(매칭 띠 안/밖)별 residual
# ═══════════════════════════════════════════════════════════════════════════════
print("\nB4: y 구간(매칭 띠 안/밖)별 residual...")

# 매칭이 집중되는 y-band 추정: inlier 가 많은 40% 구간
# pair별로 src y 기준으로 사용 (frame 좌표계)
def _band_threshold(y_arr, frac=0.4):
    """inlier y 분포에서 frac 비율이 들어오는 구간 [y_lo, y_hi] 추정."""
    if len(y_arr) == 0:
        return 0, 720
    y_sorted = np.sort(y_arr)
    lo_idx = int(len(y_sorted) * (0.5 - frac / 2))
    hi_idx = int(len(y_sorted) * (0.5 + frac / 2))
    lo_idx = max(0, lo_idx); hi_idx = min(len(y_sorted) - 1, hi_idx)
    return float(y_sorted[lo_idx]), float(y_sorted[hi_idx])

rows_b4 = []
pair_labels = ['0-1', '1-2']

for pi, (src_pts, dst_pts, inliers, m) in enumerate(all_matches):
    H       = H_pairs[pi]
    errs_all = reproj_error(H, src_pts, dst_pts)

    # 매칭 집중 y 구간: inlier src y 기준
    inl_src_y = src_pts[inliers, 1]
    band_lo, band_hi = _band_threshold(inl_src_y, frac=0.5)

    in_band  = (src_pts[:, 1] >= band_lo) & (src_pts[:, 1] < band_hi)
    out_band = ~in_band

    for region_mask, region_name in [(in_band, 'in_match_band'),
                                     (out_band, 'out_match_band')]:
        errs_r = errs_all[region_mask]
        inl_r  = inliers[region_mask]
        n_total = int(region_mask.sum())
        n_inl   = int(inl_r.sum())
        if n_total == 0:
            rows_b4.append([pair_labels[pi], region_name,
                            f'{band_lo:.0f}', f'{band_hi:.0f}',
                            0, 0, 'N/A', 'N/A', 'N/A', 'N/A'])
            continue
        mean_all = float(errs_r.mean())
        med_all  = float(np.median(errs_r))
        mean_inl = float(errs_r[inl_r].mean()) if n_inl > 0 else float('nan')
        med_inl  = float(np.median(errs_r[inl_r])) if n_inl > 0 else float('nan')
        rows_b4.append([pair_labels[pi], region_name,
                        f'{band_lo:.0f}', f'{band_hi:.0f}',
                        n_total, n_inl,
                        f'{mean_all:.2f}', f'{med_all:.2f}',
                        f'{mean_inl:.2f}' if n_inl > 0 else 'N/A',
                        f'{med_inl:.2f}'  if n_inl > 0 else 'N/A'])
        print(f"  pair {pair_labels[pi]} | {region_name:16s} "
              f"y=[{band_lo:.0f},{band_hi:.0f}] | "
              f"n={n_total:3d} inl={n_inl:3d} | "
              f"mean_all={mean_all:6.2f} med_all={med_all:6.2f} | "
              f"mean_inl={mean_inl if n_inl>0 else float('nan'):6.2f}px")

csv_b4 = os.path.join(OUT_DIR, 'B4_residual_by_y_band.csv')
with open(csv_b4, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['pair', 'region', 'match_band_y_lo', 'match_band_y_hi',
                 'n_matches', 'n_inliers',
                 'mean_all_px', 'median_all_px',
                 'mean_inlier_px', 'median_inlier_px'])
    for row in rows_b4:
        wr.writerow(row)
print(f"  저장: {csv_b4}")

# B4 시각화: inlier y 분포와 매칭 띠 범위 표시
fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=False)
for pi, ((src_pts, dst_pts, inliers, _), ax) in enumerate(zip(all_matches, axes)):
    inl_y = src_pts[inliers, 1]
    band_lo, band_hi = _band_threshold(inl_y, frac=0.5)
    ax.hist(inl_y, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axhspan(band_lo, band_hi, alpha=0.15, color='red', label=f'match band [{band_lo:.0f},{band_hi:.0f}]')
    ax.axvline(0, color='k', lw=0.5, ls='--')  # placeholder
    ax.set_xlabel('inlier src y (frame 좌표)', fontsize=10)
    ax.set_ylabel('count', fontsize=10)
    ax.set_title(f'pair {pairs[pi][0]}-{pairs[pi][1]} inlier y 분포\nmatch band (50%): [{band_lo:.0f}, {band_hi:.0f}]',
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle('B4 매칭 띠 경계 (50% 집중 구간)', fontsize=12)
_savefig(os.path.join(OUT_DIR, 'B4_match_band_hist.png'))

# ═══════════════════════════════════════════════════════════════════════════════
# C7 재측정: 크레인 canvas 좌표 + source map + 원본 crop
# ═══════════════════════════════════════════════════════════════════════════════
print("\nC7: 크레인 위치 확인...")

# 크레인(왼쪽, 원형 구멍 벽 위) = frame_000 의 왼쪽 상단
# frame0의 왼쪽 가장자리 → canvas 변환
# 여러 후보점을 canvas에 뿌려 source_map과 대조
CRANE_ROI_F0 = (480, 100, 730, 390)  # 원본 frame0 기준 (x1,y1,x2,y2)

# 크레인 ROI 중심점 → canvas
crane_cx_f0 = (CRANE_ROI_F0[0] + CRANE_ROI_F0[2]) / 2
crane_cy_f0 = (CRANE_ROI_F0[1] + CRANE_ROI_F0[3]) / 2
crane_pt_f0 = np.array([[crane_cx_f0, crane_cy_f0]], dtype=np.float64)
crane_canvas = _proj(chain_c[0], crane_pt_f0)
crane_cx_c   = int(round(float(crane_canvas[0, 0])))
crane_cy_c   = int(round(float(crane_canvas[0, 1])))

# source_map 값
src_val = int(source_map[crane_cy_c, crane_cx_c]) if (
    0 <= crane_cy_c < out_shape[0] and 0 <= crane_cx_c < out_shape[1]) else -1
src_name = {0: 'frame0', 1: 'frame1', 2: 'frame2', -1: 'outside'}[src_val]

print(f"  크레인 중심 frame0 좌표: ({crane_cx_f0:.0f}, {crane_cy_f0:.0f})")
print(f"  크레인 canvas 좌표: ({crane_cx_c}, {crane_cy_c})")
print(f"  source_map 값: {src_val} ({src_name})")

# frame0 원본 crop 저장 (ROI + 약간의 여유)
PAD = 20
x1_c, y1_c = max(0, CRANE_ROI_F0[0] - PAD), max(0, CRANE_ROI_F0[1] - PAD)
x2_c, y2_c = min(W_fw, CRANE_ROI_F0[2] + PAD), min(H_fw, CRANE_ROI_F0[3] + PAD)
crane_orig_crop = frames_bgr[0][y1_c:y2_c, x1_c:x2_c].copy()
# 중심 표시
cy_in_crop = int(crane_cy_f0) - y1_c
cx_in_crop = int(crane_cx_f0) - x1_c
cv2.drawMarker(crane_orig_crop, (cx_in_crop, cy_in_crop),
               (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
cv2.putText(crane_orig_crop,
            f'canvas({crane_cx_c},{crane_cy_c}) src={src_name}',
            (5, crane_orig_crop.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
_save(os.path.join(OUT_DIR, 'C7_crane_orig_crop.jpg'), crane_orig_crop)

# canvas warp에서 크레인 주변 crop
PAD_C = 80
cx1_c = max(0, crane_cx_c - PAD_C); cx2_c = min(out_shape[1], crane_cx_c + PAD_C)
cy1_c = max(0, crane_cy_c - PAD_C); cy2_c = min(out_shape[0], crane_cy_c + PAD_C)

crane_warp0_crop = warps[0][cy1_c:cy2_c, cx1_c:cx2_c].copy()
crane_warp1_crop = warps[1][cy1_c:cy2_c, cx1_c:cx2_c].copy()

# 중심 표시
def _mark_center(img, cx, cy, label, color):
    if 0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]:
        cv2.drawMarker(img, (cx, cy), color, cv2.MARKER_CROSS, 16, 2)
        cv2.putText(img, label, (cx + 5, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

_mark_center(crane_warp0_crop,
             crane_cx_c - cx1_c, crane_cy_c - cy1_c,
             f'({crane_cx_c},{crane_cy_c})', (0, 0, 255))
_mark_center(crane_warp1_crop,
             crane_cx_c - cx1_c, crane_cy_c - cy1_c,
             f'({crane_cx_c},{crane_cy_c})', (0, 255, 0))

sep = np.full((crane_warp0_crop.shape[0], 4, 3), 60, dtype=np.uint8)
crane_comp = np.hstack([crane_warp0_crop, sep, crane_warp1_crop])
cv2.putText(crane_comp, f'frame0 warp  src_map={src_name}',
            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 220, 255), 1)
cv2.putText(crane_comp, 'frame1 warp',
            (crane_warp0_crop.shape[1] + 8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
_save(os.path.join(OUT_DIR, 'C7_crane_canvas_crop.jpg'), crane_comp)

# source map 주변 시각화 (크레인 주변)
src_vis = np.zeros((cy2_c - cy1_c, cx2_c - cx1_c, 3), dtype=np.uint8)
sub_src = source_map[cy1_c:cy2_c, cx1_c:cx2_c]
src_vis[sub_src == 0] = (0, 0, 180)    # frame0 → 빨간계열(BGR)
src_vis[sub_src == 1] = (0, 180, 0)    # frame1 → 초록
src_vis[sub_src == 2] = (180, 0, 0)    # frame2 → 파랑
cy_rel = crane_cy_c - cy1_c; cx_rel = crane_cx_c - cx1_c
if 0 <= cy_rel < src_vis.shape[0] and 0 <= cx_rel < src_vis.shape[1]:
    cv2.drawMarker(src_vis, (cx_rel, cy_rel), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
cv2.putText(src_vis, f'crane center src={src_name}',
            (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
_save(os.path.join(OUT_DIR, 'C7_crane_source_map.jpg'), src_vis)

# ═══════════════════════════════════════════════════════════════════════════════
# 요약 CSV
# ═══════════════════════════════════════════════════════════════════════════════
summary_csv = os.path.join(OUT_DIR, 'summary_v2.csv')
with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['section', 'metric', 'value', 'unit'])
    wr.writerow(['A3', 'n_bands_analyzed', len(band_centers), 'bands'])
    if len(band_lags) > 0:
        wr.writerow(['A3', 'lag_mean', round(float(band_lags.mean()), 2), 'px'])
        wr.writerow(['A3', 'lag_std',  round(float(band_lags.std()),  2), 'px'])
        wr.writerow(['A3', 'lag_min',  round(float(band_lags.min()),  2), 'px'])
        wr.writerow(['A3', 'lag_max',  round(float(band_lags.max()),  2), 'px'])
    for row in ckpt_rows:
        wr.writerow(['A3_ckpt', f"pair{row[0]}_ckpt{row[1]}_canvas_y", row[6], 'px'])
        wr.writerow(['A3_ckpt', f"pair{row[0]}_ckpt{row[1]}_reproj_err", row[7], 'px'])
    wr.writerow(['C7', 'crane_canvas_x', crane_cx_c, 'px'])
    wr.writerow(['C7', 'crane_canvas_y', crane_cy_c, 'px'])
    wr.writerow(['C7', 'crane_source_map', src_name, ''])
print(f"\n요약 저장: {summary_csv}")

print("\n완료. 저장된 파일:")
for fn in sorted(os.listdir(OUT_DIR)):
    print(f"  results/diag_artifacts_v2/{fn}")
