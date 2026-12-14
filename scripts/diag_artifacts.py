"""
diag_artifacts.py — 최종 파노라마 artifact 진단 (보고서용, 재현 가능)
결과: results/diag_artifacts/

재현 조건: 최종 파노라마 (pano_set1_final.jpg / E8 pano_middle.jpg) 와 완전히 동일
  SIFT   : rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, subpixel=T
  ratio  : 0.75,  RANSAC : n_iter=500, tau=3.0, seed=0, normalize=T, refit=T
  warp   : inverse bilinear,  blend : band_width=50,  ref : frame1 (middle)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2
import csv

from src.pano.sift_desc  import sift
from src.pano.match      import ratio_test_match
from src.pano.homography import ransac, reproj_error
from src.pano.chain      import chain_to_reference
from src.pano.warp       import inverse_warp, canvas_shape
from src.pano.blend      import alpha_blend, compute_alpha_map

# ── 경로 ─────────────────────────────────────────────────────────────────────
ROOT     = os.path.join(os.path.dirname(__file__), '..')
FRAME_DIR = os.path.join(ROOT, 'data', 'frames', 'set1_take4')
FRAME0   = os.path.join(FRAME_DIR, 'frame_000.jpg')
FRAME1   = os.path.join(FRAME_DIR, 'frame_001.jpg')
FRAME2   = os.path.join(FRAME_DIR, 'frame_002.jpg')
OUT_DIR  = os.path.join(ROOT, 'results', 'diag_artifacts')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 최종 파노라마와 동일한 파라미터 ───────────────────────────────────────────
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

# ── 프레임 좌표계 ROI  (x1,y1,x2,y2) ─────────────────────────────────────────
# pair 0-1 : src = frame0
ROI_SCULPT_F0 = (600, 150, 1280, 680)   # 조각 (기둥이 보이는 오른쪽 절반)
ROI_BGND_F0   = (  0,  50,  500, 480)   # 배경 (벽·건물 왼쪽)
ROI_CRANE_F0  = (480, 100,  730, 390)   # 크레인 (배경 왼쪽 상단)
# pair 1-2 : src = frame1
ROI_SCULPT_F1 = ( 50, 100, 1100, 650)   # 조각 (프레임 대부분)
ROI_BGND_F1   = (760, 100, 1280, 500)   # 유리 건물 (오른쪽)
ROI_CRANE_F1  = (  0,  50,  200, 360)   # 크레인 (왼쪽 가장자리)

# ── 헬퍼 ─────────────────────────────────────────────────────────────────────
def _in_roi(xy, roi):
    """xy (N,2) 중 roi(x1,y1,x2,y2) 안에 있는 bool 마스크."""
    x1, y1, x2, y2 = roi
    return (xy[:,0] >= x1) & (xy[:,0] < x2) & (xy[:,1] >= y1) & (xy[:,1] < y2)

def _proj(H, pts):
    """pts (N,2) → H 적용 후 비동차 (N,2)."""
    h = np.c_[pts, np.ones(len(pts))] @ H.T
    return h[:,:2] / h[:,2:3]

def _save(path, img):
    cv2.imwrite(path, img)
    print(f"  저장: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 : 최종 파노라마와 동일한 H 재계산
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: SIFT + RANSAC (최종 파노라마 동일 조건)")
print("=" * 60)

frames_bgr  = [cv2.imread(p) for p in (FRAME0, FRAME1, FRAME2)]
frames_gray = [cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in frames_bgr]
H_fw, W_fw = frames_bgr[0].shape[:2]

kps   = [sift(g, **SIFT_FLAGS) for g in frames_gray]
pairs = [(0,1), (1,2)]

H_pairs   = []
all_matches  = []   # (src_pts, dst_pts, inliers) per pair
for (ia, ib) in pairs:
    xy_a, d_a = kps[ia];  xy_b, d_b = kps[ib]
    m = ratio_test_match(d_a, d_b, RATIO)
    src = xy_a[m[:,0]];  dst = xy_b[m[:,1]]
    H, inl = ransac(src, dst, n_iter=RANSAC_ITER, tau=RANSAC_TAU,
                    seed=SEED + ia, normalize=True, refit=True)
    H_pairs.append(H)
    all_matches.append((src, dst, inl, m))
    print(f"  pair {ia}-{ib}: {len(m)} matches, {int(inl.sum())} inliers")

# H chain (ref=frame1)
chain   = chain_to_reference(H_pairs, ref_idx=REF_IDX)
src_hw  = frames_bgr[0].shape[:2]
out_shape, (tx, ty) = canvas_shape(chain, src_hw)
T_off   = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float64)
chain_c = [T_off @ C for C in chain]

print(f"  캔버스 {out_shape[1]}x{out_shape[0]},  offset tx={tx:.1f} ty={ty:.1f}")

# 각 프레임 단독 warp (blend 없음)
warps, masks = [], []
for bgr, Hc in zip(frames_bgr, chain_c):
    w, m = inverse_warp(bgr, Hc, out_shape, mode='bilinear')
    warps.append(w); masks.append(m)

# ═══════════════════════════════════════════════════════════════════════════════
# A1 : 출처 맵 (어느 프레임에서 왔는지)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nA1: 출처 맵 생성...")

# 알파 맵 계산 (blend와 동일 로직)
# 순차 합성: (warp0+warp1) → result01, then (result01 + warp2)
mask01 = masks[0] | masks[1]
alpha01 = compute_alpha_map(masks[0], masks[1], BLEND_BAND)   # frame0 alpha

# result01 mask와 warp2 사이 알파
alpha12 = compute_alpha_map(mask01, masks[2], BLEND_BAND)      # result01 alpha

# 각 출력 픽셀의 프레임 기여도 (0-1 범위)
# contrib[k] = 최종 출력에서 frame k 의 기여 비율
contrib = np.zeros((*out_shape, 3), dtype=np.float32)  # R=frame0 G=frame1 B=frame2
ov01 = masks[0] & masks[1]
only0 = masks[0] & ~masks[1]
only1 = masks[1] & ~masks[0]

contrib[only0, 0] = 1.0
contrib[only1, 1] = 1.0
contrib[ov01,  0] = alpha01[ov01]
contrib[ov01,  1] = 1.0 - alpha01[ov01]

# stage2: (result01 mask) vs warp2
mask_12_ov = mask01 & masks[2]
only2  = masks[2] & ~mask01
contrib[only2, 2] = 1.0
# blend zone: stage1 result * alpha12  +  frame2 * (1-alpha12)
c_stage1 = contrib[mask_12_ov].copy()
a12_v    = alpha12[mask_12_ov, None]
contrib[mask_12_ov] = c_stage1 * a12_v + np.array([0,0,1], dtype=np.float32) * (1 - a12_v)

# 시각화: RGB = (frame0 기여 → 파랑, frame1 → 초록, frame2 → 빨강)
source_vis = np.zeros((*out_shape, 3), dtype=np.uint8)
any_mask = masks[0] | masks[1] | masks[2]
source_vis[any_mask, 0] = (contrib[any_mask, 2] * 200).astype(np.uint8)   # B = frame2
source_vis[any_mask, 1] = (contrib[any_mask, 1] * 200).astype(np.uint8)   # G = frame1
source_vis[any_mask, 2] = (contrib[any_mask, 0] * 200).astype(np.uint8)   # R = frame0

# 범례
for col, label, cx in [(( 0, 0,180),'frame0',20),((0,180,0),'frame1',140),((180,0,0),'frame2',260)]:
    cv2.rectangle(source_vis, (cx, source_vis.shape[0]-35), (cx+100, source_vis.shape[0]-10), col, -1)
    cv2.putText(source_vis, label, (cx+5, source_vis.shape[0]-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
_save(os.path.join(OUT_DIR, 'A1_source_map.jpg'), source_vis)

# ═══════════════════════════════════════════════════════════════════════════════
# A2 : 조각 overlap 구역 — 두 warp 단독 crop 나란히
# ═══════════════════════════════════════════════════════════════════════════════
print("\nA2: 조각 overlap crop 비교...")

# frame0-frame1 overlap에서 조각 y-범위 추정
# frame1은 reference → canvas에서 ty~ty+H_fw 행에 위치
sculpt_y_lo = int(ty + 120)
sculpt_y_hi = int(ty + 680)
sculpt_y_lo = max(0, sculpt_y_lo); sculpt_y_hi = min(out_shape[0], sculpt_y_hi)

overlap_01 = masks[0] & masks[1]
ov01_cols  = np.where(overlap_01[sculpt_y_lo:sculpt_y_hi].any(axis=0))[0]
if len(ov01_cols) > 0:
    cx_lo = int(ov01_cols[0])
    cx_hi = int(ov01_cols[-1])
    # 조각 기둥 끝(tip) 높이 — 파노라마 상단 근처
    tip_y_lo = int(ty + 30)
    tip_y_hi = int(ty + 300)
    tip_y_lo = max(0, tip_y_lo); tip_y_hi = min(out_shape[0], tip_y_hi)

    crop0 = warps[0][tip_y_lo:tip_y_hi, cx_lo:cx_hi].copy()
    crop1 = warps[1][tip_y_lo:tip_y_hi, cx_lo:cx_hi].copy()

    # 세로선으로 구분, 레이블
    sep = np.full((crop0.shape[0], 4, 3), 60, dtype=np.uint8)
    comp = np.hstack([crop0, sep, crop1])
    cv2.putText(comp, 'frame0 warp (no blend)', (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,220,255), 2)
    cv2.putText(comp, 'frame1 warp (no blend)',
                (crop0.shape[1] + 8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,255,100), 2)
    _save(os.path.join(OUT_DIR, 'A2_pillar_tip_crop.jpg'), comp)

    # 같은 범위에서 blended 결과도 함께
    pano_full = alpha_blend(warps[0], masks[0], warps[1], masks[1], band_width=BLEND_BAND)
    pano_full = alpha_blend(pano_full, masks[0]|masks[1], warps[2], masks[2], band_width=BLEND_BAND)
    crop_blend = pano_full[tip_y_lo:tip_y_hi, cx_lo:cx_hi].copy()
    cv2.putText(crop_blend, 'blended (band=50)', (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,100), 2)
    comp3 = np.hstack([crop0, sep, crop1, sep, crop_blend])
    _save(os.path.join(OUT_DIR, 'A2_pillar_tip_3way.jpg'), comp3)
    print(f"  overlap 01 col range: [{cx_lo}, {cx_hi}]  tip row range: [{tip_y_lo}, {tip_y_hi}]")
else:
    print("  [경고] frame0-frame1 overlap 없음")
    cx_lo = cx_hi = 0

# ═══════════════════════════════════════════════════════════════════════════════
# A3 : Cross-correlation → 기둥 x 위치 차이 + 인접 기둥 간격
# ═══════════════════════════════════════════════════════════════════════════════
print("\nA3: 기둥 위치 차이 (cross-correlation) + 인접 기둥 간격...")

# 기둥 몸통(구 형태 하단) 높이 — frame1 좌표계로 y:430~620
body_y_lo = int(ty + 430); body_y_hi = int(ty + 630)
body_y_lo = max(0, body_y_lo); body_y_hi = min(out_shape[0], body_y_hi)

if cx_hi > cx_lo + 10 and body_y_hi > body_y_lo:
    # 1D 신호: 각 프레임 warp 의 해당 y 범위를 세로 평균
    gray0 = cv2.cvtColor(warps[0], cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray1 = cv2.cvtColor(warps[1], cv2.COLOR_BGR2GRAY).astype(np.float64)

    # overlap 가로 범위를 약간 넓혀서 사용
    x_lo_cc = max(0, cx_lo - 50)
    x_hi_cc = min(out_shape[1], cx_hi + 50)

    sig0 = gray0[body_y_lo:body_y_hi, x_lo_cc:x_hi_cc]
    sig1 = gray1[body_y_lo:body_y_hi, x_lo_cc:x_hi_cc]
    m0   = masks[0][body_y_lo:body_y_hi, x_lo_cc:x_hi_cc].astype(np.float64)
    m1   = masks[1][body_y_lo:body_y_hi, x_lo_cc:x_hi_cc].astype(np.float64)

    # valid rows: 두 프레임 모두 valid
    valid_rows = (m0.sum(axis=1) > 10) & (m1.sum(axis=1) > 10)
    if valid_rows.sum() > 0:
        s0 = (sig0 * m0)[valid_rows].mean(axis=0)
        s1 = (sig1 * m1)[valid_rows].mean(axis=0)
        # 평균 제거 후 정규화
        s0 -= s0.mean(); s1 -= s1.mean()
        norm0 = np.linalg.norm(s0); norm1 = np.linalg.norm(s1)
        if norm0 > 0 and norm1 > 0:
            s0 /= norm0; s1 /= norm1
        # FFT 기반 cross-correlation
        n_cc = len(s0)
        cc   = np.real(np.fft.ifft(np.fft.fft(s0) * np.conj(np.fft.fft(s1))))
        lags = np.arange(n_cc)
        lags[lags > n_cc // 2] -= n_cc
        peak_lag = int(lags[np.argmax(cc)])
        pillar_shift_px = abs(peak_lag)
        print(f"  cross-correlation peak lag = {peak_lag} px  |shift| = {pillar_shift_px} px")

        # 인접 기둥 간격: warp1 (reference) 의 autocorrelation 주기
        # 기둥이 선명히 보이는 y: frame1 기준 400-630
        pil_y_lo = int(ty + 400); pil_y_hi = int(ty + 630)
        pil_y_lo = max(0, pil_y_lo); pil_y_hi = min(out_shape[0], pil_y_hi)
        # 조각 전체 x 범위: frame1 ROI → canvas
        sculpt_roi_pts = np.array([[ROI_SCULPT_F1[0], ROI_SCULPT_F1[1]],
                                   [ROI_SCULPT_F1[2], ROI_SCULPT_F1[3]]], dtype=np.float64)
        sculpt_pano_pts = _proj(chain_c[1], sculpt_roi_pts)
        px_lo_s = max(0, int(sculpt_pano_pts[:,0].min()))
        px_hi_s = min(out_shape[1], int(sculpt_pano_pts[:,0].max()))

        sig_ac = gray1[pil_y_lo:pil_y_hi, px_lo_s:px_hi_s]
        m_ac   = masks[1][pil_y_lo:pil_y_hi, px_lo_s:px_hi_s].astype(np.float64)
        valid_ac = m_ac.sum(axis=1) > 20
        if valid_ac.sum() > 0:
            s_ac = (sig_ac * m_ac)[valid_ac].mean(axis=0)
            s_ac -= s_ac.mean()
            n_ac = len(s_ac)
            if n_ac > 10 and np.linalg.norm(s_ac) > 0:
                s_ac /= np.linalg.norm(s_ac)
                ac   = np.real(np.fft.ifft(np.fft.fft(s_ac) * np.conj(np.fft.fft(s_ac))))
                # lag 1 이상에서 첫 번째 피크 (기둥 간격)
                ac_pos = ac[1: n_ac // 2]
                # 주변보다 큰 로컬 최대값 탐색
                peaks = []
                for i in range(1, len(ac_pos)-1):
                    if ac_pos[i] > ac_pos[i-1] and ac_pos[i] > ac_pos[i+1] and ac_pos[i] > 0.05:
                        peaks.append((i+1, ac_pos[i]))
                if peaks:
                    inter_pillar_px = peaks[0][0]
                    print(f"  autocorrelation 첫 피크 lag = {inter_pillar_px} px  (인접 기둥 간격 추정)")
                    print(f"  shift / inter-pillar spacing = {pillar_shift_px}/{inter_pillar_px} = {pillar_shift_px/inter_pillar_px:.2f} 기둥 폭")
                else:
                    inter_pillar_px = -1
                    print("  autocorrelation 피크 없음 (기둥 패턴 불분명)")
            else:
                inter_pillar_px = -1
        else:
            inter_pillar_px = -1
    else:
        pillar_shift_px = -1; inter_pillar_px = -1
        print("  [경고] valid row 없음")
else:
    pillar_shift_px = -1; inter_pillar_px = -1

# ═══════════════════════════════════════════════════════════════════════════════
# B4 : 조각 / 배경 영역별 residual 분석
# ═══════════════════════════════════════════════════════════════════════════════
print("\nB4: 영역별 residual 분석...")

rows_b4 = []
pair_labels = ['0-1', '1-2']
rois_sculpt = [ROI_SCULPT_F0, ROI_SCULPT_F1]
rois_bgnd   = [ROI_BGND_F0,   ROI_BGND_F1]

for pi, (src_pts, dst_pts, inliers, m) in enumerate(all_matches):
    H = H_pairs[pi]
    # 모든 매칭 residual (inlier 여부 무관)
    errs_all = reproj_error(H, src_pts, dst_pts)

    for roi_sculpt, roi_bgnd, region_name, roi_arr in [
        (rois_sculpt[pi], rois_bgnd[pi], 'sculpture', rois_sculpt[pi]),
        (rois_bgnd[pi],   rois_bgnd[pi], 'background', rois_bgnd[pi]),
    ]:
        mask_region = _in_roi(src_pts, roi_arr)
        errs_r  = errs_all[mask_region]
        inl_r   = inliers[mask_region]
        n_total = int(mask_region.sum())
        n_inl   = int(inl_r.sum())
        if n_total == 0:
            rows_b4.append([pair_labels[pi], region_name, 0, 0, 'N/A', 'N/A', 'N/A', 'N/A'])
            continue
        mean_all = float(errs_r.mean())
        med_all  = float(np.median(errs_r))
        mean_inl = float(errs_r[inl_r].mean()) if n_inl > 0 else float('nan')
        med_inl  = float(np.median(errs_r[inl_r])) if n_inl > 0 else float('nan')
        rows_b4.append([pair_labels[pi], region_name, n_total, n_inl,
                        f'{mean_all:.2f}', f'{med_all:.2f}',
                        f'{mean_inl:.2f}' if n_inl>0 else 'N/A',
                        f'{med_inl:.2f}'  if n_inl>0 else 'N/A'])
        print(f"  pair {pair_labels[pi]} | {region_name:12s} | "
              f"n={n_total:3d} inl={n_inl:3d} | "
              f"all mean={mean_all:6.2f}px med={med_all:6.2f}px | "
              f"inlier mean={mean_inl if n_inl>0 else float('nan'):6.2f}px")

csv_b4 = os.path.join(OUT_DIR, 'B4_residual_by_region.csv')
with open(csv_b4, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['pair','region','n_matches','n_inliers',
                 'mean_all_px','median_all_px','mean_inlier_px','median_inlier_px'])
    for row in rows_b4:
        wr.writerow(row)
print(f"  저장: {csv_b4}")

# ═══════════════════════════════════════════════════════════════════════════════
# B5 : 조각 영역 inlier 매칭 시각화 (확대)
# ═══════════════════════════════════════════════════════════════════════════════
print("\nB5: 조각 영역 inlier 매칭 시각화...")

pair_rois  = [ROI_SCULPT_F0, ROI_SCULPT_F1]
pair_frames = [(0, 1), (1, 2)]

for pi, ((ia, ib), roi_s) in enumerate(zip(pair_frames, pair_rois)):
    src_pts, dst_pts, inliers, m = all_matches[pi]
    # 조각 ROI AND inlier
    mask_sculpt_inl = _in_roi(src_pts, roi_s) & inliers
    if mask_sculpt_inl.sum() == 0:
        print(f"  pair {ia}-{ib}: 조각 inlier 없음 — 건너뜀")
        continue

    src_s = src_pts[mask_sculpt_inl]
    dst_s = dst_pts[mask_sculpt_inl]

    # side-by-side: frame_a 왼쪽, frame_b 오른쪽
    h_f, w_f = frames_bgr[ia].shape[:2]
    canvas_m = np.hstack([frames_bgr[ia].copy(), frames_bgr[ib].copy()])

    # 조각 ROI 의 x범위로 crop (여유 50px)
    x1, y1, x2, y2 = roi_s
    crop_x1 = max(0, x1 - 50); crop_x2 = min(w_f, x2 + 50)
    crop_y1 = max(0, y1 - 50); crop_y2 = min(h_f, y2 + 50)

    # 선 그리기 (전체 사이드-바이-사이드에)
    rng = np.random.default_rng(42)
    for s, d in zip(src_s, dst_s):
        col = tuple(int(c) for c in rng.integers(80, 230, 3))
        pt_a = (int(round(s[0])), int(round(s[1])))
        pt_b = (int(round(d[0])) + w_f, int(round(d[1])))
        cv2.line(canvas_m, pt_a, pt_b, col, 1, cv2.LINE_AA)
        cv2.circle(canvas_m, pt_a, 3, col, -1)
        cv2.circle(canvas_m, pt_b, 3, col, -1)

    # ROI 박스 표시
    cv2.rectangle(canvas_m,
                  (crop_x1, crop_y1), (crop_x2, crop_y2), (0, 255, 255), 2)
    cv2.rectangle(canvas_m,
                  (crop_x1 + w_f, crop_y1), (crop_x2 + w_f, crop_y2), (0, 255, 255), 2)

    # 전체 저장
    cv2.putText(canvas_m, f'pair {ia}-{ib}  sculpture inliers n={int(mask_sculpt_inl.sum())}',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    _save(os.path.join(OUT_DIR, f'B5_sculpt_matches_{ia}-{ib}_full.jpg'), canvas_m)

    # 조각 ROI crop (확대)
    crop_a = frames_bgr[ia][crop_y1:crop_y2, crop_x1:crop_x2].copy()
    crop_b = frames_bgr[ib][crop_y1:crop_y2, crop_x1:crop_x2].copy()
    sep = np.full((crop_a.shape[0], 3, 3), 60, dtype=np.uint8)
    comp_crop = np.hstack([crop_a, sep, crop_b])

    # crop 내 선 (좌표 변환)
    rng2 = np.random.default_rng(42)
    for s, d in zip(src_s, dst_s):
        col = tuple(int(c) for c in rng2.integers(80, 230, 3))
        sx  = int(round(s[0])) - crop_x1
        sy  = int(round(s[1])) - crop_y1
        dx  = int(round(d[0])) - crop_x1 + (crop_a.shape[1] + 3)
        dy  = int(round(d[1])) - crop_y1
        if 0 <= sx < crop_a.shape[1] and 0 <= sy < crop_a.shape[0]:
            cv2.line(comp_crop, (sx, sy), (dx, dy), col, 1, cv2.LINE_AA)
            cv2.circle(comp_crop, (sx, sy), 3, col, -1)
        if 0 <= dx - (crop_a.shape[1]+3) < crop_b.shape[1] and 0 <= dy < crop_b.shape[0]:
            cv2.circle(comp_crop, (dx, dy), 3, col, -1)

    cv2.putText(comp_crop, f'pair {ia}-{ib}  frame{ia}(left) / frame{ib}(right)',
                (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
    _save(os.path.join(OUT_DIR, f'B5_sculpt_matches_{ia}-{ib}_crop.jpg'), comp_crop)

# ═══════════════════════════════════════════════════════════════════════════════
# C6 : 크레인 crop — warp0 vs warp1 나란히
# ═══════════════════════════════════════════════════════════════════════════════
print("\nC6: 크레인 crop 비교...")

# 크레인 ROI → canvas 좌표로 변환
crane_pts0 = np.array([[ROI_CRANE_F0[0], ROI_CRANE_F0[1]],
                        [ROI_CRANE_F0[2], ROI_CRANE_F0[3]]], dtype=np.float64)
crane_pano0 = _proj(chain_c[0], crane_pts0)
crane_pts1  = np.array([[ROI_CRANE_F1[0], ROI_CRANE_F1[1]],
                         [ROI_CRANE_F1[2], ROI_CRANE_F1[3]]], dtype=np.float64)
crane_pano1 = _proj(chain_c[1], crane_pts1)

# 두 프레임의 크레인 영역을 포괄하는 canvas 범위
cx1 = max(0, int(min(crane_pano0[:,0].min(), crane_pano1[:,0].min())) - 30)
cx2 = min(out_shape[1], int(max(crane_pano0[:,0].max(), crane_pano1[:,0].max())) + 30)
cy1 = max(0, int(min(crane_pano0[:,1].min(), crane_pano1[:,1].min())) - 20)
cy2 = min(out_shape[0], int(max(crane_pano0[:,1].max(), crane_pano1[:,1].max())) + 20)

crane_crop0 = warps[0][cy1:cy2, cx1:cx2].copy()
crane_crop1 = warps[1][cy1:cy2, cx1:cx2].copy()

sep = np.full((crane_crop0.shape[0], 4, 3), 60, dtype=np.uint8)
crane_comp = np.hstack([crane_crop0, sep, crane_crop1])
cv2.putText(crane_comp, 'frame0 warp', (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,220,255), 2)
cv2.putText(crane_comp, 'frame1 warp',
            (crane_crop0.shape[1] + 8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,255,100), 2)
_save(os.path.join(OUT_DIR, 'C6_crane_crop.jpg'), crane_comp)
print(f"  크레인 canvas 범위: x[{cx1},{cx2}] y[{cy1},{cy2}]")

# ═══════════════════════════════════════════════════════════════════════════════
# C7 : 크레인 jib 각도 + 건물 모서리 위치 차이
# ═══════════════════════════════════════════════════════════════════════════════
print("\nC7: 크레인 jib 각도 + 건물 모서리 위치 차이...")

def _fit_jib_angle(crop_bgr, top_frac=0.35):
    """크레인 jib 각도: 상단 top_frac 범위에서 가장 강한 edge 행의 x-위치로 선형 피팅."""
    gray  = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w  = gray.shape
    top_h = max(2, int(h * top_frac))
    region = gray[:top_h]
    # x 방향 그라디언트 절댓값 합 → 각 행에서 가장 강한 edge x
    gx = np.abs(np.diff(region.astype(np.float64), axis=1))
    best_x = gx.argmax(axis=1).astype(np.float64)
    rows   = np.arange(top_h, dtype=np.float64)
    # polyfit (1차) → 기울기
    if len(rows) >= 2:
        slope, intercept = np.polyfit(rows, best_x, 1)
        angle_deg = float(np.degrees(np.arctan(slope)))
    else:
        angle_deg = float('nan')
    return angle_deg, best_x, rows

angle0, bx0, ry0 = _fit_jib_angle(crane_crop0)
angle1, bx1, ry1 = _fit_jib_angle(crane_crop1)
print(f"  크레인 jib 각도: frame0={angle0:.2f}deg  frame1={angle1:.2f}deg  차이={abs(angle0-angle1):.2f}deg")

# 건물 모서리 위치 차이 (유리 건물 좌측 세로 모서리)
# frame1 ROI_BGND_F1 의 왼쪽 경계 → canvas 좌표
bld_pt_f1 = np.array([[ROI_BGND_F1[0], (ROI_BGND_F1[1]+ROI_BGND_F1[3])//2]], dtype=np.float64)
bld_pt_f2_in_f1 = _proj(chain_c[1], bld_pt_f1)
bld_pt_in_warp2 = _proj(chain_c[2], bld_pt_f1)
# 건물 모서리 x 위치를 warp1(ref)와 warp2 단독에서 비교
# frame2 의 ROI_BGND 왼쪽 경계 → canvas
bld_pt_f2 = np.array([[ROI_BGND_F1[0], (ROI_BGND_F1[1]+ROI_BGND_F1[3])//2]], dtype=np.float64)
bld_canvas_1 = _proj(chain_c[1], bld_pt_f2)
bld_canvas_2 = _proj(chain_c[2], bld_pt_f2)
bld_offset_x = float(abs(bld_canvas_1[0,0] - bld_canvas_2[0,0]))
bld_offset_y = float(abs(bld_canvas_1[0,1] - bld_canvas_2[0,1]))
print(f"  건물 기준점 warp1 vs warp2 위치 차이: dx={bld_offset_x:.2f}px dy={bld_offset_y:.2f}px")

# 크레인 angle 시각화
crane_vis0 = crane_crop0.copy(); crane_vis1 = crane_crop1.copy()
top_h = max(2, int(crane_crop0.shape[0] * 0.35))
for i, bx in enumerate(bx0[:top_h]):
    cv2.circle(crane_vis0, (int(round(bx)), i), 2, (0,0,255), -1)
for i, bx in enumerate(bx1[:top_h]):
    cv2.circle(crane_vis1, (int(round(bx)), i), 2, (0,255,0), -1)
cv2.putText(crane_vis0, f'{angle0:.1f}deg', (5, top_h+20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 2)
cv2.putText(crane_vis1, f'{angle1:.1f}deg', (5, top_h+20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)
sep2 = np.full((crane_vis0.shape[0], 4, 3), 60, dtype=np.uint8)
crane_ang = np.hstack([crane_vis0, sep2, crane_vis1])
cv2.putText(crane_ang, 'frame0 jib edge', (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100,220,255), 2)
cv2.putText(crane_ang, 'frame1 jib edge',
            (crane_vis0.shape[1]+8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100,255,100), 2)
_save(os.path.join(OUT_DIR, 'C7_crane_jib_angle.jpg'), crane_ang)

# ═══════════════════════════════════════════════════════════════════════════════
# 요약 CSV
# ═══════════════════════════════════════════════════════════════════════════════
summary_csv = os.path.join(OUT_DIR, 'summary.csv')
with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['section','metric','value','unit'])
    wr.writerow(['A3','pillar_shift_cross_corr', pillar_shift_px, 'px'])
    wr.writerow(['A3','inter_pillar_spacing_autocorr', inter_pillar_px, 'px'])
    if inter_pillar_px > 0:
        wr.writerow(['A3','shift_in_pillar_widths',
                     round(pillar_shift_px/inter_pillar_px, 3), 'pillar_widths'])
    wr.writerow(['C7','crane_jib_angle_frame0', round(angle0,2), 'deg'])
    wr.writerow(['C7','crane_jib_angle_frame1', round(angle1,2), 'deg'])
    wr.writerow(['C7','crane_jib_angle_diff', round(abs(angle0-angle1),2), 'deg'])
    wr.writerow(['C7','building_corner_dx', round(bld_offset_x,2), 'px'])
    wr.writerow(['C7','building_corner_dy', round(bld_offset_y,2), 'px'])
print(f"\n요약 저장: {summary_csv}")

print("\n완료. 저장된 파일:")
for f in sorted(os.listdir(OUT_DIR)):
    print(f"  results/diag_artifacts/{f}")
