# experiments/diag_dense_ckpt.py
# 0-1 dense 체크포인트 품질 분석:
#   (1) 10점 전체 / 4·6·8 제외 7점 DLT 비교
#   (2) 잔차 벡터(dx,dy) 시각화 — 시차 패턴 여부 판단
import json, os, sys
import numpy as np
import cv2

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.pano.homography import dlt, reproj_error

FRAME0    = os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_000.jpg')
FRAME1    = os.path.join(ROOT, 'data', 'frames', 'set1_take4', 'frame_001.jpg')
DENSE_PATH = os.path.join(ROOT, 'data', 'checkpoints_dense.json')
OUT_DIR   = os.path.join(ROOT, 'results', 'debug')
os.makedirs(OUT_DIR, exist_ok=True)

# ── 데이터 로드 ───────────────────────────────────────────────────────────────
with open(DENSE_PATH, 'r') as f:
    ckpt = json.load(f)
corr = np.array(ckpt['0-1'], dtype=np.float64)   # (10, 4)
src  = corr[:, :2]   # frame0 (x,y)
dst  = corr[:, 2:]   # frame1 (x',y')
N    = len(src)

gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
gray1 = cv2.imread(FRAME1, cv2.IMREAD_GRAYSCALE)
h0, w0 = gray0.shape
h1, w1 = gray1.shape

# ── 헬퍼 ─────────────────────────────────────────────────────────────────────
def apply_H(H, xy):
    h = np.c_[xy, np.ones(len(xy))] @ H.T
    return h[:, :2] / h[:, 2:3]

def loo_errors(src, dst):
    n = len(src)
    errs = np.zeros(n)
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        H_loo = dlt(src[idx], dst[idx])
        proj  = apply_H(H_loo, src[[i]])[0]
        errs[i] = np.linalg.norm(proj - dst[i])
    return errs

def residuals(H, src, dst):
    """각 점의 잔차 벡터: proj(src) - dst  (frame1 좌표계)"""
    proj = apply_H(H, src)
    return proj - dst   # (N,2)

# ── [A] 10점 전체 DLT ────────────────────────────────────────────────────────
H10   = dlt(src, dst)
err10 = reproj_error(H10, src, dst)
loo10 = loo_errors(src, dst)
res10 = residuals(H10, src, dst)   # (10,2)

print("=" * 62)
print("[A] 10점 전체 DLT")
print("=" * 62)
print(f"{'#':>2}  {'src(x,y)':>18}  {'reproj':>8}  {'LOO':>8}  "
      f"{'res_dx':>8}  {'res_dy':>8}")
for i in range(N):
    flag = ""
    if loo10[i] > 15:  flag = "  << 대형 이상치"
    elif loo10[i] > 8: flag = "  << 주의"
    elif loo10[i] > 4: flag = "  < 보통"
    print(f"{i+1:>2}  ({src[i,0]:6.1f},{src[i,1]:6.1f})  "
          f"{err10[i]:>8.2f}px  {loo10[i]:>8.2f}px  "
          f"{res10[i,0]:>+8.2f}  {res10[i,1]:>+8.2f}{flag}")
print(f"    reproj: 평균={err10.mean():.2f}px 최대={err10.max():.2f}px")
print(f"    LOO:    평균={loo10.mean():.2f}px 최대={loo10.max():.2f}px")

# ── [B] 4·6·8 제외 7점 DLT ───────────────────────────────────────────────────
# 사용자 1-based → 0-based: 4→3, 6→5, 8→7
drop  = {3, 5, 7}
keep7 = [i for i in range(N) if i not in drop]
src7, dst7 = src[keep7], dst[keep7]

H7    = dlt(src7, dst7)
err7  = reproj_error(H7, src7, dst7)
loo7  = loo_errors(src7, dst7)

# dropped 점들을 H7로 예측
err_drop = {}
for i in drop:
    proj  = apply_H(H7, src[[i]])[0]
    err_drop[i] = np.linalg.norm(proj - dst[i])

print("\n" + "=" * 62)
print("[B] 4·6·8 제외 7점 DLT")
print("=" * 62)
print(f"{'#':>2}  {'src(x,y)':>18}  {'reproj':>8}  {'LOO':>8}")
for idx, i in enumerate(keep7):
    print(f"{i+1:>2}  ({src[i,0]:6.1f},{src[i,1]:6.1f})  "
          f"{err7[idx]:>8.2f}px  {loo7[idx]:>8.2f}px")
print(f"    reproj: 평균={err7.mean():.2f}px 최대={err7.max():.2f}px")
print(f"    LOO:    평균={loo7.mean():.2f}px 최대={loo7.max():.2f}px")

print("\n  제외된 점들을 H7로 예측한 오차:")
for i in sorted(drop):
    print(f"  점{i+1}: {err_drop[i]:.2f}px  "
          f"src=({src[i,0]:.1f},{src[i,1]:.1f})  dst=({dst[i,0]:.1f},{dst[i,1]:.1f})")

# ── [C] 잔차 벡터 시각화 ─────────────────────────────────────────────────────
# frame0 위에 각 점의 위치 + 잔차 화살표 (잔차 = H10·src - dst, frame1계)
# 직관적으로 비교하려고 frame0·frame1을 나란히 붙임

SCALE  = 8.0    # 화살표 과장 배율
canvas = np.zeros((max(h0,h1), w0+w1, 3), dtype=np.uint8)
canvas[:h0, :w0] = cv2.cvtColor(gray0, cv2.COLOR_GRAY2BGR)
canvas[:h1, w0:] = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)

# 잔차 크기별 색: 작음=초록 중간=주황 큼=빨강
def residual_color(e):
    if e < 3:   return (0, 200, 0)
    if e < 8:   return (0, 160, 255)
    return (0, 0, 230)

for i in range(N):
    # frame0 쪽: 클릭한 src 점
    px0 = (int(src[i, 0]), int(src[i, 1]))
    # frame1 쪽: 클릭한 dst + 예측(proj) 점
    proj_i = apply_H(H10, src[[i]])[0]
    px1_dst  = (int(dst[i, 0]) + w0, int(dst[i, 1]))
    px1_proj = (int(proj_i[0]) + w0, int(proj_i[1]))

    mag  = np.linalg.norm(res10[i])
    col  = residual_color(mag)
    is_bad = (i in drop)

    # frame0 src 원
    if is_bad:
        cv2.drawMarker(canvas, px0, col, markerType=cv2.MARKER_TRIANGLE_UP,
                       markerSize=18, thickness=2)
    else:
        cv2.circle(canvas, px0, 9, col, 2)
    cv2.putText(canvas, str(i+1), (px0[0]+8, px0[1]-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    # frame1: dst(실선 원) + proj(점선 원) + 잔차 화살표
    cv2.drawMarker(canvas, px1_dst, col, markerType=cv2.MARKER_CROSS,
                   markerSize=16, thickness=2)
    cv2.drawMarker(canvas, px1_proj, col, markerType=cv2.MARKER_TILTED_CROSS,
                   markerSize=12, thickness=1)
    # 잔차 화살표: proj→dst (실제로 얼마나 떨어졌는지)
    arrow_end = (int(px1_proj[0] + res10[i, 0] * SCALE),
                 int(px1_proj[1] + res10[i, 1] * SCALE))
    cv2.arrowedLine(canvas, px1_proj, arrow_end, col, 2, tipLength=0.3)
    cv2.putText(canvas, str(i+1), (px1_dst[0]+8, px1_dst[1]-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    # frame0↔frame1 연결선
    cv2.line(canvas, px0, (int(dst[i,0])+w0, int(dst[i,1])), col, 1)

# 범례
cv2.putText(canvas, "녹=오차<3px 주=3-8px 적=8px+ | x=dst +x=proj 화살=잔차x8배 삼각=제외점",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220,220,220), 1)
cv2.putText(canvas, "FRAME 0 (src)", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
cv2.putText(canvas, "FRAME 1 (dst)", (w0+8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

out_path = os.path.join(OUT_DIR, 'dense_ckpt_residuals.jpg')
cv2.imwrite(out_path, canvas)

# ── [D] 잔차 텍스트 분석 ─────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("[D] 잔차 벡터 (H10·src - dst) & y좌표별 패턴")
print("=" * 62)
print(f"{'#':>2}  {'src_y':>6}  {'raw_dx':>8}  {'raw_dy':>8}  "
      f"{'res_dx':>8}  {'res_dy':>8}  {'|res|':>7}")
raw_dx = dst[:, 0] - src[:, 0]
raw_dy = dst[:, 1] - src[:, 1]
print(f"    raw 평균:  dx={raw_dx.mean():+.1f}px  dy={raw_dy.mean():+.1f}px")
for i in range(N):
    bad = " <<" if i in drop else ""
    print(f"{i+1:>2}  {src[i,1]:>6.1f}  "
          f"{raw_dx[i]:>+8.1f}  {raw_dy[i]:>+8.1f}  "
          f"{res10[i,0]:>+8.2f}  {res10[i,1]:>+8.2f}  "
          f"{np.linalg.norm(res10[i]):>7.2f}px{bad}")

# y좌표(높이) 구역별 평균 잔차
zones = [(0, 240, "상단"), (240, 480, "중단"), (480, 720, "하단")]
print("\n  y좌표 구역별 평균 잔차:")
for y0, y1, label in zones:
    mask = (src[:, 1] >= y0) & (src[:, 1] < y1)
    if mask.sum() == 0:
        continue
    mean_res = res10[mask].mean(axis=0)
    print(f"  {label}(y={y0}~{y1}): n={mask.sum()}  "
          f"avg_res_dx={mean_res[0]:+.2f}  avg_res_dy={mean_res[1]:+.2f}")

print(f"\n잔차 그림: {out_path}")
print("확인 포인트: 같은 구역의 잔차가 같은 방향이면 시차, 무작위면 클릭 실수")


# ── [E] 두 쌍 모두 — LOO+분산 기반 최적 5점 선택 → checkpoints.json 갱신 ───────

def select_best5(src_all, dst_all, pair_key, frame_shape=(720, 1280)):
    """
    LOO 오차 + 공간 분산을 조합해 10점 중 최적 5점을 선택.
    기준:
      1) LOO 오차가 작을수록 좋음 (신뢰도)
      2) src 좌표의 공간 분산이 클수록 좋음 (외삽 편향 방지)
         → 선택된 5점의 bounding box 면적 최대화

    탐색: C(10,5)=252가지 모두 평가 → 종합 점수 최소 조합 선택.
    종합 점수 = LOO_max + LOO_mean * 2 - bbox_area_normalized * 50
    """
    from itertools import combinations
    n = len(src_all)
    h_frame, w_frame = frame_shape
    area_norm = w_frame * h_frame  # 정규화용

    best_score = np.inf
    best_idx   = None

    for idx in combinations(range(n), 5):
        idx = list(idx)
        s5, d5 = src_all[idx], dst_all[idx]
        try:
            H5   = dlt(s5, d5)
            errs = reproj_error(H5, s5, d5)
            loo  = loo_errors(s5, d5)
        except Exception:
            continue

        # bounding box 면적
        bbox_area = ((s5[:,0].max()-s5[:,0].min()) *
                     (s5[:,1].max()-s5[:,1].min())) / area_norm

        score = loo.max() + loo.mean() * 2 - bbox_area * 50
        if score < best_score:
            best_score = score
            best_idx   = idx

    return best_idx, best_score


print("\n" + "=" * 62)
print("[E] 두 쌍 최적 5점 선택 (LOO↓ + 공간분산↑)")
print("=" * 62)

sparse_out = {}

for pair_key in ['0-1', '1-2']:
    corr_p = np.array(ckpt[pair_key], dtype=np.float64)
    sp = corr_p[:, :2]
    dp = corr_p[:, 2:]
    n_p = len(sp)

    # 전체 LOO 먼저 계산
    loo_all = loo_errors(sp, dp)
    H_all   = dlt(sp, dp)
    err_all = reproj_error(H_all, sp, dp)

    print(f"\n  [{pair_key}] 10점 전체 LOO: ", end="")
    print("  ".join(f"{i+1}:{loo_all[i]:.1f}px" for i in range(n_p)))

    best_idx, score = select_best5(sp, dp, pair_key)
    s5, d5 = sp[best_idx], dp[best_idx]

    H5   = dlt(s5, d5)
    err5 = reproj_error(H5, s5, d5)
    loo5 = loo_errors(s5, d5)

    bbox_w = s5[:,0].max() - s5[:,0].min()
    bbox_h = s5[:,1].max() - s5[:,1].min()

    print(f"  선택된 5점 (1-based): {[i+1 for i in best_idx]}")
    print(f"  bounding box: {bbox_w:.0f}×{bbox_h:.0f}px")
    print(f"  {'#(원본)':>8}  {'src(x,y)':>18}  {'reproj':>8}  {'LOO':>8}")
    for rank, i in enumerate(best_idx):
        print(f"  {i+1:>8}  ({sp[i,0]:6.1f},{sp[i,1]:6.1f})  "
              f"{err5[rank]:>8.2f}px  {loo5[rank]:>8.2f}px")
    print(f"  5점 reproj: 평균={err5.mean():.2f}px 최대={err5.max():.2f}px")
    print(f"  5점 LOO:    평균={loo5.mean():.2f}px 최대={loo5.max():.2f}px")

    sparse_out[pair_key] = [
        [float(sp[i,0]), float(sp[i,1]), float(dp[i,0]), float(dp[i,1])]
        for i in best_idx
    ]

# checkpoints.json 덮어쓰기
sparse_path = os.path.join(ROOT, 'data', 'checkpoints.json')
with open(sparse_path, 'w', encoding='utf-8') as f:
    json.dump(sparse_out, f, indent=2)
print(f"\ncheckpoints.json 갱신 완료: {sparse_path}")
print("(첫 5개→선택 5개로 교체, checkpoints_dense.json은 그대로)")
