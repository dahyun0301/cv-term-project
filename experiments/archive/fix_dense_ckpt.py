# experiments/fix_dense_ckpt.py
# 0-1 dense에서 4·6번 제거 → 8점 H / 최적 5점 선택 → 두 JSON 갱신
import json, os, sys
from itertools import combinations

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.pano.homography import dlt, reproj_error

DENSE_PATH  = os.path.join(ROOT, 'data', 'checkpoints_dense.json')
SPARSE_PATH = os.path.join(ROOT, 'data', 'checkpoints.json')


def apply_H(H, xy):
    h = np.c_[xy, np.ones(len(xy))] @ H.T
    return h[:, :2] / h[:, 2:3]


def loo_errors(src, dst):
    n = len(src)
    errs = np.zeros(n)
    for i in range(n):
        idx   = [j for j in range(n) if j != i]
        H_loo = dlt(src[idx], dst[idx])
        proj  = apply_H(H_loo, src[[i]])[0]
        errs[i] = np.linalg.norm(proj - dst[i])
    return errs


def select_best5_by_reproj(src_all, dst_all, H_ref):
    """
    H_ref로 각 점의 재투영 오차를 계산하고,
    C(n,5)=252 조합 중 (max_reproj + mean_reproj*2 - bbox_norm*50)이 최소인 5점 선택.
    선택 기준이 SIFT 매칭과 무관함: H_ref는 직접 클릭한 점으로만 추정됨.
    """
    reproj = reproj_error(H_ref, src_all, dst_all)
    n = len(src_all)
    h_frame, w_frame = 720, 1280
    area_norm = w_frame * h_frame

    best_score, best_idx = np.inf, None
    for idx in combinations(range(n), 5):
        idx = list(idx)
        s5  = src_all[idx]
        r5  = reproj[idx]
        bbox = ((s5[:,0].max()-s5[:,0].min()) *
                (s5[:,1].max()-s5[:,1].min())) / area_norm
        score = r5.max() + r5.mean()*2 - bbox*50
        if score < best_score:
            best_score, best_idx = score, idx
    return best_idx, reproj


# ── 0-1: 4·6번 제거 → 8점 ────────────────────────────────────────────────────
with open(DENSE_PATH, 'r') as f:
    dense = json.load(f)

corr01_all = np.array(dense['0-1'], dtype=np.float64)  # (10,4)
# 1-based 4·6 → 0-based 3·5
drop01 = {3, 5}
keep01 = [i for i in range(len(corr01_all)) if i not in drop01]
corr01 = corr01_all[keep01]       # (8,4)
src01, dst01 = corr01[:, :2], corr01[:, 2:]

H8  = dlt(src01, dst01)
e8  = reproj_error(H8, src01, dst01)
loo8 = loo_errors(src01, dst01)

print("=" * 60)
print("[0-1] 4·6 제거 후 8점 DLT")
print("=" * 60)
orig_idx = [i+1 for i in keep01]   # 1-based 원본 번호
print(f"{'원본번호':>6}  {'src(x,y)':>18}  {'reproj':>8}  {'LOO':>8}")
for rank, (orig, s, r, l) in enumerate(zip(orig_idx, src01, e8, loo8)):
    print(f"  {orig:>4}  ({s[0]:6.1f},{s[1]:6.1f})  {r:>8.2f}px  {l:>8.2f}px")
print(f"  avg reproj={e8.mean():.2f}px  max={e8.max():.2f}px")
print(f"  avg LOO   ={loo8.mean():.2f}px  max={loo8.max():.2f}px")

# ── 1-2: 10점 그대로 ──────────────────────────────────────────────────────────
corr12 = np.array(dense['1-2'], dtype=np.float64)  # (10,4)
src12, dst12 = corr12[:, :2], corr12[:, 2:]

H10_12 = dlt(src12, dst12)
e10_12 = reproj_error(H10_12, src12, dst12)
loo10_12 = loo_errors(src12, dst12)

print("\n" + "=" * 60)
print("[1-2] 10점 DLT (변경 없음)")
print("=" * 60)
print(f"{'원본번호':>6}  {'src(x,y)':>18}  {'reproj':>8}  {'LOO':>8}")
for i in range(len(src12)):
    print(f"  {i+1:>4}  ({src12[i,0]:6.1f},{src12[i,1]:6.1f})  "
          f"{e10_12[i]:>8.2f}px  {loo10_12[i]:>8.2f}px")
print(f"  avg reproj={e10_12.mean():.2f}px  max={e10_12.max():.2f}px")
print(f"  avg LOO   ={loo10_12.mean():.2f}px  max={loo10_12.max():.2f}px")

# ── 최적 5점 선택 ─────────────────────────────────────────────────────────────
# 0-1: 8점 중에서 H8 재투영 기준
best5_01, reproj01 = select_best5_by_reproj(src01, dst01, H8)
# 선택된 점의 원본 번호(1-based)
sel_orig01 = [orig_idx[i] for i in best5_01]
sel_src01  = src01[best5_01]
sel_reproj01 = reproj01[best5_01]
bbox_01 = ((sel_src01[:,0].max()-sel_src01[:,0].min()) *
           (sel_src01[:,1].max()-sel_src01[:,1].min()))

print("\n" + "=" * 60)
print("[0-1] 최적 5점 (H8 재투영 오차↓ + 공간분산↑)")
print("=" * 60)
print(f"  선택 (원본번호): {sel_orig01}   bbox={bbox_01:.0f}px²  "
      f"({sel_src01[:,0].max()-sel_src01[:,0].min():.0f}×"
      f"{sel_src01[:,1].max()-sel_src01[:,1].min():.0f}px)")
print(f"{'원본번호':>6}  {'src(x,y)':>18}  {'H8 reproj':>10}")
for orig, s, r in zip(sel_orig01, sel_src01, sel_reproj01):
    print(f"  {orig:>4}  ({s[0]:6.1f},{s[1]:6.1f})  {r:>10.3f}px")
print(f"  avg={sel_reproj01.mean():.3f}px  max={sel_reproj01.max():.3f}px")

# 0-1 최적 5점의 LOO (5점끼리)
loo5_01 = loo_errors(src01[best5_01], dst01[best5_01])
print(f"  LOO(5점): avg={loo5_01.mean():.2f}px  max={loo5_01.max():.2f}px")

# 1-2: 10점 중에서 H10 재투영 기준
best5_12, reproj12 = select_best5_by_reproj(src12, dst12, H10_12)
sel_src12   = src12[best5_12]
sel_reproj12 = reproj12[best5_12]
bbox_12 = ((sel_src12[:,0].max()-sel_src12[:,0].min()) *
           (sel_src12[:,1].max()-sel_src12[:,1].min()))

print("\n" + "=" * 60)
print("[1-2] 최적 5점 (H10 재투영 오차↓ + 공간분산↑)")
print("=" * 60)
print(f"  선택 (원본번호): {[i+1 for i in best5_12]}   bbox={bbox_12:.0f}px²  "
      f"({sel_src12[:,0].max()-sel_src12[:,0].min():.0f}×"
      f"{sel_src12[:,1].max()-sel_src12[:,1].min():.0f}px)")
print(f"{'원본번호':>6}  {'src(x,y)':>18}  {'H10 reproj':>10}")
for orig, s, r in zip([i+1 for i in best5_12], sel_src12, sel_reproj12):
    print(f"  {orig:>4}  ({s[0]:6.1f},{s[1]:6.1f})  {r:>10.3f}px")
print(f"  avg={sel_reproj12.mean():.3f}px  max={sel_reproj12.max():.3f}px")

loo5_12 = loo_errors(src12[best5_12], dst12[best5_12])
print(f"  LOO(5점): avg={loo5_12.mean():.2f}px  max={loo5_12.max():.2f}px")

# ── JSON 갱신 ──────────────────────────────────────────────────────────────────

# checkpoints_dense.json: 0-1을 8점으로 교체
dense['0-1'] = [[float(r[0]), float(r[1]), float(r[2]), float(r[3])]
                for r in corr01]
with open(DENSE_PATH, 'w', encoding='utf-8') as f:
    json.dump(dense, f, indent=2)
print(f"\ncheckpoints_dense.json 갱신: 0-1={len(corr01)}점  1-2={len(corr12)}점")

# checkpoints.json: 최적 5점
def to_list(src_sel, dst_sel):
    return [[float(s[0]), float(s[1]), float(d[0]), float(d[1])]
            for s, d in zip(src_sel, dst_sel)]

sparse = {
    '0-1': to_list(src01[best5_01], dst01[best5_01]),
    '1-2': to_list(src12[best5_12], dst12[best5_12]),
}
with open(SPARSE_PATH, 'w', encoding='utf-8') as f:
    json.dump(sparse, f, indent=2)
print(f"checkpoints.json 갱신: 0-1 {len(sparse['0-1'])}점  1-2 {len(sparse['1-2'])}점")
print("선택 기준: 직접 클릭 점들로 추정한 H의 재투영 오차 + 공간 분산 (SIFT 매칭과 무관)")
