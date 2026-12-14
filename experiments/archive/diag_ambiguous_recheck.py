# experiments/diag_ambiguous_recheck.py
# step1/step2/step3 상태의 ambiguous orientation 비율을 수정된 함수로 재계산.
# 매칭 실험 없음 — [2] 진단만. 각 stepN/diag.txt의 [2] 항목을 갱신한다.
import os, sys, io, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info
from src.pano.filters import gradients as grad_fn

FRAME0   = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                        'set1_take4', 'frame_000.jpg')
STEP_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise')

N_OCT, N_SC, SIG0 = 4, 5, 1.6


def _ambiguous_ratio(scale_space, xy_det, sig_det, oct_idxs, s_idxs, ori_gauss=False):
    """수정된 버전: scale_space[oct][s+1] 이미지, octave 좌표 반경."""
    n_bins = 36
    bin_w  = 2 * np.pi / n_bins
    grad_cache = {}
    ambig = total = 0
    for i in range(len(xy_det)):
        oct_idx   = int(oct_idxs[i])
        s_idx     = int(s_idxs[i])
        sigma_abs = float(sig_det[i])
        oct_scale = 2.0 ** oct_idx
        sigma_oct = sigma_abs / oct_scale
        r = max(int(round(8.0 * sigma_oct)), 1)

        key = (oct_idx, s_idx)
        if key not in grad_cache:
            img = scale_space[oct_idx][s_idx + 1]
            _, _, mag_img, ang_img = grad_fn(img.astype(np.float64))
            grad_cache[key] = (mag_img, ang_img)
        mag_img, ang_img = grad_cache[key]
        Ho, Wo = mag_img.shape

        cx_oct = xy_det[i, 0] / oct_scale
        cy_oct = xy_det[i, 1] / oct_scale
        ci_oct = int(round(cx_oct))
        ri_oct = int(round(cy_oct))
        r0 = max(ri_oct - r, 0); r1 = min(ri_oct + r + 1, Ho)
        c0 = max(ci_oct - r, 0); c1 = min(ci_oct + r + 1, Wo)
        if r1 <= r0 or c1 <= c0:
            continue

        mags = mag_img[r0:r1, c0:c1]
        angs = ang_img[r0:r1, c0:c1] % (2 * np.pi)

        if ori_gauss:
            sigma_w = 1.5 * sigma_oct
            rows = np.arange(r0, r1) - ri_oct
            cols = np.arange(c0, c1) - ci_oct
            RR, CC = np.meshgrid(rows, cols, indexing='ij')
            mags = mags * np.exp(-(RR**2 + CC**2) / (2 * sigma_w**2))

        hist = np.zeros(n_bins)
        np.add.at(hist, (angs / bin_w).astype(int) % n_bins, mags)
        pk = hist.max()
        if pk == 0:
            continue
        total += 1
        h2 = hist.copy()
        h2[np.argmax(h2)] = 0
        if h2.max() >= 0.8 * pk:
            ambig += 1
    return ambig / max(total, 1), total, ambig


def detect_state(gray, subpixel, edge_kps):
    """검출 단계 키포인트 반환 (방향 할당 없음)."""
    g = gray.astype(np.float64)
    ss = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(
        dgs, subpixel=subpixel, contrast_kps=True, edge_kps=edge_kps)
    return ss, xy_det, sigs_det, oct_idxs, s_idxs


def patch_diag_txt(txt_path, old_lines_pattern, new_lines):
    """diag.txt 파일에서 [2] 항목을 새 내용으로 교체한다."""
    if not os.path.exists(txt_path):
        print(f"  [경고] 파일 없음: {txt_path}")
        return
    with open(txt_path, encoding='utf-8') as f:
        content = f.read()
    new_content = re.sub(old_lines_pattern, new_lines, content)
    if new_content == content:
        print(f"  [경고] 패턴 미매칭 — 수동 확인 필요: {txt_path}")
        return
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f"  → 갱신: {txt_path}")


gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

print("=" * 60)
print("[2] ambiguous orientation 재계산 (수정된 함수)")
print("=" * 60)

# ── step0 baseline (edge_kps=False, subpixel=False) ──────────────────────────
print("\nstep0 baseline (subpixel=F, edge_kps=F):")
ss, xy, sigs, octs, ss_idx = detect_state(gray0, subpixel=False, edge_kps=False)
r0, t0, a0 = _ambiguous_ratio(ss, xy, sigs, octs, ss_idx, ori_gauss=False)
print(f"  kp={t0}  애매={a0}  비율={r0:.1%}")

# ── step1: edge_kps=True, subpixel=False ─────────────────────────────────────
print("\nstep1 (subpixel=F, edge_kps=T):")
ss1, xy1, sigs1, octs1, sidxs1 = detect_state(gray0, subpixel=False, edge_kps=True)
r1, t1, a1 = _ambiguous_ratio(ss1, xy1, sigs1, octs1, sidxs1, ori_gauss=False)
print(f"  kp={t1}  애매={a1}  비율={r1:.1%}")

# ── step2: edge_kps=True, subpixel=True ──────────────────────────────────────
print("\nstep2 (subpixel=T, edge_kps=T):")
ss2, xy2, sigs2, octs2, sidxs2 = detect_state(gray0, subpixel=True, edge_kps=True)
r2, t2, a2 = _ambiguous_ratio(ss2, xy2, sigs2, octs2, sidxs2, ori_gauss=False)
print(f"  kp={t2}  애매={a2}  비율={r2:.1%}")

# ── step3: 검출 state = step2, ori_gauss=True ────────────────────────────────
print("\nstep3 (subpixel=T, edge_kps=T, ori_gauss=T) — 검출 step2와 동일:")
r3, t3, a3 = _ambiguous_ratio(ss2, xy2, sigs2, octs2, sidxs2, ori_gauss=True)
print(f"  kp={t3}  애매={a3}  비율={r3:.1%}")

# ── step3 진입 조건 판정 ──────────────────────────────────────────────────────
print()
print("=" * 60)
print("step3 진입 조건 판정 (step2 상태, 기준 ≥30%)")
print("=" * 60)
print(f"  step2 ambiguous ratio = {r2:.1%}")
if r2 >= 0.30:
    print("  → 조건 충족 — step3(ori_gauss) 추가 적절")
else:
    print("  → 조건 미달 — step3(ori_gauss) 보류 대상")

# ── diag.txt 갱신 ─────────────────────────────────────────────────────────────
print()
print("diag.txt 갱신 중...")

# step1/diag.txt: baseline과 step1 두 줄
p1 = (r"\[2\] 방향이 애매한 점 비율 \(frame0, 2번째 봉우리 >=80%\)\n"
      r"  baseline : kp=\d+개  애매=\d+개 \([\d.]+%\)\n"
      r"  step1    : kp=\d+개  애매=\d+개 \([\d.]+%\)")
n1 = (f"[2] 방향이 애매한 점 비율 (frame0, 2번째 봉우리 >=80%)\n"
      f"  baseline : kp={t0}개  애매={a0}개 ({r0:.1%})\n"
      f"  step1    : kp={t1}개  애매={a1}개 ({r1:.1%})")
patch_diag_txt(os.path.join(STEP_DIR, 'step1_edge', 'diag.txt'), p1, n1)

# step2/diag.txt: step1과 step2 두 줄
p2 = (r"\[2\] 방향 애매한 kp 비율 \(2번째 봉우리 >= 80%\)\n"
      r"  step1 : 전체 kp=\d+  애매=\d+  비율=[\d.]+%\n"
      r"  step2 : 전체 kp=\d+  애매=\d+  비율=[\d.]+%")
n2 = (f"[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)\n"
      f"  step1 : 전체 kp={t1}  애매={a1}  비율={r1:.1%}\n"
      f"  step2 : 전체 kp={t2}  애매={a2}  비율={r2:.1%}")
patch_diag_txt(os.path.join(STEP_DIR, 'step2_subpixel', 'diag.txt'), p2, n2)

# step3/diag.txt: step2와 step3 두 줄
p3 = (r"\[2\] 방향 애매한 kp 비율 \(2번째 봉우리 >= 80%\)\n"
      r"  step2 : 전체 kp=\d+  애매=\d+  비율=[\d.]+%\n"
      r"  step3 : 전체 kp=\d+  애매=\d+  비율=[\d.]+%")
n3 = (f"[2] 방향 애매한 kp 비율 (2번째 봉우리 >= 80%)\n"
      f"  step2 : 전체 kp={t2}  애매={a2}  비율={r2:.1%}\n"
      f"  step3 : 전체 kp={t3}  애매={a3}  비율={r3:.1%}")
patch_diag_txt(os.path.join(STEP_DIR, 'step3_ori_gauss', 'diag.txt'), p3, n3)

print()
print("완료.")
