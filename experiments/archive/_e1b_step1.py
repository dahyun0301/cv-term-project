"""E1b stepwise 1단계: 베이스라인 vs +① rotate_grid"""
import os, sys, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, rotated_copy, correct_matches

FRAME0  = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                        'set1_take4', 'frame_000.jpg')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'stepwise')
os.makedirs(OUT_DIR, exist_ok=True)

gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray0 is not None

CONDITIONS = []
for f in (1.5, 2.0, 3.0):
    img_b, T = downscaled_copy(gray0, f)
    CONDITIONS.append((f"{f:.1f}x 축소", img_b, T))
for a in (15, 30, 90):
    img_b, T = rotated_copy(gray0, a)
    CONDITIONS.append((f"{a}deg 회전", img_b, T))

STEPS = [
    ("베이스라인",
     dict(rotate_grid=False, subpixel=False, contrast_kps=False, edge_kps=False,
          trilinear=False, multi_ori=False, clip_desc=False, upsample=False)),
    ("+① rotate_grid",
     dict(rotate_grid=True,  subpixel=False, contrast_kps=False, edge_kps=False,
          trilinear=False, multi_ori=False, clip_desc=False, upsample=False)),
]

all_rows = []
step_data = []

for label, flags in STEPS:
    active = ', '.join(k for k, v in flags.items() if v) or '없음'
    print(f"\n--- {label}  (활성: {active}) ---")
    xy_a, desc_a = sift(gray0, **flags)
    print(f"  frame0 kps: {len(xy_a)}")

    rows = []
    for cname, img_b, T in CONDITIONS:
        xy_b, desc_b = sift(img_b, **flags)
        matches = ratio_test_match(desc_a, desc_b)
        if len(matches):
            ok   = correct_matches(xy_a, xy_b, matches, T)
            n_ok = int(ok.sum())
            prec = float(ok.mean())
        else:
            n_ok, prec = 0, 0.0
        n_m = len(matches)
        rows.append((label, cname, len(xy_a), len(xy_b), n_m, n_ok, prec))
        print(f"  {cname:<12}: 매칭={n_m:4d}  정답={n_ok:4d}  precision={prec:.1%}")
    step_data.append(rows)
    all_rows.extend(rows)

# ── 비교표 ──────────────────────────────────────────────────────────────────
prev, curr = step_data[0], step_data[1]
p_lbl, c_lbl = STEPS[0][0][:16], STEPS[1][0][:16]

print(f"\n{'조건':<13}  {'정답':>4} {'prec':>7}  |  {'정답':>4} {'prec':>7}  {'Δprec':>7}")
print(f"{'':13}  {p_lbl:>11}  |  {c_lbl:>11}")
print("  " + "─" * 54)
for p, c in zip(prev, curr):
    d    = c[6] - p[6]
    sign = '+' if d >= 0 else ''
    print(f"  {p[1]:<11}  {p[5]:>4} {p[6]:>7.1%}  |  "
          f"{c[5]:>4} {c[6]:>7.1%}  {sign}{d:>6.1%}")

# ── CSV 저장 ─────────────────────────────────────────────────────────────────
csv_path = os.path.join(OUT_DIR, 'step1_rotate_grid.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['version', 'condition', 'kps_a', 'kps_b',
                 'matches', 'correct', 'precision'])
    for r in all_rows:
        wr.writerow(list(r[:-1]) + [f"{r[-1]:.4f}"])
print(f"\n저장: {csv_path}")
