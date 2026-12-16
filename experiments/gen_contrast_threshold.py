# experiments/gen_contrast_threshold.py
# frame_000에서 contrast threshold 보정 전/후 키포인트 수 비교.
# 보정 전: contrast_thresh=0.03 (Lowe 원본, [0,255] 범위 보정 없음)
# 보정 후: contrast_thresh=None (자동 보정, ≈4.38)
# 실행: python experiments/gen_contrast_threshold.py
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import cv2
from src.pano.sift_detect import build_scale_space, dog, find_extrema

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                      'set1_take4', 'frame_000.jpg')
OUT_PATH = os.path.join(os.path.dirname(__file__), '..', 'results', 'extra',
                        'contrast_threshold.csv')

N_OCTAVES = 4
N_SCALES  = 5
SIGMA0    = 1.6

# 보정 후 threshold 값 계산 (find_extrema 내부 로직과 동일)
k_ref = 2 ** (1.0 / 3) - 1    # Lowe 2004: n_scales=3
k_cur = 2 ** (1.0 / N_SCALES) - 1
AUTO_THRESH = 0.03 * 255.0 * k_cur / k_ref

gray = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
assert gray is not None, f"frame 로드 실패: {FRAME0}"

import numpy as np
gray_f = gray.astype(np.float64)
ss   = build_scale_space(gray_f, N_OCTAVES, N_SCALES, SIGMA0)
dogs = dog(ss)

cases = [
    ('before', 0.03,        True),   # Lowe 원본 threshold, 보정 없음
    ('after',  AUTO_THRESH, True),   # 자동 보정 threshold (≈4.38)
]

rows = []
for label, thresh, use_contrast in cases:
    xy = find_extrema(dogs, contrast_thresh=thresh,
                      contrast_kps=use_contrast, edge_kps=False)
    n = len(xy)
    rows.append({
        'condition': label,
        'contrast_kps': use_contrast,
        'threshold_value': f'{thresh:.4f}',
        'n_keypoints': n,
    })
    print(f"{label}: contrast_kps={use_contrast}, threshold={thresh:.4f} → {n} keypoints")

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, 'w', newline='') as f:
    fields = ['condition', 'contrast_kps', 'threshold_value', 'n_keypoints']
    wr = csv.DictWriter(f, fieldnames=fields)
    wr.writeheader()
    wr.writerows(rows)

print(f'\n저장: {OUT_PATH}')
print(f'보고서 값: 보정 전 ~3100, 보정 후 ~1515')
