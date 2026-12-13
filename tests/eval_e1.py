"""
eval_e1.py - E1a (downscale) / E1b (rotate) accuracy + debug visualization

Usage: python tests/eval_e1.py  (from project root)
"""
import sys, os
# Windows cp949 콘솔 호환: stdout/stderr를 UTF-8 강제
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2

from src.pano.harris import detect_harris
from src.pano.sift_desc import sift
from src.pano.match import ratio_test_match

# test_pairs는 tools/ 아래에 있음
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
from test_pairs import downscaled_copy, rotated_copy, correct_matches

DEBUG_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'debug')
os.makedirs(DEBUG_DIR, exist_ok=True)

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4', 'frame_000.jpg')
FRAME1 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames', 'set1_take4', 'frame_001.jpg')


# ── 시각화 헬퍼 ──────────────────────────────────────────────────────────────

def draw_harris(gray, xy, path):
    """Harris 코너 점을 녹색 원으로 그려 저장."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x, y in xy[:500]:   # 너무 많으면 보기 어려우므로 500개만
        cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 0), -1)
    cv2.imwrite(path, vis)
    print(f"[Harris] 저장: {path}")
    print("  → 보기 포인트: 코너(모서리, 텍스처 경계)에 초록 점이 모여 있으면 정상.")
    print(f"     표시된 점 수: {min(len(xy), 500)} / {len(xy)}")


def draw_sift_kps(gray, xy, path):
    """SIFT 키포인트를 원으로 그려 저장 (크기·방향 생략, cv2 금지 대체)."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(42)
    for x, y in xy[:800]:
        color = tuple(int(c) for c in rng.integers(100, 255, 3))
        cv2.circle(vis, (int(x), int(y)), 4, color, 1)
    cv2.imwrite(path, vis)
    print(f"[SIFT]   저장: {path}")
    print("  → 보기 포인트: 에지·텍스처 풍부한 영역에 고르게 분포하면 정상.")
    print(f"     표시된 점 수: {min(len(xy), 800)} / {len(xy)}")


def draw_matches(gray0, gray1, xy0, xy1, matches, path, title=""):
    """두 프레임을 가로로 붙이고 매칭 선을 그려 저장."""
    h0, w0 = gray0.shape
    h1, w1 = gray1.shape
    h = max(h0, h1)
    canvas = np.zeros((h, w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = cv2.cvtColor(gray0, cv2.COLOR_GRAY2BGR)
    canvas[:h1, w0:] = cv2.cvtColor(gray1, cv2.COLOR_GRAY2BGR)

    rng = np.random.default_rng(0)
    for i, j in matches[:200]:   # 200개만 그림
        x0, y0 = int(xy0[i, 0]), int(xy0[i, 1])
        x1, y1 = int(xy1[j, 0]) + w0, int(xy1[j, 1])
        color = tuple(int(c) for c in rng.integers(80, 230, 3))
        cv2.line(canvas, (x0, y0), (x1, y1), color, 1)
        cv2.circle(canvas, (x0, y0), 3, color, -1)
        cv2.circle(canvas, (x1, y1), 3, color, -1)

    if title:
        cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)
    cv2.imwrite(path, canvas)
    print(f"[Match]  저장: {path}")
    print("  → 보기 포인트: 선이 평행하고 교차하지 않으면 호모그래피가 올바른 것.")


# ── 평가 ─────────────────────────────────────────────────────────────────────

def evaluate(gray_a, gray_b, T, label, our_xy_a=None, our_desc_a=None):
    """
    두 이미지 쌍에 대해 우리 SIFT + OpenCV SIFT 성능 비교.
    our_xy_a / our_desc_a를 주면 frame_a에 대한 SIFT를 재계산하지 않음.
    """
    # ─ 우리 구현 ─
    if our_xy_a is None:
        our_xy_a, our_desc_a = sift(gray_a)
    our_xy_b, our_desc_b = sift(gray_b)
    our_m = ratio_test_match(our_desc_a, our_desc_b)
    if len(our_m) > 0:
        our_ok = correct_matches(our_xy_a, our_xy_b, our_m, T)
    else:
        our_ok = np.zeros(0, bool)

    # ─ OpenCV SIFT (참고용) ─
    sift_cv = cv2.SIFT_create()
    kp_a, da = sift_cv.detectAndCompute(gray_a, None)
    kp_b, db = sift_cv.detectAndCompute(gray_b, None)
    cv_xy_a = np.array([k.pt for k in kp_a], dtype=np.float64) if kp_a else np.zeros((0,2))
    cv_xy_b = np.array([k.pt for k in kp_b], dtype=np.float64) if kp_b else np.zeros((0,2))
    da = da.astype(np.float32) if da is not None else np.zeros((0,128),np.float32)
    db = db.astype(np.float32) if db is not None else np.zeros((0,128),np.float32)
    cv_m = ratio_test_match(da, db)   # 우리 매처로 비교 (공정성)
    if len(cv_m) > 0:
        cv_ok = correct_matches(cv_xy_a, cv_xy_b, cv_m, T)
    else:
        cv_ok = np.zeros(0, bool)

    print(f"\n=== {label} ===")
    print(f"{'':15s} {'kps_a':>6} {'kps_b':>6} {'matches':>8} {'correct':>8} {'precision':>10}")
    n_our_m, n_our_ok = len(our_m), int(our_ok.sum()) if len(our_ok) else 0
    prec_our = our_ok.mean() if len(our_ok) > 0 else 0.0
    print(f"{'Our SIFT':15s} {len(our_xy_a):>6} {len(our_xy_b):>6} {n_our_m:>8} {n_our_ok:>8} {prec_our:>9.1%}")

    n_cv_m, n_cv_ok = len(cv_m), int(cv_ok.sum()) if len(cv_ok) else 0
    prec_cv = cv_ok.mean() if len(cv_ok) > 0 else 0.0
    print(f"{'OpenCV SIFT':15s} {len(cv_xy_a):>6} {len(cv_xy_b):>6} {n_cv_m:>8} {n_cv_ok:>8} {prec_cv:>9.1%}")

    return our_xy_b, our_desc_b, our_m


def main():
    print("Loading frames...")
    gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
    gray1 = cv2.imread(FRAME1, cv2.IMREAD_GRAYSCALE)
    assert gray0 is not None, f"Cannot read {FRAME0}"
    assert gray1 is not None, f"Cannot read {FRAME1}"

    # ── Harris 시각화 ──
    print("\n[1] Harris 코너 검출...")
    xy_h, _ = detect_harris(gray0.astype(np.float64))
    draw_harris(gray0, xy_h, os.path.join(DEBUG_DIR, 'harris_frame0.jpg'))

    # ── SIFT 키포인트 시각화 ──
    print("\n[2] SIFT 키포인트 검출 (frame0)...")
    xy0, d0 = sift(gray0)
    draw_sift_kps(gray0, xy0, os.path.join(DEBUG_DIR, 'sift_frame0.jpg'))

    # ── 프레임 간 매칭 시각화 ──
    print("\n[3] 프레임 0 ↔ 1 매칭...")
    xy1, d1 = sift(gray1)
    m01 = ratio_test_match(d0, d1)
    draw_matches(gray0, gray1, xy0, xy1, m01,
                 os.path.join(DEBUG_DIR, 'matches_01.jpg'), 'frame0 <-> frame1')

    # ── E1a: 2× 다운스케일 ──
    print("\n[4] E1a 평가 (downscale ×2)...")
    small, T_ds = downscaled_copy(gray0, 2.0)
    evaluate(gray0, small, T_ds, "E1a - downscale ×2", our_xy_a=xy0, our_desc_a=d0)

    # ── E1b: 30° 회전 ──
    print("\n[5] E1b 평가 (rotate 30°)...")
    rotated, T_rot = rotated_copy(gray0, 30)
    evaluate(gray0, rotated, T_rot, "E1b - rotate 30°", our_xy_a=xy0, our_desc_a=d0)

    print("\n완료. results/debug/ 에 harris_frame0.jpg, sift_frame0.jpg, matches_01.jpg 저장됨.")


if __name__ == '__main__':
    main()
