"""
make_checkpoints.py — 인접 프레임 대응점 클릭 도구

사용법: python tools/make_checkpoints.py  (프로젝트 루트에서)

출력:
  data/checkpoints.json        — 첫 N_SPARSE(=5)점, 과제 제출 형식
  data/checkpoints_dense.json  — 전체 N_POINTS(=10)점, 채점 정확도용

형식: {"0-1": [[x, y, x', y'], ...], "1-2": [...]}
      (x, y) = 앞 프레임 좌표 (col, row)

조작:
  - 왼쪽(앞 프레임)에 N_POINTS 번 클릭  → 빨간 번호 표시
  - 오른쪽(뒤 프레임)에 N_POINTS 번 클릭 → 파란 번호 표시
  - 클릭 순서가 대응 순서: 1번 ↔ 1번, 2번 ↔ 2번, ...
  - 창을 닫으면(X 버튼) 해당 쌍 저장 후 다음 쌍으로 이동
  - 클릭 취소: 오른쪽 버튼 클릭으로 마지막 점 삭제

팁:
  - 코너, 텍스처 경계, 창문 모서리 등 선명한 특징점을 클릭할 것
  - 점을 프레임 전역(좌/우/상/하/중앙)에 고르게 분포시킬 것
    → 특정 영역에 편중되면 DLT H가 다른 영역에서 외삽 오차가 커짐
  - Leave-one-out 오차가 큰 점(이상치)은 다시 클릭 권장
"""
import json, os, sys

import numpy as np
import cv2

import matplotlib
try:
    matplotlib.use('TkAgg')
except Exception:
    pass
import matplotlib.pyplot as plt

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)

FRAMES_DIR  = os.path.join(ROOT, 'data', 'frames', 'set1_take4')
SPARSE_PATH = os.path.join(ROOT, 'data', 'checkpoints.json')        # 과제 제출용 (첫 5점)
DENSE_PATH  = os.path.join(ROOT, 'data', 'checkpoints_dense.json')  # 채점용 (전체 10점)

PAIRS = [
    ('0-1', 'frame_000.jpg', 'frame_001.jpg'),
    ('1-2', 'frame_001.jpg', 'frame_002.jpg'),
]
N_POINTS = 10   # 쌍당 클릭 수 (최대)
N_SPARSE = 5    # checkpoints.json에 저장하는 점 수 (과제 형식)


# ── DLT / 오차 헬퍼 ───────────────────────────────────────────────────────────

def _compute_H_dlt(pts_src, pts_dst):
    """NumPy DLT로 H 계산. pts_*: list of [x,y]"""
    from src.pano.homography import dlt, reproj_error
    src = np.array(pts_src, dtype=np.float64)
    dst = np.array(pts_dst, dtype=np.float64)
    H    = dlt(src, dst)
    errs = reproj_error(H, src, dst)
    return H, errs


def _loo_errors(pts_src, pts_dst):
    """
    Leave-one-out 오차: 점 i를 제외한 나머지로 H를 추정하고,
    그 H로 점 i를 변환했을 때의 거리(px).
    이상치(잘못 클릭한 점)를 발견하는 데 사용.
    """
    from src.pano.homography import dlt
    src = np.array(pts_src, dtype=np.float64)
    dst = np.array(pts_dst, dtype=np.float64)
    n   = len(src)
    errs = np.zeros(n)
    for i in range(n):
        idx    = [j for j in range(n) if j != i]
        H_loo  = dlt(src[idx], dst[idx])
        proj_h = H_loo @ np.append(src[i], 1.0)
        proj   = proj_h[:2] / proj_h[2]
        errs[i] = np.linalg.norm(proj - dst[i])
    return errs


def _print_quality(key, pts_l, pts_r):
    """DLT 전체·점별 재투영 오차와 LOO 오차를 출력."""
    try:
        H, reproj = _compute_H_dlt(pts_l, pts_r)
        loo       = _loo_errors(pts_l, pts_r)
    except Exception as e:
        print(f"  경고: DLT 계산 실패 ({e})")
        return

    n = len(pts_l)
    print(f"\n  [{key}] DLT 품질 ({n}점, 최소제곱):")
    print(f"  {'#':>2}  {'재투영오차':>10}  {'LOO오차':>10}  비고")
    for i in range(n):
        flag = ""
        if loo[i] > 10.0:
            flag = "  << 이상치 의심"
        elif loo[i] > 5.0:
            flag = "  << 주의"
        print(f"  {i+1:>2}  {reproj[i]:>8.2f}px  {loo[i]:>8.2f}px{flag}")

    print(f"  ---")
    print(f"  재투영: 평균={reproj.mean():.2f}px  최대={reproj.max():.2f}px")
    print(f"  LOO:   평균={loo.mean():.2f}px  최대={loo.max():.2f}px")

    if reproj.max() > 5.0:
        print("  [경고] 최대 재투영 오차 > 5px — 클릭 위치 재확인 권장")
    elif reproj.max() > 2.0:
        print("  [주의] 최대 재투영 오차 2~5px — tol=4px에서 여유 있음")
    else:
        print("  [양호] 재투영 오차 <= 2px")

    if loo.max() > 10.0:
        worst = int(np.argmax(loo)) + 1
        print(f"  [경고] 점 {worst}번 LOO 오차 {loo.max():.1f}px — 이상치 가능성, 재클릭 고려")


# ── 클릭 수집 ─────────────────────────────────────────────────────────────────

def collect_pair(key, path_a, path_b):
    """
    두 프레임을 나란히 띄우고 사용자 클릭으로 대응점을 수집한다.

    Returns
    -------
    list of [x, y, x', y'] (전체 N_POINTS개) or None
    """
    img_a = cv2.cvtColor(cv2.imread(path_a), cv2.COLOR_BGR2RGB)
    img_b = cv2.cvtColor(cv2.imread(path_b), cv2.COLOR_BGR2RGB)
    if img_a is None or img_b is None:
        print(f"  오류: 프레임 로드 실패 ({path_a}, {path_b})")
        return None

    pts_l, pts_r = [], []

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(20, 7))
    ax_l.imshow(img_a); ax_l.axis('off')
    ax_r.imshow(img_b); ax_r.axis('off')
    fig.suptitle(
        f'[{key}]  왼쪽·오른쪽 각 {N_POINTS}개 클릭 → 창 닫기(X)로 저장  '
        f'| 오른쪽 버튼 = 마지막 점 취소  |  점을 화면 전역에 고르게 분포시키세요',
        fontsize=10, y=0.998
    )

    def _refresh_title():
        ax_l.set_title(
            f'{os.path.basename(path_a)}  [{len(pts_l)}/{N_POINTS}]'
            + ('  완료' if len(pts_l) >= N_POINTS else ''),
            color='darkred' if len(pts_l) < N_POINTS else 'darkgreen'
        )
        ax_r.set_title(
            f'{os.path.basename(path_b)}  [{len(pts_r)}/{N_POINTS}]'
            + ('  완료' if len(pts_r) >= N_POINTS else ''),
            color='darkblue' if len(pts_r) < N_POINTS else 'darkgreen'
        )
        fig.canvas.draw_idle()

    _refresh_title()

    def _redraw_axis(ax, img, pts, color):
        ax.cla(); ax.imshow(img); ax.axis('off')
        for n, (px, py) in enumerate(pts, 1):
            marker = 'r+' if color == 'red' else 'b+'
            ax.plot(px, py, marker, ms=14, mew=2)
            # 1~N_SPARSE는 원, N_SPARSE+1 이후는 삼각형으로 구분
            shape = 'o' if n <= N_SPARSE else '^'
            ax.plot(px, py, shape, ms=8, mew=1.5,
                    color=color, fillstyle='none')
            ax.text(px + 6, py - 6, str(n), color=color,
                    fontsize=9, fontweight='bold')

    def on_click(event):
        if event.xdata is None or event.ydata is None:
            return
        x, y = event.xdata, event.ydata

        if event.button == 3:
            if event.inaxes == ax_l and pts_l:
                pts_l.pop()
                _redraw_axis(ax_l, img_a, pts_l, 'red')
            elif event.inaxes == ax_r and pts_r:
                pts_r.pop()
                _redraw_axis(ax_r, img_b, pts_r, 'blue')
            _refresh_title()
            return

        if event.button != 1:
            return

        if event.inaxes == ax_l and len(pts_l) < N_POINTS:
            pts_l.append([x, y])
            n = len(pts_l)
            ax_l.plot(x, y, 'r+', ms=14, mew=2)
            shape = 'o' if n <= N_SPARSE else '^'
            ax_l.plot(x, y, shape, ms=8, mew=1.5, color='red', fillstyle='none')
            ax_l.text(x + 6, y - 6, str(n), color='red',
                      fontsize=9, fontweight='bold')
        elif event.inaxes == ax_r and len(pts_r) < N_POINTS:
            pts_r.append([x, y])
            n = len(pts_r)
            ax_r.plot(x, y, 'b+', ms=14, mew=2)
            shape = 'o' if n <= N_SPARSE else '^'
            ax_r.plot(x, y, shape, ms=8, mew=1.5, color='blue', fillstyle='none')
            ax_r.text(x + 6, y - 6, str(n), color='blue',
                      fontsize=9, fontweight='bold')

        _refresh_title()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show(block=True)

    if len(pts_l) < 4 or len(pts_r) < 4:
        print(f"  경고: [{key}] 왼쪽={len(pts_l)}, 오른쪽={len(pts_r)}개. "
              "최소 4개씩 필요 → 이 쌍 건너뜀.")
        return None

    if len(pts_l) != len(pts_r):
        n = min(len(pts_l), len(pts_r))
        print(f"  경고: [{key}] 좌우 점 수 불일치 — {n}개로 맞춤.")
        pts_l, pts_r = pts_l[:n], pts_r[:n]

    _print_quality(key, pts_l, pts_r)

    correspondences = [[float(xa), float(ya), float(xb), float(yb)]
                       for (xa, ya), (xb, yb) in zip(pts_l, pts_r)]
    return correspondences


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    # 기존 파일 로드 (있으면 업데이트, 없으면 빈 dict)
    sparse_ckpt = {}
    if os.path.exists(SPARSE_PATH):
        with open(SPARSE_PATH, 'r', encoding='utf-8') as f:
            sparse_ckpt = json.load(f)
        print(f"기존 checkpoints.json 로드: {list(sparse_ckpt.keys())}")

    dense_ckpt = {}
    if os.path.exists(DENSE_PATH):
        with open(DENSE_PATH, 'r', encoding='utf-8') as f:
            dense_ckpt = json.load(f)
        print(f"기존 checkpoints_dense.json 로드: {list(dense_ckpt.keys())}")

    for key, fname_a, fname_b in PAIRS:
        path_a = os.path.join(FRAMES_DIR, fname_a)
        path_b = os.path.join(FRAMES_DIR, fname_b)

        if not os.path.exists(path_a) or not os.path.exists(path_b):
            print(f"[{key}] 프레임 파일 없음 ({fname_a}, {fname_b}) → 건너뜀")
            continue

        print(f"\n[{key}] 대응점 수집 ({N_POINTS}개) — 창이 열리면 클릭하세요.")
        print(f"  원형(1~{N_SPARSE}): checkpoints.json에도 저장  "
              f"삼각(6~{N_POINTS}): dense 전용")
        result = collect_pair(key, path_a, path_b)

        if result is not None:
            n_got = len(result)
            # sparse: 처음 N_SPARSE개 (과제 형식)
            sparse_ckpt[key] = result[:N_SPARSE]
            # dense: 전체
            dense_ckpt[key]  = result
            print(f"  [{key}] 총 {n_got}개 수집 → "
                  f"sparse {len(sparse_ckpt[key])}개 / dense {n_got}개")

    # ── 저장 ─────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(SPARSE_PATH), exist_ok=True)

    with open(SPARSE_PATH, 'w', encoding='utf-8') as f:
        json.dump(sparse_ckpt, f, indent=2)

    with open(DENSE_PATH, 'w', encoding='utf-8') as f:
        json.dump(dense_ckpt, f, indent=2)

    print(f"\n저장 완료:")
    print(f"  sparse (과제 제출용, 첫 {N_SPARSE}점): {SPARSE_PATH}")
    for k, v in sparse_ckpt.items():
        print(f"    {k}: {len(v)}개")
    print(f"  dense  (채점 정확도용, 전체):          {DENSE_PATH}")
    for k, v in dense_ckpt.items():
        print(f"    {k}: {len(v)}개")


if __name__ == '__main__':
    main()
