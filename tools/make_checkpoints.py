"""
make_checkpoints.py — 인접 프레임 대응점 클릭 도구

사용법: python tools/make_checkpoints.py  (프로젝트 루트에서)
결과:   data/checkpoints.json
형식:   {"0-1": [[x, y, x', y'], ...], "1-2": [...]}
        (x, y) = 앞 프레임 좌표 (col, row)

조작:
  - 왼쪽(앞 프레임)에 N_POINTS 번 클릭  → 빨간 번호 표시
  - 오른쪽(뒤 프레임)에 N_POINTS 번 클릭 → 파란 번호 표시
  - 클릭 순서가 대응 순서: 1번 ↔ 1번, 2번 ↔ 2번, ...
  - 창을 닫으면(X 버튼) 해당 쌍 저장 후 다음 쌍으로 이동
  - 클릭 취소: 오른쪽 버튼 클릭으로 마지막 점 삭제

팁: 코너, 텍스처 경계, 창문 모서리 등 선명한 특징점을 클릭하면
    DLT 잔차가 줄어들어 채점 정확도가 높아집니다.
"""
import json, os, sys

import numpy as np
import cv2

# matplotlib 백엔드 설정 (Windows: TkAgg 또는 Qt5Agg)
import matplotlib
try:
    matplotlib.use('TkAgg')
except Exception:
    pass  # 기본 백엔드 사용
import matplotlib.pyplot as plt

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)

FRAMES_DIR = os.path.join(ROOT, 'data', 'frames', 'set1_take4')
OUT_PATH   = os.path.join(ROOT, 'data', 'checkpoints.json')

PAIRS = [
    ('0-1', 'frame_000.jpg', 'frame_001.jpg'),
    ('1-2', 'frame_001.jpg', 'frame_002.jpg'),
]
N_POINTS = 5   # 쌍당 대응점 수 (최소 4, 권장 5~8)


# ── DLT 헬퍼 ─────────────────────────────────────────────────────────────────
def _compute_H_dlt(pts_src, pts_dst):
    """NumPy DLT로 H 계산 (src/pano/homography.py 재사용)."""
    from src.pano.homography import dlt, reproj_error
    H = dlt(np.array(pts_src), np.array(pts_dst))
    errs = reproj_error(H, np.array(pts_src), np.array(pts_dst))
    return H, errs


# ── 클릭 수집 ─────────────────────────────────────────────────────────────────
def collect_pair(key, path_a, path_b):
    """
    두 프레임을 나란히 띄우고 사용자 클릭으로 대응점을 수집한다.

    Returns
    -------
    list of [x, y, x', y'] or None (충분한 점이 없으면)
    """
    img_a = cv2.cvtColor(cv2.imread(path_a), cv2.COLOR_BGR2RGB)
    img_b = cv2.cvtColor(cv2.imread(path_b), cv2.COLOR_BGR2RGB)
    if img_a is None or img_b is None:
        print(f"  오류: 프레임 로드 실패 ({path_a}, {path_b})")
        return None

    pts_l, pts_r = [], []   # 왼쪽(앞 프레임), 오른쪽(뒤 프레임) 클릭 좌표

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(18, 7))
    ax_l.imshow(img_a); ax_l.axis('off')
    ax_r.imshow(img_b); ax_r.axis('off')
    fig.suptitle(
        f'[{key}]  왼쪽·오른쪽 각 {N_POINTS}개 클릭 → 창 닫기(X)로 저장  '
        f'| 오른쪽 버튼 = 마지막 점 취소',
        fontsize=11, y=0.995
    )

    def _refresh_title():
        ax_l.set_title(
            f'{os.path.basename(path_a)}  [{len(pts_l)}/{N_POINTS}]',
            color='darkred' if len(pts_l) < N_POINTS else 'darkgreen'
        )
        ax_r.set_title(
            f'{os.path.basename(path_b)}  [{len(pts_r)}/{N_POINTS}]',
            color='darkblue' if len(pts_r) < N_POINTS else 'darkgreen'
        )
        fig.canvas.draw_idle()

    _refresh_title()

    def on_click(event):
        if event.xdata is None or event.ydata is None:
            return
        x, y = event.xdata, event.ydata

        if event.button == 3:   # 오른쪽 버튼: 마지막 점 취소
            if event.inaxes == ax_l and pts_l:
                pts_l.pop()
                ax_l.cla(); ax_l.imshow(img_a); ax_l.axis('off')
                for n, (px, py) in enumerate(pts_l, 1):
                    ax_l.plot(px, py, 'r+', ms=14, mew=2)
                    ax_l.text(px + 6, py - 6, str(n), color='red',
                              fontsize=10, fontweight='bold')
            elif event.inaxes == ax_r and pts_r:
                pts_r.pop()
                ax_r.cla(); ax_r.imshow(img_b); ax_r.axis('off')
                for n, (px, py) in enumerate(pts_r, 1):
                    ax_r.plot(px, py, 'b+', ms=14, mew=2)
                    ax_r.text(px + 6, py - 6, str(n), color='blue',
                              fontsize=10, fontweight='bold')
            _refresh_title()
            return

        if event.button != 1:
            return

        if event.inaxes == ax_l and len(pts_l) < N_POINTS:
            pts_l.append([x, y])
            n = len(pts_l)
            ax_l.plot(x, y, 'r+', ms=14, mew=2)
            ax_l.text(x + 6, y - 6, str(n), color='red',
                      fontsize=10, fontweight='bold')
        elif event.inaxes == ax_r and len(pts_r) < N_POINTS:
            pts_r.append([x, y])
            n = len(pts_r)
            ax_r.plot(x, y, 'b+', ms=14, mew=2)
            ax_r.text(x + 6, y - 6, str(n), color='blue',
                      fontsize=10, fontweight='bold')

        _refresh_title()

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show(block=True)   # 창을 닫을 때까지 블로킹

    if len(pts_l) < 4 or len(pts_r) < 4:
        print(f"  경고: [{key}] 왼쪽={len(pts_l)}, 오른쪽={len(pts_r)}개. "
              "최소 4개씩 필요 → 이 쌍 건너뜀.")
        return None

    if len(pts_l) != len(pts_r):
        n = min(len(pts_l), len(pts_r))
        print(f"  경고: [{key}] 좌우 점 수 불일치 — {n}개로 맞춤.")
        pts_l, pts_r = pts_l[:n], pts_r[:n]

    # DLT 품질 확인
    try:
        H, errs = _compute_H_dlt(pts_l, pts_r)
        print(f"  [{key}] DLT 재투영 오차: "
              f"평균={errs.mean():.2f}px  최대={errs.max():.2f}px")
        if errs.max() > 5.0:
            print("  ⚠️  최대 오차 > 5px — 클릭 위치를 다시 확인하세요.")
        elif errs.max() > 2.0:
            print("  ⚠️  최대 오차 2~5px — 채점 tol=4px에서 여유 있음.")
        else:
            print("  ✅  재투영 오차 ≤ 2px — 양호.")
    except Exception as e:
        print(f"  경고: DLT 계산 실패 ({e}). 저장은 계속.")

    # [[x, y, x', y'], ...] 형식으로 변환
    correspondences = [[float(xa), float(ya), float(xb), float(yb)]
                       for (xa, ya), (xb, yb) in zip(pts_l, pts_r)]
    return correspondences


# ── 메인 ─────────────────────────────────────────────────────────────────────
def main():
    # 기존 checkpoints.json 로드 (있으면 덮어쓰기 아닌 업데이트)
    checkpoints = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, 'r', encoding='utf-8') as f:
            checkpoints = json.load(f)
        print(f"기존 checkpoints.json 로드: {list(checkpoints.keys())}")

    for key, fname_a, fname_b in PAIRS:
        path_a = os.path.join(FRAMES_DIR, fname_a)
        path_b = os.path.join(FRAMES_DIR, fname_b)

        if not os.path.exists(path_a) or not os.path.exists(path_b):
            print(f"[{key}] 프레임 파일 없음 ({fname_a}, {fname_b}) → 건너뜀")
            continue

        print(f"\n[{key}] 대응점 수집 시작 — 창이 열리면 클릭하세요.")
        result = collect_pair(key, path_a, path_b)

        if result is not None:
            checkpoints[key] = result
            print(f"  [{key}] {len(result)}개 대응점 저장.")

    # 저장
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(checkpoints, f, indent=2)

    print(f"\n✅  저장 완료: {OUT_PATH}")
    for k, v in checkpoints.items():
        print(f"  {k}: {len(v)}개 대응점")


if __name__ == '__main__':
    main()
