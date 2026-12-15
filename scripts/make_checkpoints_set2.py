"""
make_checkpoints_set2.py — Set 2 (set2_take5) 체크포인트 클릭 도구

사용법:
  python scripts/make_checkpoints_set2.py

조작:
  - 왼쪽(frame_000)에 5번, 오른쪽(frame_001)에 5번 클릭
  - 클릭 순서가 대응 순서: 1번↔1번, ...
  - 오른쪽 버튼 = 마지막 점 취소
  - 창을 닫으면 저장

출력:
  data/checkpoints_set2.json  — {"0-1": [[x,y,x',y'], ...]} (5점)
  (기존 checkpoints.json, checkpoints_dense.json 미수정)
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2
import matplotlib
try:
    matplotlib.use('TkAgg')
except Exception:
    pass
import matplotlib.pyplot as plt

ROOT      = os.path.join(os.path.dirname(__file__), '..')
SET2_DIR  = os.path.join(ROOT, 'data', 'frames', 'set2_take5')
OUT_PATH  = os.path.join(ROOT, 'data', 'checkpoints_set2.json')
N_POINTS  = 5

path_a = os.path.join(SET2_DIR, 'frame_000.jpg')
path_b = os.path.join(SET2_DIR, 'frame_001.jpg')
for p in (path_a, path_b):
    assert os.path.exists(p), f"파일 없음: {p}"

img_a = cv2.cvtColor(cv2.imread(path_a), cv2.COLOR_BGR2RGB)
img_b = cv2.cvtColor(cv2.imread(path_b), cv2.COLOR_BGR2RGB)

pts_l, pts_r = [], []

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(20, 7))
ax_l.imshow(img_a); ax_l.axis('off')
ax_r.imshow(img_b); ax_r.axis('off')
fig.suptitle(
    f'[0-1]  왼쪽·오른쪽 각 {N_POINTS}개 클릭 → 창 닫기(X)로 저장  '
    '| 오른쪽 버튼 = 마지막 점 취소',
    fontsize=10, y=0.998
)

def _refresh():
    ax_l.set_title(
        f'frame_000  [{len(pts_l)}/{N_POINTS}]'
        + ('  완료' if len(pts_l) >= N_POINTS else ''),
        color='darkgreen' if len(pts_l) >= N_POINTS else 'darkred'
    )
    ax_r.set_title(
        f'frame_001  [{len(pts_r)}/{N_POINTS}]'
        + ('  완료' if len(pts_r) >= N_POINTS else ''),
        color='darkgreen' if len(pts_r) >= N_POINTS else 'darkblue'
    )
    fig.canvas.draw_idle()

def _redraw(ax, img, pts, color):
    ax.cla(); ax.imshow(img); ax.axis('off')
    for n, (px, py) in enumerate(pts, 1):
        ax.plot(px, py, f'{"r" if color=="red" else "b"}+', ms=14, mew=2)
        ax.plot(px, py, 'o', ms=8, mew=1.5, color=color, fillstyle='none')
        ax.text(px + 6, py - 6, str(n), color=color, fontsize=9, fontweight='bold')

def on_click(event):
    if event.xdata is None or event.ydata is None:
        return
    x, y = event.xdata, event.ydata
    if event.button == 3:
        if event.inaxes == ax_l and pts_l:
            pts_l.pop(); _redraw(ax_l, img_a, pts_l, 'red')
        elif event.inaxes == ax_r and pts_r:
            pts_r.pop(); _redraw(ax_r, img_b, pts_r, 'blue')
        _refresh(); return
    if event.button != 1:
        return
    if event.inaxes == ax_l and len(pts_l) < N_POINTS:
        pts_l.append([x, y])
        n = len(pts_l)
        ax_l.plot(x, y, 'r+', ms=14, mew=2)
        ax_l.plot(x, y, 'o', ms=8, mew=1.5, color='red', fillstyle='none')
        ax_l.text(x + 6, y - 6, str(n), color='red', fontsize=9, fontweight='bold')
    elif event.inaxes == ax_r and len(pts_r) < N_POINTS:
        pts_r.append([x, y])
        n = len(pts_r)
        ax_r.plot(x, y, 'b+', ms=14, mew=2)
        ax_r.plot(x, y, 'o', ms=8, mew=1.5, color='blue', fillstyle='none')
        ax_r.text(x + 6, y - 6, str(n), color='blue', fontsize=9, fontweight='bold')
    _refresh()

fig.canvas.mpl_connect('button_press_event', on_click)
_refresh()
plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show(block=True)

if len(pts_l) < 4 or len(pts_r) < 4:
    print(f"점 부족 (왼쪽={len(pts_l)}, 오른쪽={len(pts_r)}) — 저장하지 않음.")
    sys.exit(1)

n = min(len(pts_l), len(pts_r))
correspondences = [[float(pts_l[i][0]), float(pts_l[i][1]),
                    float(pts_r[i][0]), float(pts_r[i][1])]
                   for i in range(n)]

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
with open(OUT_PATH, 'w', encoding='utf-8') as f:
    json.dump({"0-1": correspondences}, f, indent=2)

print(f"저장: {OUT_PATH}  ({n}점)")
for i, c in enumerate(correspondences, 1):
    print(f"  {i}: ({c[0]:.1f},{c[1]:.1f}) → ({c[2]:.1f},{c[3]:.1f})")
print("\n체크포인트 저장 완료. 이제 아래 명령어로 오차를 계산하세요:")
print("  python scripts/eval_set2_checkpoints.py")
