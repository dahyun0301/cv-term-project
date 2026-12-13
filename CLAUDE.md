# CV Term Project — Smartphone Video Panorama (NumPy from scratch)

Deadline: 2026-12-16 23:59 KST. Course: [2026-2] Computer Vision.
Repository: `cv-term-project` (local folder and GitHub repo share this name; private until submission).
Videos (.mp4/.mov) are git-ignored and shared via a cloud link in README.
The student must be able to explain every line. Prefer clear, commented code over clever code.
Communicate with the student in Korean.

## Hard rules (grading depends on these)
- Core steps are implemented in **NumPy only**.
- Allowed libraries: image/video I/O, color conversion, drawing (cv2.imread/imwrite/cvtColor/line/circle, matplotlib),
  linear algebra (numpy.linalg).
- **Forbidden in the pipeline**: cv2.findHomography, cv2.warpPerspective, cv2.warpAffine, cv2.remap, cv2.BFMatcher,
  cv2.FlannBasedMatcher, cv2.SIFT_create, cv2.cornerHarris, cv2.goodFeaturesToTrack, cv2.GaussianBlur,
  cv2.Sobel, cv2.resize, cv2.Stitcher, scipy.ndimage filters, skimage feature functions.
  These may be used **only** inside `tests/` or files named `crosscheck_*.py` to verify our own result.
- Do not modify `tools/extract_frames.py` or `tools/test_pairs.py` (provided by the instructor).
- If code is adapted from any outside source, add a comment with the source URL. Never copy verbatim.

## Interfaces (must match tools/test_pairs.py)
- Detector + descriptor return `xy: (N, 2) float64` in **(x, y)** order (column, row) and `desc: (N, 128) float32`.
- Matcher returns `matches: (K, 2) int` index pairs `(i into A, j into B)`.
- Homography maps A → B: `p_B ~ H @ [x, y, 1]`.
- Frames: `data/set1_frames/frame_000.jpg ...` as produced by extract_frames.py.
- Check points: `data/checkpoints.json`, `{"0-1": [[x, y, x', y'], ...], ...}`, (x, y) in the earlier frame.

## Layout
```
src/pano/        one function per step
  io.py            load gray/color frames
  filters.py       gaussian kernel, convolution, gradients (own implementation)
  harris.py        detect_harris
  sift_detect.py   build_scale_space, dog, find_extrema
  sift_desc.py     orientation (36-bin), describe (16x16, 4x4x8, unit norm)
  match.py         ratio_test_match
  homography.py    normalize_points, dlt, ransac, refit_inliers, reproj_error
  chain.py         chain_to_reference
  warp.py          inverse_warp (nearest/bilinear), forward_warp
  blend.py         alpha_blend (band width)
  pipeline.py      run full panorama
experiments/run.py   `python experiments/run.py --exp E1a` ... E9 (one flag per experiment)
results/<EXP>/       stats (.json/.csv) + figures (.png); every number in the report comes from here
tests/               sanity tests and OpenCV cross-checks
logs/dev_log.md      dated log: what failed, what changed (goes into the report)
logs/ai_log.md       AI-use record (goes into the report)
```

## E1b SIFT 플래그 정의

**강의 버전 베이스라인** (둘 다 ON, 나머지 OFF):
- `rotate_grid=True`  — 강의: 16×16 격자를 dominant orientation만큼 회전
- `contrast_kps=True` — 과제 2.2절 필수(슬라이드 밖): |DoG| < threshold 인 약한 키포인트 제거 (26-neighbor 극값 필터)

**논문 추가 플래그** (Lowe 2004 등, 강의 미포함):
| 플래그 | 설명 |
|---|---|
| `subpixel`   | ② Brown & Lowe 2002: 테일러 2차 전개로 극값 위치 정밀화 |
| `edge_kps`   | ③ Lowe 2004 §4: Hessian 비율로 엣지 위 키포인트 제거 |
| `ori_gauss`  | ⑤a Lowe 2004 §5: 방향 히스토그램 Gaussian 가중 (sigma=1.5×kp_sigma) |
| `trilinear`  | ④ Lowe 2004 §6.1: 삼선형 보간 + Gaussian 가중 |
| `multi_ori`    | ⑤b Lowe 2004 §5: 복수 dominant orientation (80% 이상 모든 피크) |
| `ori_parabola` | ⑤c Lowe 2004 §5: 파라볼라 보간으로 dominant orientation sub-bin 정밀화 |
| `clip_desc`  | ⑥ Lowe 2004 §6.1: 디스크립터 값 0.2 클리핑 후 재정규화 |
| `upsample`   | ⑦ Lowe 2004 §3.3: 첫 옥타브 2× 업샘플 |

## Experiments
Each experiment: fixed random seed, writes stats + at least one figure to `results/<EXP>/`.
Before running a new experiment, remind the student to write a **prediction** in `logs/dev_log.md` first.
E1a Harris vs SIFT (adjacent frames + 1.5/2/3x downscaled via test_pairs) · E1b SIFT improvements one at a time
+ ablation (downscaled + rotated 15/30/90) · E2 ratio off/0.6/0.75/0.9 · E3 4-pt vs inlier refit × normalization
(check points) · E4 RANSAC iters 20/100/500 × tau 1/3/10, 10 runs · E5 forward/inverse × nearest/bilinear, holes ·
E6 blend band 0/10/50/200/whole · E7 frame interval 5/15/30/60 · E8 reference first vs middle · E9 Set 2 parallax.

## Working rules for Claude
- Build one step at a time. After each step, produce a visual check (points drawn, match lines, warped overlay)
  saved under `results/debug/`, and explain in Korean what the student should look for.
- After each work session, append to `logs/ai_log.md`: date, what was asked, what was generated,
  and leave a "kept / changed / why" and "errors found" line for the student to fill in.
- When something fails and gets fixed, append a dated entry to `logs/dev_log.md` (symptom → change → effect).
- Prefer vectorized NumPy, but keep it readable.
