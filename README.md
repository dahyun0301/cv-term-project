# cv-term-project — 스마트폰 영상 파노라마

스마트폰으로 촬영한 영상에서 프레임을 추출하고, NumPy 기반으로 직접 구현한
SIFT·RANSAC·역방향 warp 파이프라인으로 파노라마를 합성하는 과제입니다.
OpenCV는 영상 입출력, 색 변환, 그리기와 직접 구현한 필터의 cross-check에만 사용하고,
핵심 알고리즘은 NumPy와 numpy.linalg만으로 구현합니다.
([2026-2] Computer Vision 텀 프로젝트, 마감 2026-12-16)

---

## 폴더 구조

```
cv-term-project/
├── src/pano/
│   ├── io.py               # load_gray / load_color
│   ├── filters.py          # Gaussian kernel, 분리형 합성곱, 그래디언트
│   ├── harris.py           # Harris 코너 검출
│   ├── sift_detect.py      # scale space, DoG, 극값 탐지
│   ├── sift_desc.py        # 방향 할당, 128-d 디스크립터, sift()
│   ├── match.py            # ratio test 매칭
│   ├── homography.py       # normalize_points, dlt, ransac, refit_inliers, reproj_error
│   ├── chain.py            # chain_to_reference
│   ├── warp.py             # canvas_shape, inverse_warp, forward_warp
│   ├── blend.py            # compute_alpha_map, alpha_blend
│   └── pipeline.py         # run_panorama
├── experiments/
│   ├── run.py              # E1a~E9 실험 (--exp 옵션)
│   ├── diag_e1b_stepwise.py
│   └── diag_e1b_ablation.py
├── scripts/
│   ├── make_checkpoints_set2.py
│   ├── eval_set2_checkpoints.py
│   ├── viz_e9_set2_inliers.py
│   ├── diag_artifacts.py
│   └── diag_artifacts_v2.py
├── tools/
│   ├── extract_frames.py   # 영상 → 프레임 추출
│   ├── make_checkpoints.py # Set 1 대응점 클릭 도구
│   └── test_pairs.py       # 인터페이스 검증
├── data/
│   ├── frames/
│   │   ├── set1_take4/     # frame_000~002.jpg, manifest.csv, summary.json
│   │   └── set2_take5/     # frame_000~001.jpg, manifest.csv, summary.json
│   ├── raw/videos/         # rename_map.csv (영상 파일은 git-ignore)
│   ├── checkpoints.json         # Set 1 대응점 5점
│   ├── checkpoints_dense.json   # Set 1 대응점 (0-1: 8점, 1-2: 10점)
│   └── checkpoints_set2.json    # Set 2 대응점 5점
├── results/                # E1a~E9, final, debug, diag_artifacts, diag_artifacts_v2, extra
├── logs/
│   ├── dev_log.md
│   └── ai_log.md
└── tests/
    ├── crosscheck_filters.py
    ├── test_warp_blend_chain.py
    └── test_ransac_normalize_refit.py
```

---

## 설치

Python 3.10 이상 권장.

```bash
pip install -r requirements.txt
```

**requirements.txt**

| 패키지 | 최소 버전 |
|---|---|
| numpy | 1.24 |
| opencv-python | 4.8 |
| matplotlib | 3.7 |

---

## 실행 방법

### 프레임 추출

summary.json 기록 기준 설정값으로 추출한 명령어입니다.

```bash
# Set 1 (회전 촬영, overlap=0.6, 1280px)
python tools/extract_frames.py <Set1 영상 경로> \
    --out data/frames/set1_take4 --set 1 --overlap 0.6 --long-side 1280

# Set 2 (이동 촬영, overlap=0.6, 1280px)
python tools/extract_frames.py <Set2 영상 경로> \
    --out data/frames/set2_take5 --set 2 --overlap 0.6 --long-side 1280
```

주요 옵션:

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `--out PATH` | 출력 폴더 | `<영상이름>_frames` |
| `--set {1,2}` | 1=회전촬영, 2=이동촬영 | `1` |
| `--overlap FLOAT` | 목표 overlap 비율 (`--every`와 상호배타) | `0.6` |
| `--every N` | N 프레임마다 1장 추출 (`--overlap`과 상호배타) | — |
| `--long-side INT` | 저장 해상도 긴 쪽 (px) | `1280` |
| `--fmt {jpg,png}` | 출력 포맷 | `jpg` |

### 최종 파노라마 재현

| 세트 | 명령어 | 결과 위치 |
|---|---|---|
| Set 1 (reference=middle) | `python experiments/run.py --exp E8` | `results/E8/pano_middle.jpg` |
| Set 2 | `python experiments/run.py --exp E9` | `results/E9/pano_set2.jpg` |

`results/final/` 은 위 두 파일의 복사본입니다.

### 실험

```bash
python experiments/run.py --exp <실험이름>
```

| 실험 | 내용 | 결과 위치 |
|---|---|---|
| E1a | Harris vs SIFT, 다운스케일(1.5×/2×/3×) 조건 비교 | `results/E1a/baseline/` (보고서 표), `results/E1a/final/` |
| E1b | baseline → ori_gauss → edge_kps → subpixel 단계별 추가 + ablation | `results/E1b/stepwise/`, `results/E1b/ablation/` |
| E2 | ratio=off/0.6/0.75/0.9 비교 | `results/E2/e2_ratio.csv` |
| E3 | 4-pt DLT vs inlier refit × 점 정규화 on/off | `results/E3/e3_homography.csv` |
| E4 | RANSAC n_iter(20/100/500) × τ(1/3/10 px) 그리드, 10회 반복 | `results/E4/e4_ransac.csv` |
| E5 | forward/inverse × nearest/bilinear, hole 비교 | `results/E5/e5_warp.csv` |
| E6 | blend band 0/10/50/200/whole 비교 | `results/E6/e6_blend.csv`, `results/E6/pano_band*.jpg` |
| E7 | 프레임 간격 5/15/30/60 비교 (※아래 주의 참고) | `results/E7/e7_interval.csv` |
| E8 | reference frame first vs middle 비교 | `results/E8/e8_ref.csv`, `pano_first.jpg`, `pano_middle.jpg` |
| E9 | Set 2 parallax 환경 평가 | `results/E9/e9_pairs.csv`, `pano_set2.jpg` |

> **E7 주의**: `run.py`가 추출된 프레임 폴더를 사용하지 않고 원본 영상을
> `data/raw/videos/set1_take4.MOV`에서 직접 읽어 N=5/15/30/60 간격으로 프레임을 뽑습니다.
> 실행 전에 원본 영상 파일을 해당 경로에 복사해 두어야 합니다.

### 보조 CSV 재현

| 파일 | 명령어 |
|---|---|
| `results/extra/svd_condition.csv` | `python experiments/gen_svd_condition.py` |
| `results/extra/contrast_threshold.csv` | `python experiments/gen_contrast_threshold.py` |

`svd_condition.csv`: 합성 20점 데이터(seed=42, H_true 고정)로 normalize ON/OFF × 노이즈 3단계에서 s1/s8(유효 조건수), SVD·AᵀA의 H 오차·재투영 오차를 비교합니다. `compare_svd_vs_ata.py`와 같은 계산이며 결과를 파일로 저장합니다.

`contrast_threshold.csv`: frame_000에서 contrast threshold 보정 전(0.03, Lowe 원본) / 보정 후(≈4.38, [0,255] 범위·n_scales=5 보정) 조건별 키포인트 수를 기록합니다. 현재 코드 기준 보정 전 7070개, 보정 후 1515개입니다.

### Set 2 체크포인트 대응점 오차 계산

```bash
# 1단계: 대응점 클릭 (창에서 frame_000·frame_001 각 5점 클릭, 창 닫기로 저장)
python scripts/make_checkpoints_set2.py

# 2단계: reprojection error 계산
python scripts/eval_set2_checkpoints.py
```

결과:
- `results/E9/set2_checkpoint_error.csv` — 5점 각각의 reproj error + mean / max
- `results/E9/set2_checkpoint_error.jpg` — frame_001 위에 클릭 점·예측 점·연결선

---

## 파이프라인

### 최종 설정값

| 파라미터 | 값 | 출처 (run.py 행) |
|---|---|---|
| ratio (ratio test) | 0.75 | `RATIO_DEFAULT` |
| RANSAC n_iter | 500 | `RANSAC_ITERS` |
| RANSAC τ | 3.0 px | `RANSAC_TAU` |
| normalize | True | ransac() 기본값 |
| refit | True | ransac() 기본값 |
| blend band | 50 px | `BLEND_BAND` |
| warp 방식 | inverse bilinear | run_panorama 기본값 |
| reference frame | middle (index 1 of 3) | E8 결과 기준 |

**SIFT 최종 플래그**: `rotate_grid=True`, `contrast_kps=True`, `ori_gauss=True`, `edge_kps=True`, `subpixel=True`

### 실험별 RANSAC 실제 전달값

ransac() 기본값 (`homography.py`): `n_iter=500, tau=3.0, normalize=True, refit=True`

| 실험 | 행 | n_iter | τ (px) | normalize | refit |
|---|---|---|---|---|---|
| E1a | — | ransac 미호출 (checkpoints.json → DLT) | | | |
| E1b | — | ransac 미호출 | | | |
| E2 | 474 | 2000 | 3.0 | True | False |
| E3 | 562 | 500 | 3.0 | 조건별 | 조건별 |
| E4 | 645 | 20 / 100 / 500 | 1 / 3 / 10 | True | False |
| E5 | — | ransac 직접 호출 없음 | | | |
| E6 | run_panorama 경유 | 500 | 3.0 | True | True |
| E7 | 1121 | 500 | 3.0 | True (기본) | True (기본) |
| E8 | 1240 + run_panorama | 500 | 3.0 | True (기본) | True (기본) |
| E9 | 1350 + run_panorama | 500 | 3.0 | True (기본) | True (기본) |

### 단계별 함수

| 단계 | 파일 | 함수 |
|---|---|---|
| 프레임 로드 | `src/pano/pipeline.py` | `cv2.imread`, `cv2.cvtColor` |
| Gaussian 블러 | `src/pano/filters.py` | `gaussian_kernel_1d`, `convolve_separable`, `gaussian_blur` |
| Scale space 구축 | `src/pano/sift_detect.py` | `build_scale_space` |
| DoG 계산 | `src/pano/sift_detect.py` | `dog` |
| 극값 탐지 | `src/pano/sift_detect.py` | `find_extrema` |
| 방향 할당 | `src/pano/sift_desc.py` | `assign_orientations` |
| 디스크립터 계산 | `src/pano/sift_desc.py` | `describe` |
| Ratio test 매칭 | `src/pano/match.py` | `ratio_test_match` |
| 점 정규화 | `src/pano/homography.py` | `normalize_points` |
| DLT Homography | `src/pano/homography.py` | `dlt` |
| RANSAC + refit | `src/pano/homography.py` | `ransac`, `refit_inliers` |
| H 체인 | `src/pano/chain.py` | `chain_to_reference` |
| 역방향 warp | `src/pano/warp.py` | `canvas_shape`, `inverse_warp` |
| 블렌딩 | `src/pano/blend.py` | `compute_alpha_map`, `alpha_blend` |

---

## 데이터

### 프레임

경로: `data/frames/<세트>_<테이크>/frame_NNN.jpg`

git으로 관리되는 프레임:

| 디렉토리 | 프레임 수 | 해상도 | 촬영 방식 |
|---|---|---|---|
| `set1_take4/` | 3장 (000–002) | 1280×720 | 회전 (set=1) |
| `set2_take5/` | 2장 (000–001) | 1280×720 | 이동 (set=2) |

각 디렉토리에 `summary.json`, `manifest.csv` 포함.

### 대응점 (Checkpoint)

| 파일 | 내용 |
|---|---|
| `data/checkpoints.json` | Set 1 인접 쌍별 5점 (보고서의 check point) |
| `data/checkpoints_dense.json` | Set 1 (0-1: 8점, 1-2: 10점, E1a 매칭 채점용) |
| `data/checkpoints_set2.json` | Set 2 pair 0-1, 5점 |

형식:

```json
{
  "0-1": [[x, y, x_prime, y_prime], ...],
  "1-2": [[x, y, x_prime, y_prime], ...]
}
```

`(x, y)` = 앞 프레임 좌표 (col, row), `(x', y')` = 뒤 프레임 좌표.

### 원본 영상

원본 영상: https://drive.google.com/drive/folders/1KCAG4ClTVd-iJXv66CBP8JzkkwBRZ0Ts

- Set 1: set1_take4.MOV
- Set 2: set2_take5.MOV

E7을 실행하려면 set1_take4.MOV를 data/raw/videos/에 넣어야 한다.

---

## 라이브러리 사용 범위

### src/pano/ 내 OpenCV 호출 (전체)

| 파일 | 행 | 호출 | 용도 |
|---|---|---|---|
| `io.py` | 9, 16 | `cv2.imread` | 프레임 로드 |
| `pipeline.py` | 68 | `cv2.imread(p)` | 프레임 로드 |
| `pipeline.py` | 72 | `cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)` | 그레이스케일 변환 |

`filters.py`, `sift_detect.py`, `sift_desc.py`, `match.py`, `homography.py`, `chain.py`, `warp.py`, `blend.py`에 `cv2.` 호출 없음.

### cross-check 용도

`tests/crosscheck_filters.py`에서 직접 구현한 Gaussian blur와 gradient를 `cv2.GaussianBlur`, `cv2.Sobel`과 비교합니다. 파이프라인과 실험 결과에는 쓰이지 않습니다.
과제에서 제공한 `tools/extract_frames.py`와 `tools/test_pairs.py`도 내부에서 OpenCV를 사용합니다.

---

## 참고문헌

- Lowe, D. G. (2004). Distinctive image features from scale-invariant keypoints. *IJCV*, 60(2), 91–110.
- Brown, M., & Lowe, D. G. (2002). Invariant features from interest point groups. *BMVC*.
- Hartley, R. I. (1997). In defense of the eight-point algorithm. *TPAMI*, 19(6), 580–593.
- Brown, M., & Lowe, D. G. (2007). Automatic panoramic image stitching using invariant features. *IJCV*, 74(1), 59–73.
