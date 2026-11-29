# CV Term Project — Smartphone Video Panorama

**Course**: [2026-2] Computer Vision  
**Deadline**: 2026-12-16 23:59 KST  
**Constraint**: Core pipeline implemented in **NumPy only** (no OpenCV warp/stitch/feature APIs)

## Overview

스마트폰으로 촬영한 동영상에서 프레임을 추출해 파노라마 이미지를 만드는 파이프라인을 NumPy만으로 구현합니다.  
Harris 코너 검출, SIFT 특징 기술자, RANSAC 호모그래피 추정, 역방향 왜핑, 블렌딩 순서로 진행합니다.

## Video Data

동영상 파일(.mp4/.mov)은 git-ignore 처리되어 있습니다.  
영상 다운로드 링크: *(추후 업데이트)*

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Frame Extraction

```bash
python tools/extract_frames.py --video <path_to_video> --out data/set1_frames --fps 1
```

## Running Experiments

```bash
python experiments/run.py --exp E1a   # Harris vs SIFT
python experiments/run.py --exp E2    # ratio test sweep
# ...E1b, E3, E4, E5, E6, E7, E8, E9
```

## Project Structure

```
src/pano/           각 처리 단계별 모듈 (NumPy 구현)
  io.py             프레임 로드 (gray / color)
  filters.py        가우시안 커널, 콘볼루션, 그래디언트
  harris.py         Harris 코너 검출
  sift_detect.py    스케일 공간, DoG, 극값 탐색
  sift_desc.py      방향 추정 (36-bin), 기술자 (128-dim)
  match.py          비율 테스트 매칭
  homography.py     점 정규화, DLT, RANSAC, 재적합, 재투영 오차
  chain.py          참조 프레임으로 체인 연결
  warp.py           역방향 왜핑 (최근접/쌍선형)
  blend.py          알파 블렌딩 (밴드 너비)
  pipeline.py       전체 파노라마 파이프라인
experiments/run.py  실험 실행 (--exp 플래그)
results/            실험 통계(.json/.csv) + 그래프(.png)
tests/              검증 테스트 (OpenCV 교차 검증 포함)
tools/              교수 제공 도구 (수정 금지)
logs/               개발 일지 및 AI 사용 기록
```

## Allowed / Forbidden Libraries

**허용**: `numpy`, `numpy.linalg`, `cv2.imread/imwrite/cvtColor/line/circle`, `matplotlib`  
**금지** (파이프라인 내): `cv2.findHomography`, `cv2.warpPerspective`, `cv2.warpAffine`, `cv2.remap`,  
`cv2.BFMatcher`, `cv2.FlannBasedMatcher`, `cv2.SIFT_create`, `cv2.cornerHarris`,  
`cv2.goodFeaturesToTrack`, `cv2.GaussianBlur`, `cv2.Sobel`, `cv2.resize`, `cv2.Stitcher`,  
`scipy.ndimage` 필터, `skimage` 특징 함수
