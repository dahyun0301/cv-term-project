# 개발 일지 (dev_log.md)

> 형식: `## YYYY-MM-DD — <주제>`  
> 각 항목: **예측 → 실험 → 결과 → 변경사항**

---

## 2026-11-29 — 프로젝트 초기 설정

**작업**: Git 저장소 초기화, 폴더 구조 생성, GitHub private 저장소 연결.

**다음 단계**: `src/pano/filters.py` 가우시안 커널 & 콘볼루션 구현부터 시작.

---

## 2026-11-29 — filters.py 구현

**예측**: *(다음 세션에서 작성)*

**결과**: `gaussian_kernel_1d` / `convolve_separable` / `gaussian_blur` / `gradients` / `downsample_half` 구현 완료.  
OpenCV 교차 검증에서 최대 오차 ~2e-13 (부동소수점 한계 이내) → 정상.

**다음 단계**: `src/pano/harris.py` Harris 코너 검출 구현.

---

## 2026-12-13 — Harris, SIFT, match 구현

**예측**: *(학생 작성 — 비워둠)*

**결과**:
- Harris: 구조 텐서 → R = det - k*trace^2 → NMS. frame0에서 3181개 코너 검출.
- SIFT: 4옥타브 × 5스케일 스케일 공간, DoG 극값(서브픽셀 보정, 대비/엣지 필터), 36-bin 방향 할당, 128-dim 기술자. frame0에서 5720개 키포인트.
- match: 브루트포스 L2 + ratio=0.75 비율 테스트.

**발견·수정한 버그 (dev_log용)**:

증상 1: E1b(30도 회전) precision 0.0%
원인: _describe_multi에서 cos(-ang) 사용 -> 샘플링 방향이 반대
수정: cos(+ang) 으로 변경
효과: E1b 0% -> 95.5%

증상 2: E1a(2x 다운스케일) precision 4.3%
원인: 디스크립터 샘플링 간격 고정 1px -> sigma에 무관하게 같은 픽셀 범위만 봄
수정: 샘플링 간격을 sigma에 비례(x_samp = cx + s * ...)하도록 변경
효과: E1a 4% -> 81.8%

**최종 E1a/E1b 결과**:
- E1a downscale x2: 380 matches, 311 correct, precision 81.8% (OpenCV 94.6%)
- E1b rotate 30deg: 1448 matches, 1383 correct, precision 95.5% (OpenCV 97.6%)

**다음 단계**: homography.py (normalize_points, DLT, RANSAC)

---

## 2026-12-13 — E1 재설계: 강의 버전 베이스라인 + 7개 플래그

**예측**: *(학생 작성 — 비워둠)*

**결과**:
- sift_detect.py: subpixel/filter_kps 플래그 추가, 기본값 False(강의 버전)
- sift_desc.py: rotate_grid/trilinear/multi_ori/clip_desc 플래그 추가, harris_sift() 추가
- E1a 실행 완료: SIFT가 모든 축소 쌍에서 Harris를 압도 (3× 축소 63.1% vs 0.0%)
- E1b 강의 버전 베이스라인: 1.5× 78.0%, 2× 44.6%, 3× 24.7%, 30° 2.1%, 90° 0.0%

**수정한 버그**:
증상: E1a TypeError — harris_sift()가 subpixel 인수를 받지 못함
원인: full_flags에 sift() 전용 플래그(subpixel, filter_kps)가 포함됨
수정: sift_flags(전체)와 desc_flags(기술자만)로 분리
효과: E1a 정상 실행

**다음 단계**: E1b 개선 플래그 순서 결정 (베이스라인 결과 확인 후 학생이 결정)
