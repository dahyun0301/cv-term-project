# AI 사용 기록 (ai_log.md)

> 형식: `## YYYY-MM-DD — <요청 요약>`

---

## 2026-11-29 — 프로젝트 초기 설정

**요청**: Git 초기화, GitHub private 저장소 생성 및 연결, CLAUDE.md Layout 대로 폴더/빈 파일 생성, requirements.txt · README · dev_log.md · ai_log.md 작성, 첫 커밋 푸시.

**생성된 항목**:
- `.gitignore` (*.mp4, *.mov 포함)
- `requirements.txt`
- `README.md`
- `src/pano/` 아래 모듈 10개 (skeleton only, `raise NotImplementedError`)
- `experiments/run.py`
- `tests/test_placeholder.py`
- `logs/dev_log.md`, `logs/ai_log.md`

**kept / changed / why**: *(학생 작성)*

**errors found**: *(학생 작성)*

---

## 2026-11-29 — filters.py 구현 + OpenCV 교차 검증

**요청**: `gaussian_kernel_1d`, `convolve_separable`, `gaussian_blur`, `gradients(dx/dy/mag/angle)`, `downsample_half` 를 NumPy + reflect-101 패딩으로 구현. `tests/crosscheck_filters.py` 로 cv2.GaussianBlur / cv2.Sobel 비교.

**생성·수정된 파일**:
- `src/pano/filters.py` — 전면 재작성 (5개 공개 함수 + `_apply_1d` 내부 헬퍼)
- `tests/crosscheck_filters.py` — OpenCV 교차 검증 스크립트 신규 생성
- `results/debug/filters_check.png` — 시각적 검증 결과 저장

**교차 검증 결과** (256×256 합성 이미지 기준):

| 항목 | MAE | MaxErr | 판정 |
|------|-----|--------|------|
| GaussianBlur σ=0.5 (ksize=5)  | 8.50e-15 | 5.68e-14 | OK |
| GaussianBlur σ=1.0 (ksize=7)  | 5.21e-14 | 1.71e-13 | OK |
| GaussianBlur σ=1.6 (ksize=11) | 1.74e-14 | 1.42e-13 | OK |
| GaussianBlur σ=2.0 (ksize=13) | 4.11e-14 | 1.99e-13 | OK |
| GaussianBlur σ=3.0 (ksize=19) | 2.57e-14 | 1.71e-13 | OK |
| Sobel dx | 3.38e-14 | 2.27e-13 | OK |
| Sobel dy | 0.00e+00 | 0.00e+00 | OK |
| downsample_half | 0.00e+00 | 0.00e+00 | OK |

오차는 모두 부동소수점 연산 정밀도(~1e-13) 이내 → OpenCV 결과와 사실상 동일.

**kept / changed / why**: *(학생 작성)*

**errors found**: *(학생 작성)*

---

## 2026-12-13 — Harris, SIFT, match NumPy 구현 + E1a/E1b 평가

**요청**: `harris.py`, `sift_detect.py`, `sift_desc.py`, `match.py` NumPy 구현. `tests/eval_e1.py`로 test_pairs E1a/E1b 평가. `results/debug/` 시각화.

**생성·수정된 파일**:
- `src/pano/harris.py` — 구조 텐서 → R = det - k·trace² → NMS (sliding_window_view)
- `src/pano/sift_detect.py` — 가우시안 스케일 공간, DoG, 3D 극값 + 서브픽셀 보정 + 대비/엣지 필터
- `src/pano/sift_desc.py` — 36-bin 방향 할당, 128-dim 기술자 (per-kp sigma, 스케일·회전 불변)
- `src/pano/match.py` — 브루트포스 L2 + ratio test
- `tests/eval_e1.py` — E1a/E1b 평가 스크립트 (우리 구현 vs OpenCV SIFT)
- `results/debug/harris_frame0.jpg`, `sift_frame0.jpg`, `matches_01.jpg`

**E1a/E1b 평가 결과** (set1_take4/frame_000.jpg, 1280x720):

| 실험 | 구현 | 매칭 수 | 정답 수 | precision |
|------|------|---------|---------|-----------|
| E1a downscale x2 | Our SIFT | 380 | 311 | **81.8%** |
| E1a downscale x2 | OpenCV SIFT (참고) | 708 | 670 | 94.6% |
| E1b rotate 30deg | Our SIFT | 1448 | 1383 | **95.5%** |
| E1b rotate 30deg | OpenCV SIFT (참고) | 1878 | 1833 | 97.6% |

**디버그 중 발견·수정한 버그**:
1. 디스크립터 샘플링 sign 오류: cos(-ang) -> cos(+ang) 로 수정 후 E1b 0% -> 95.5%
2. 스케일 불변성: 샘플링 간격을 고정 1px에서 sigma 비례로 변경 후 E1a 4% -> 81.8%
3. sift()에서 mean sigma 대신 per-keypoint sigma 추적 도입

**kept / changed / why**: *(학생 작성)*

**errors found**: *(학생 작성)*
