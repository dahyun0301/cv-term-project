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

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고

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

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고

---

## 2026-12-13 — E1 재설계: 강의 버전 베이스라인 + 7개 개선 플래그, E1a/E1b 실험

**요청**: SIFT 기본값을 "강의 버전"(모든 개선 OFF)으로 재설정하고, 7개 개선 사항을 각각 플래그(①rotate_grid, ②subpixel, ③filter_kps, ④trilinear, ⑤multi_ori, ⑥clip_desc, ⑦upsample)로 분리. E1a(Harris vs SIFT, 최종 플래그)와 E1b(강의 버전 베이스라인) 실험 실행.

**생성·수정된 파일**:
- `src/pano/sift_detect.py` — `subpixel`, `filter_kps` 플래그 추가, `_upsample2x()` 추가, `_find_extrema_with_info()` 플래그 분기
- `src/pano/sift_desc.py` — `rotate_grid`, `trilinear`, `multi_ori`, `clip_desc` 플래그 추가; `harris_sift()` 추가; `sift()` 7개 플래그 모두 지원; `_assign_oris_multi()` → 3개 반환값(xy, angles, sigmas)으로 변경
- `experiments/run.py` — `run_e1a()` (Harris vs SIFT 비교), `run_e1b()` (베이스라인 + ablation 스캐폴딩), `get_reference_H()` 추가
- `results/E1a/` — summary.txt, results.csv, 매칭 시각화 이미지
- `results/E1b/` — baseline.txt, baseline.csv

**E1a 결과** (최종 버전 ①~⑥ 플래그, set1_take4/frame_000):

| 쌍 | 검출기 | kps_a | kps_b | 매칭 | 정답 | precision |
|----|--------|-------|-------|------|------|-----------|
| frame0↔frame1* | SIFT | 5720 | 5624 | 215 | 68 | 31.6% |
| frame0↔frame1* | Harris | 5046 | 4988 | 225 | 75 | 33.3% |
| frame0 vs 1.5x | SIFT | 5720 | 2765 | 690 | 632 | **91.6%** |
| frame0 vs 1.5x | Harris | 5046 | 2223 | 97 | 34 | 35.1% |
| frame0 vs 2.0x | SIFT | 5720 | 1657 | 326 | 255 | **78.2%** |
| frame0 vs 2.0x | Harris | 5046 | 1307 | 31 | 6 | 19.4% |
| frame0 vs 3.0x | SIFT | 5720 | 673 | 103 | 65 | **63.1%** |
| frame0 vs 3.0x | Harris | 5046 | 537 | 23 | 0 | 0.0% |

*인접 프레임 T: OpenCV SIFT+findHomography 추정값 (참고용)

**E1b 강의 버전 베이스라인 결과** (모든 플래그 OFF):

| 조건 | kps_a | kps_b | 매칭 | 정답 | precision |
|------|-------|-------|------|------|-----------|
| 1.5x 축소 | 3100 | 1393 | 732 | 571 | 78.0% |
| 2.0x 축소 | 3100 | 791 | 547 | 244 | 44.6% |
| 3.0x 축소 | 3100 | 348 | 247 | 61 | 24.7% |
| 15deg 회전 | 3100 | 3053 | 187 | 105 | 56.1% |
| 30deg 회전 | 3100 | 2908 | 47 | 1 | 2.1% |
| 90deg 회전 | 3100 | 2951 | 48 | 0 | 0.0% |

**디버그 중 발견·수정한 버그**:
- TypeError: `harris_sift()got an unexpected keyword argument 'subpixel'` — `full_flags` 에 탐색 플래그(subpixel, filter_kps)가 포함돼 있었음. `sift_flags`와 `desc_flags`로 분리해서 수정.

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고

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

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고

---

## 2026-12-13 — E1b 재시작: baseline 재정의, 플래그 분리, 새 baseline 실행

**요청**:
1. `filter_kps` 를 `contrast_kps` (강의: contrast threshold)와 `edge_kps` (논문: Hessian ratio)로 분리
2. contrast threshold를 [0,255] 이미지·n_scales=5 기준으로 보정 (≈4.38)
3. 새 baseline 정의: `rotate_grid=True`, `contrast_kps=True`, 나머지 OFF
4. CLAUDE.md에 E1b 플래그 정의 (강의 vs 논문) 추가
5. 이전 결과 → `results/E1b/exploratory/`로 이동, README 업데이트
6. 새 baseline 6개 조건 평가 + 4가지 진단, `results/E1b/stepwise/step0_baseline/`에 저장

**생성·수정된 파일**:
- `src/pano/sift_detect.py` — `filter_kps` → `contrast_kps` + `edge_kps` 분리, threshold 자동 보정
- `src/pano/sift_desc.py` — `sift()` 시그니처 갱신
- `experiments/run.py` — E1b steps/ablation 재정의 (새 baseline부터)
- `experiments/diag_e1a.py`, `diag_ransac.py`, `diag_e1b_wrongdist.py`, `diag_e1b_baseline.py`, `diag_contrast.py`, `_e1b_step1.py`, `_tol_sweep.py` — 플래그명 일괄 갱신
- `CLAUDE.md` — E1b 플래그 표 추가
- `results/E1b/exploratory/README.md` — 잘못된 baseline 명시
- `results/E1b/stepwise/step0_baseline/diag.txt`, `baseline_matches.csv` — 새 baseline 결과
- `experiments/diag_step0_baseline.py` — 새 baseline 평가 스크립트 (신규)
- `logs/dev_log.md` — 결과 및 예측 비교 기록

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고

---

## 2026-12-13 — contrast_kps 출처 수정, scale 해석 추가, E1b step1(edge_kps) 실행

**요청**:
1. `contrast_kps` 레이블 "강의" → "과제 2.2절 필수(슬라이드 밖)"로 수정 (CLAUDE.md 반영)
2. `diag.txt` scale 해석 추가 — 0.660(63.7%)은 사실상 정확, 문제는 0.758(227쌍=26%)
3. dev_log에 E1b step1(edge_kps) 예측 추가 후 커밋 (실험 전)
4. E1b step1 실행: `edge_kps=True` 추가, 나머지 baseline 그대로
5. ai_log 갱신

**생성·수정된 파일**:
- `CLAUDE.md` — `contrast_kps` 출처 레이블 수정
- `results/E1b/stepwise/step0_baseline/diag.txt` — [scale 해석] 추가
- `logs/dev_log.md` — E1b 1단계 edge_kps 예측 추가
- `experiments/diag_step1_edge.py` — step1 평가 스크립트 (신규)
- `results/E1b/stepwise/step1_edge/diag.txt` — step1 진단 결과
- `results/E1b/stepwise/step1_edge/step1_matches.csv` — 매칭 수치

**step1 주요 결과** (baseline→step1):
- 1.5×: 56.2% → 91.9% (+35.7%p), kp 1515→461 (70% 감소)
- 2.0×: 76.1% → 96.2% (+20.1%p)
- 3.0×: 23.2% → 100.0% (+76.8%p)
- 30°: 74.0% → 96.6% (+22.6%p)

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고


---

## 2026-12-15 — diag_artifacts_v2: A3/B4/C7 재측정

**요청**: 기존 diag_artifacts.py의 A3(cross-correlation 오검출), B4(bbox 대신 y구간), C7(크레인 위치·source map) 세 항목을 재측정. 최종 파노라마는 건드리지 않고 진단만.

**생성된 파일**:
- `scripts/diag_artifacts_v2.py` — 재측정 스크립트 (신규)
- `results/diag_artifacts_v2/A3_shift_and_match_hist.png` — y-band별 lag + inlier 히스토그램
- `results/diag_artifacts_v2/A3_checkpoint_reproj.csv` — 체크포인트 reproj error 표
- `results/diag_artifacts_v2/B4_residual_by_y_band.csv` — y구간별 residual
- `results/diag_artifacts_v2/B4_match_band_hist.png` — 매칭 띠 경계 히스토그램
- `results/diag_artifacts_v2/C7_crane_orig_crop.jpg` — frame000 원본 크레인 crop
- `results/diag_artifacts_v2/C7_crane_canvas_crop.jpg` — canvas warp 크레인 비교
- `results/diag_artifacts_v2/C7_crane_source_map.jpg` — source map 크레인 주변
- `results/diag_artifacts_v2/summary_v2.csv` — 수치 요약

**주요 수치**:
- A3: 18 y-band, lag 0~19 px (mean 3.6 px) — ±40px 제한, 검은픽셀 마스크 적용
- A3 checkpoint: pair 0-1 ckpt2(canvas_y=412, 13.70px), ckpt5(canvas_y=573, 13.45px)가 고오차 → 상단 매칭 희박 구간
- B4: pair 0-1 out-band mean_all=45.47 (outlier 집중), inlier는 안/밖 비슷 (~1.3px)
- C7: 크레인 canvas 좌표 (1162, 501), source_map=0 → frame0 단독 영역

**kept / changed / why**: 보고서 6장 "AI 사용 기록" 참고

**errors found**: 보고서 6장 "AI 사용 기록" 참고
