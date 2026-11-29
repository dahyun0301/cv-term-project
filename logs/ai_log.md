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
