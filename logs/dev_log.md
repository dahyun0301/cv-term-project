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
