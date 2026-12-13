# E1b 탐색 실행 이력

E1b stepwise 실험은 아래 3라운드에 걸쳐 진행됐다.
각 라운드는 발견된 구현 오류를 수정한 뒤 처음부터 재실행했다.
보고서의 E1b 개선 결과는 **stepwise/** (최종 Round 4, 버그 없음) 에서 가져온다.

| 라운드 | 폴더 | 날짜 | 오류 내용 | 커밋 |
|--------|------|------|-----------|------|
| Round 1 | `round1_no_rotation/` | 2026-12-13 이전 | baseline에 `rotate_grid=False`, `contrast_kps=False` — 강의 슬라이드 항목 누락 | `f63f520` |
| Round 2 | `round2_ori_gauss_on/` | 2026-12-13 | `ori_gauss` Gaussian 가중이 플래그 없이 항상 적용 — 강의 버전 baseline에서 제외해야 함 | `b2f0143` (fix) |
| Round 3 | `round3_gradient_bug/` | 2026-12-13 | orientation histogram과 descriptor의 gradient를 scale_space blurred 이미지가 아닌 원본 이미지에서 계산 | `16fe752` (plan), `f989936` (multi_ori 분리) |
| Round 4 | `../stepwise/` (현재) | 2026-12-13 | 버그 없음 — 모든 오류 수정 후 재실행 | 현재 작업 |

## Round 1: rotate_grid 누락 (`round1_no_rotation/`)
강의 슬라이드 "16×16 window turned to that orientation"과 과제 2.2절 contrast threshold 항목이
초기 baseline에 반영되지 않은 상태. 탐색용으로 7개 플래그를 한꺼번에 누적 추가한 결과도 포함.

## Round 2: ori_gauss 항상 ON (`round2_ori_gauss_on/`)
`_assign_oris_multi`에서 36-bin 방향 히스토그램 Gaussian 가중(`np.exp(...)`)이 플래그 없이
코드에 하드코딩되어 항상 적용됐다. 강의 버전 baseline에서는 OFF가 맞으므로 수정.
결과 파일 없음 (baseline 진단 단계에서 발견·수정, stepwise 미실행).

## Round 3: gradient 원본 이미지 사용 (`round3_gradient_bug/`)
`_assign_oris_multi`와 `_describe_multi`가 Lowe 2004 §5·§6이 명시한
"selected scale의 Gaussian blurred 이미지" 대신 원본 gray 이미지에서 gradient를 계산했다.
또한 orientation 창 반경이 옥타브 좌표가 아닌 원본 좌표로 계산됐다.
