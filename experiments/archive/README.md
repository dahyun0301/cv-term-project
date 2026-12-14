# experiments/archive/

A안 채택 후 더 이상 사용하지 않는 진단·보조 스크립트 보관소.
현재 진단은 `experiments/diag_e1b_stepwise.py --step 0|1|2` 하나로 통합됐다.

## 파일 목록

| 파일 | 분류 | 용도 |
|------|------|------|
| `diag_step0_baseline.py` | 통합됨 | step0 baseline 단독 진단 → `--step 0` 으로 통합 |
| `diag_step1_ori_gauss.py` | 통합됨 | step1 ori_gauss 비교 진단 → `--step 1` 으로 통합 |
| `diag_step2_edge_kps.py` | 통합됨 | step2 edge_kps 비교 진단 → `--step 2` 으로 통합 |
| `diag_step1_edge.py` | 폐기 순서 | edge_kps가 step1이었던 구 순서 (B안 탐색 중 폐기) |
| `diag_step2_subpixel.py` | 폐기 순서 | subpixel이 step2였던 구 순서 |
| `diag_step3_ori_gauss.py` | 폐기 순서 | ori_gauss가 step3이었던 구 순서 |
| `diag_step3_ds.py` | 폐기 순서 | downscale 진단이 step3이었던 구 순서 |
| `_e1b_step1.py` | 폐기 순서 | 구 step1 실행·보고 묶음 |
| `_step1_report.py` | 일회용 | step1 결과 간이 보고 (일회용) |
| `_tol_sweep.py` | 일회용 | 허용오차 스윕 실험 (일회용) |
| `_diag_ng_breakdown.py` | 일회용 | 오답 세분화 헬퍼 (step2 diag에 통합됨) |
| `diag_ambiguous_recheck.py` | 일회용 | ori 애매함 재확인 (일회용) |
| `diag_contrast.py` | 일회용 | 저대비 키포인트 진단 (일회용) |
| `diag_dense_ckpt.py` | 일회용 | dense checkpoint 잔차 진단 (일회용) |
| `diag_e1b_wrongdist.py` | 일회용 | 잘못된 거리 계산 디버깅 (버그 수정 후 불필요) |
| `diag_extra_rot_ds.py` | 일회용 | 추가 회전·축소 조건 진단 (일회용) |
| `diag_ransac.py` | 일회용 | RANSAC 개별 진단 (일회용) |
| `fix_dense_ckpt.py` | 일회용 | dense checkpoint 클릭 도구 (일회용) |
| `diag_e1b_baseline.py` | 구버전 | round3 이전 baseline 진단 (gradient 버그 있던 버전) |
| `diag_e1a.py` | 보류 | E1a 진단 — 최종 SIFT 확정 후 재실행 예정 |
| `run_e1a_baseline.py` | 보류 | E1a 베이스라인 실행기 — 최종 SIFT 확정 후 재실행 예정 |
| `eval_e1.py` | 테스트 | tests/에 있던 E1 평가 스크립트 (crosscheck용) |
