window rotation과 contrast threshold가 빠진 잘못된 baseline 기반 결과.

강의 슬라이드와 과제 PDF 2.2절("a 16×16 window turned to that orientation", "26-neighbor extrema above a contrast threshold")을 재확인한 결과, 초기 baseline에 rotate_grid=True와 contrast_kps=True가 누락되어 있었다. 이 폴더의 모든 결과(diag_baseline.txt, step1_rotate_grid.csv, baseline.*, e1b_all.csv, e1b_summary.txt, s7_final_*.jpg)는 잘못된 baseline을 기반으로 한 탐색용 실행이다.

강의 버전의 실패 원인을 분석하지 않고, 원 논문에서 강의에 없는 기능 7개를 예측 없이 한꺼번에 누적 추가해 본 탐색용 실행도 포함한다. 이후 베이스라인 진단 결과를 근거로 기능별 추가 여부를 하나씩 판단해 다시 실행한다(results/E1b/stepwise/). 보고서의 E1b 개선 결과는 stepwise 결과를 사용한다.
