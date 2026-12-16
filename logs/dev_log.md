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

**예측**: 구현 단계라 별도 예측 없음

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

**예측**: 아래 "E1a 예측", "E1b 강의 버전 예측" 항목 참고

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

---

## 2026-12-13 E1a 예측 (실험 전)

- **인접 프레임 쌍**
    
    두 프레임은 크기가 거의 같고 시점만 조금 다르다. Harris는 이동·회전에 강하므로 같은 corner를 안정적으로 잡을 것이다. 두 detector의 정답 매칭 수는 비슷할 것이다.
    
- **1.5 / 2 / 3배 축소본**
    - Harris: 창 크기가 고정이라 크기 변화에 대응하지 못한다. 사진 size가 감소하면 원본에서 찾은 corner가 축소본에서는 다른 크기가 되어 다시 잡히지 않거나, 잡혀도 고정 크기 window으로 만든 descriptor가 서로 다른 범위의 장면을 담게 된다. 그래서 배율이 커질수록 Harris의 정답 매칭 수가 급격히 줄 것이다. 1.5배는 어느 정도 매칭을 찾을 수 있겠지만 2배부터 크게 떨어지고, 3배에서는 거의 남지 않을 것이다.
    - SIFT: 점마다 scale을 정하므로, 축소본에서도 그만큼 작은 scale에서 같은 점을 찾는다. 다만 축소하면 세밀한 디테일이 사라져 원본의 작은 스케일 점들은 짝을 잃으므로, 정답 매칭 수는 완만하게 줄 것이다.
    
    ⇒ 결론적으로 배율이 클수록 두 detector의 차이가 커지고, 3배에서 차이가 가장 클 것이다.

---

## 2026-12-13 E1b 강의 버전 예측 (실험 전)

- **회전본 (15 / 30 / 90°)**
    
    강의 버전은 기울기 방향 값에서 peak 각도를 빼지만, 4×4 칸 격자는 그대로 가로세로에 고정되어 있다. 사진이 돌아가면 각 칸에 들어가는 픽셀 자체가 바뀌어서 descriptor가 달라진다. 15°에서는 칸들이 대부분 겹쳐서 조금만 떨어지겠지만, 30°에서는 크게 떨어지고, 90°에서는 칸 배치가 완전히 뒤바뀌어 정답 매칭이 거의 없을 것이다.
    
    또 방향 히스토그램이 10° 칸이고 peak를 하나만 쓰기 때문에, peak가 두 개로 비슷한 점은 사진마다 다른 방향을 고를 수 있다. 이런 점들은 회전 각도와 상관없이 일부 실패할 것이다.
    
- **축소본 (1.5 / 2 / 3배)**
    
    강의 버전도 스케일 공간에서 점마다 스케일을 정하고 그 크기에 맞춰 window를 설정하므로, 축소돼도 같은 점을 찾을 수는 있다. 하지만 강의 버전은 key point를 픽셀 단위로만 찾는다. 높은 옥타브의 1픽셀은 원본의 2~4픽셀이라, 매칭이 맞아도 위치 오차가 정답 기준(2px)을 넘을 수 있고, 이 경우 틀린 걸로 채점될 것이다. 따라서 1.5배보다 2배, 3배에서 정답 매칭 수와 precision이 더 많이 떨어질 것이다.
    
- **전체**
    
    저대비 point와 edge 위의 점을 거르지 않아서 불안정한 점이 많이 섞인다. 점 개수는 많지만 precision은 전반적으로 낮을 것이다.
    
    ⇒ 강의 버전의 가장 큰 약점은 회전(특히 30°, 90°)이고, 그다음이 큰 축소 배율에서의 위치 오차일 것이다.

---

## 2026-12-13 — E1a 인접 프레임 7% 원인 분석

**증상**: E1a 인접 프레임(frame0↔frame1) precision이 OpenCV fallback 31.6% → 체크포인트 DLT 7.0%로 급락.

**진단 (5개 항목)**:

1. **매칭 방향**: SIFT 매칭 중앙값 dx=-517.9px ↔ 체크포인트 평균 dx=-516.4px. 방향 자체는 올바름.
2. **H 방향**: H 적용 후 평균 61px, H_inv 적용 후 평균 1116px → H는 frame0→frame1으로 정확.
3. **체크포인트 좌표**: 1280px 해상도, (x,y) 순서 확인. DLT 재투영 오차 평균=0.68px 최대=1.56px → H 자체는 정확.
4. **매칭 분포**: 215개 매칭의 dx 표준편차 std=138.8px. 중앙값은 맞지만 대다수 매칭이 100px 이상 벗어남.
5. **1-2 쌍**: checkpoints.json에 존재하나 현재 E1a에는 미포함.

**원인: OpenCV fallback의 순환 채점**

| 방법 | H 출처 | 결과 |
|------|--------|------|
| OpenCV 31.6% | `cv2.findHomography`가 SIFT 매칭으로 H 추정 | 같은 매칭으로 채점 → 순환, 과대평가 |
| 체크포인트 7% | 직접 클릭한 독립 GT로 H 추정 | SIFT와 무관 → 정직한 precision |

`get_reference_H()`가 SIFT 매칭으로 H를 추정하고, `eval_pair()`가 그 H로 같은 매칭을 채점하는 구조.
H가 처음부터 해당 매칭에 맞게 최적화됐으므로 필연적으로 높게 나옴.

**결론**: 7%는 버그가 아니라 현재 SIFT(ratio=0.75)의 실제 정밀도. 거짓 매칭이 많아 std=138.8px.
향후 E1b 플래그(filter_kps, trilinear, clip_desc 등)로 개선 가능. E1a는 7%를 정직한 베이스라인으로 사용.

**다음 단계**: E1a에 1-2 쌍 추가, E1b 개선 플래그 순서 결정.

---

## 2026-12-13 — dense 체크포인트 품질 검증 및 정제

**배경**: diag_e1a.py에서 H_ckpt(5점)와 H_cv(OpenCV)가 좌상 모서리에서 171px 차이. 원인은 첫 5점이 프레임 오른쪽 절반(x=606~1123)에 편중됐기 때문. → make_checkpoints.py를 10점 도구로 개선 후 재클릭.

**0-1 dense 10점 검증 결과** (diag_dense_ckpt.py):

| 점 | LOO(H10) | H7 예측 | 판정 |
|----|----------|---------|------|
| 4 (768, 108) | 11.93px | 12.51px | 클릭 실수 |
| 6 (660, 500) | 11.62px | 11.85px | 클릭 실수 |
| 8 (625, 612) | 13.54px | 1.89px | 무고 — 4·6이 H10을 오염시킨 피해자 |

잔차 벡터의 구역별 패턴이 무작위(상단 avg +1.4px, 중단 -0.6px, 하단 -0.5px) → **시차가 아닌 클릭 실수**.

**조치**:
- `checkpoints_dense.json`에서 0-1의 4·6번 제거 → 8점으로 갱신
- 8점 DLT 품질: avg_reproj=1.26px, max=2.52px / avg_LOO=2.25px, max=3.33px
- 1-2는 10점 전체 사용: avg_reproj=1.04px, max_LOO=3.05px

**제출용 5점 선택 기준 (checkpoints.json)**:
- 0-1: H8 재투영 오차↓ + 공간 분산↑ → 점 1·3·5·8·10 (bbox=563×525px, avg_reproj=0.77px)
- 1-2: H10 재투영 오차↓ + 공간 분산↑ → 점 3·5·6·8·10 (bbox=655×483px, avg_reproj=0.69px)
- **선택 기준이 SIFT 매칭과 완전히 무관**: H_dense는 직접 클릭한 대응점만으로 추정함. SIFT 검출·기술·매칭 과정과 데이터 공유가 없음. → E1a·E3 채점의 독립성 보장.

**다음 단계**: dense H로 E1a 재실행 (0-1, 1-2 모두).

---

## 2026-12-13 — E1a 결과

**0-1 8점 H LOO**: 평균=2.25px 최대=3.33px (전 점 3.5px 이하 — 양호)

**E1a 최종 수치** (인접 프레임: dense H tol=4px / 축소본: downscaled_copy 정확한 행렬 tol=2px)

| 쌍 | 검출기 | 매칭 | 정답 | precision |
|---|---|---|---|---|
| frame0↔frame1 (dense 8점) | SIFT | 215 | 52 | 24.2% |
| frame0↔frame1 (dense 8점) | Harris | 225 | 50 | 22.2% |
| frame1↔frame2 (dense 10점) | SIFT | 247 | 90 | 36.4% |
| frame1↔frame2 (dense 10점) | Harris | 280 | 110 | 39.3% |
| frame0 vs 1.5× | SIFT | 690 | 632 | 91.6% |
| frame0 vs 1.5× | Harris | 97 | 34 | 35.1% |
| frame0 vs 2.0× | SIFT | 326 | 255 | 78.2% |
| frame0 vs 2.0× | Harris | 31 | 6 | 19.4% |
| frame0 vs 3.0× | SIFT | 103 | 65 | 63.1% |
| frame0 vs 3.0× | Harris | 23 | 0 | 0.0% |

**tol별 precision (인접 프레임, dense H)**

| 쌍 | 검출기 | tol=2px | tol=4px | tol=6px | tol=8px |
|---|---|---|---|---|---|
| 0-1 | SIFT | 16.3% | 24.2% | 32.1% | 42.8% |
| 0-1 | Harris | 12.9% | 22.2% | 28.4% | 40.0% |
| 1-2 | SIFT | 25.5% | 36.4% | 39.7% | 46.2% |
| 1-2 | Harris | 18.6% | 39.3% | 42.9% | 47.5% |

**E1a 결과 해석**

인접 프레임: 예측대로 Harris와 SIFT가 비슷했다(0-1: 22.2 vs 24.2%, 1-2: 39.3 vs 36.4%). 크기 변화가 없으면 스케일 불변성의 이점이 없다.

축소본: 예측대로 SIFT는 완만히(91.6→78.2→63.1%), Harris는 급격히(35.1→19.4→0%) 떨어졌다. 다만 1.5배에서도 Harris 정답이 34개로 SIFT(632개)보다 훨씬 적어, 예측보다 작은 크기 변화에도 약했다.

인접 프레임 precision이 축소본보다 낮다. 채점 기준을 8px로 넓혀도 47% 이하라 정답지 오차보다는 실제 오매칭이 많다. 시점 회전에 따른 원근 변형, 반복 패턴(기둥·유리창), 반사 표면(구슬) 때문으로 보인다.

---

## 2026-12-13 — E1b 실행 순서 메모

기록 순서에 대한 메모: 16:19 커밋(7c11d26)은 Claude Code 에이전트가 SIFT 플래그 구조를 만들면서 E1a·E1b 베이스라인 평가를 자동으로 실행해 결과와 함께 커밋한 것이다. 결과를 확인한 시점은 E1a 16:54, E1b 18:07이며, 예측(16:34~35 커밋)은 결과를 보기 전에 작성했다.

E1b 개선 단계 메모: 18:xx~19:41에 개선 7개를 예측 없이 한꺼번에 누적 실행한 결과가 있다. 이는 탐색용 일괄 실행으로 기록만 남기고, 보고서의 개선 단계는 아래의 진단 기반 단계별 실행 결과를 사용한다.

---

## 2026-12-13 E1b 1단계 예측: ① 격자 회전 추가

**근거**: 진단[1]에서 90° 회전본의 방향 추정은 99.8%가 ±10° 안으로 정확한데, 디스크립터 거리는 15°·30°보다 오히려 크다(1.096). 방향은 맞게 구하지만 4×4 격자가 고정돼 있어 디스크립터가 달라지는 것이 회전 실패의 원인이다.

**예측**: 30°와 90°가 크게 회복될 것이다. 90°는 방향 추정이 가장 정확하므로 가장 크게 회복될 것이다. 15°는 10° 칸 때문에 방향이 평균 5° 어긋나 격자도 그만큼 잘못 돌아가므로 회복 폭이 더 작을 것이다. 축소본은 회전이 없으므로 큰 변화가 없을 것이다.

*(이 예측과 실험은 아래의 baseline 재정의로 인해 무효가 됨 — 결과는 results/E1b/exploratory/ 보관)*

---

## 2026-12-13 — E1b 재시작: baseline 재정의

**경위**: 강의 슬라이드의 descriptor 설명을 "gradient orientation에서 peak만 빼는 것"으로 해석해 window rotation을 빼고 baseline을 구현했으나, 슬라이드 그림과 과제 2.2절("a 16×16 window turned to that orientation", "26-neighbor extrema above a contrast threshold")을 확인한 결과 잘못된 정의였다. baseline을 window rotation + contrast threshold 포함으로 재정의하고 E1b를 처음부터 다시 진행한다. 이전 결과는 results/E1b/exploratory/에 보관한다.

**새 baseline 정의**:
- `rotate_grid=True` — 과제 "a 16×16 window turned to that orientation"
- `contrast_kps=True` — 과제 "26-neighbor extrema above a contrast threshold"
- 나머지 플래그(subpixel, edge_kps, trilinear, multi_ori, clip_desc, upsample)는 모두 False
- contrast threshold: 0.03 × 255 × (2^(1/5)-1) / (2^(1/3)-1) ≈ 4.38 (n_scales=5, [0,255] 범위)

**새 baseline 예측 (실행 전)**: window rotation이 포함되므로 30°·90° rotation에서는 무너지지 않을 것이다. 남는 약점은 (1) 36-bin의 10° 양자화로 15° rotation에서 dominant orientation이 평균 5° 어긋나는 것, (2) key point의 36%가 ambiguous orientation인 것, (3) downscale pair에서 descriptor 오매칭일 것이다. contrast threshold로 약한 key point가 빠지므로 이전보다 key point 수는 줄고 precision은 조금 오를 것이다.

**새 baseline 실행 결과** (results/E1b/stepwise/step0_baseline/, gradient 버그 수정 + _ambiguous_ratio 수정 후 최종):

| 조건 | kps_a | kps_b | 매칭 | 정답 | precision |
|------|-------|-------|------|------|-----------|
| 1.5× 축소 | 1515 | 938 | 607 | 487 | 80.2% |
| 2.0× 축소 | 1515 | 541 | 425 | 377 | 88.7% |
| 3.0× 축소 | 1515 | 221 | 199 | 152 | 76.4% |
| 15° 회전 | 1515 | 2993 | 232 | 168 | 72.4% |
| 30° 회전 | 1515 | 2748 | 664 | 412 | 62.0% |
| 90° 회전 | 1515 | 1355 | 796 | 776 | 97.5% |

**진단 주요 소견**:
- [1] 방향 추정: 90°=98.8% ±10°(중앙오차 0°), 30°=78.8%(0°), 15°=61.7%(5°) → rotate_grid 효과로 90° 우수
- [2] 방향 애매함: 1515 kp 중 49.2%(746개)가 2번째 봉우리 ≥80% (수정된 함수: scale_space + octave 반경)
- [3] 오답_엣지 / 정답_엣지: 1.5×=78.3%/64.5%(1.21배), 2×=83.3%/59.9%(1.39배), 3×=80.9%/46.7%(1.73배) → 사전 기준 2배 미달
- [4] true avg: 1.5×=0.280(ratio<0.75=63.3%), 2×=0.193(76.9%), 3×=0.342(80.5%) → scale 양자화 영향

**예측과 비교**: 90° 우수, 30° 양호 → 예측 맞음. kp 수 1515개로 줄었으며 rotation precision 개선됨 → 예측 맞음. gradient 버그 수정 후 downscale precision이 크게 올랐으나 1.5×(80.2%) < 2×(88.7%) 역전은 baseline에서 여전히 존재함.

---

## 2026-12-13 E1b 1단계 예측: edge_kps (실행 전)

추가 기능: Hessian ratio로 edge response 제거 (Lowe 2004 §4.1, 슬라이드 밖)
근거: baseline 진단에서 downscale pair 오답 key point의 95~98%가 edge(Hessian ratio > 10)인 반면 정답은 10~34%였다. edge는 한 방향으로만 intensity가 변해 edge를 따라 위치가 모호하고, 같은 edge 위의 key point끼리 descriptor가 비슷해 오매칭이 생긴다.
예측: edge key point를 제거하면 오답 대부분이 사라지고 정답은 일부만 줄어, downscale pair의 precision이 크게 오를 것이다. 특히 오답이 많던 1.5×와 3×에서 상승 폭이 클 것이고, 1.5×가 2×보다 낮던 역전도 해소될 것이다. 정답 수는 10~35% 정도 줄 것이다. rotation pair도 precision이 소폭 오를 것이다.

---

## 2026-12-13 — 버그 수정: 방향 히스토그램 Gaussian 가중

**증상**: `_assign_oris_multi`에서 36-bin 방향 히스토그램에 Gaussian weighting(`gauss_w = np.exp(...)`)이 플래그 없이 항상 적용됨. 강의 슬라이드에 없는 기능이므로 baseline에서 OFF여야 함.

**변경**: `multi_ori` 플래그에 Gaussian 가중을 묶음 (Lowe 2004 §5에서 Gaussian 가중과 복수 orientation 탐색이 함께 기술됨). `multi_ori=False`(강의 버전)에서는 단순 히스토그램 사용.

**효과**: 방향 추정의 선택성이 낮아져(균일 가중 → 더 많은 방향에 에너지 분산) 방향 애매함 44.1% → 51.4%로 증가. 1.5x 축소 precision 83.2% → 56.2%로 하락(더 많은 오매칭 발생). 90° 회전 precision은 99.0% → 99.1%로 유지.

---

## 2026-12-13 E1b 2단계 예측: ori_gauss (실행 전) — 순서 변경으로 무효
추가 기능: dominant orientation을 구하는 36-bin histogram에 Gaussian weighting (σ = 1.5 × key point scale) 적용 (Lowe 2004 §5, 슬라이드 밖)
근거: step1 이후에도 key point의 53.8%가 ambiguous orientation(second peak ≥ 80%)이다. window 가장자리의 gradient는 downscale이나 rotation으로 window에 들어오는 내용이 달라지기 쉬운데, 지금은 중심과 같은 비중으로 histogram에 더해진다.
참고: baseline 검증 중 이 기능이 의도치 않게 켜져 있던 것을 발견해 제거했고, 그때(edge 제거 전 상태) ambiguous orientation이 36%→51%로 늘고 1.5× precision이 83%→56%로 떨어지는 것을 관찰했다.
예측: 중심 가까운 gradient에 가중치가 실려 dominant orientation이 안정되므로, ambiguous orientation 비율이 줄고 rotation pair의 orientation 오차가 줄 것이다. 그 결과 모든 조건에서 정답 수가 늘고, precision은 소폭 오를 것이다. 상승은 orientation 의존이 큰 15° rotation과 1.5× downscale에서 가장 클 것이다.

---

## 2026-12-13 E1a 결과 (baseline descriptor)

**사용 플래그**

| 플래그 | 값 | 비고 |
|---|---|---|
| `rotate_grid`  | True  | 강의 버전 |
| `contrast_kps` | True  | 과제 2.2절 필수(슬라이드 밖) — auto_thresh≈4.38 |
| `subpixel`     | False | 논문 플래그 |
| `edge_kps`     | False | 논문 플래그 |
| `ori_gauss`    | False | 논문 플래그 |
| `trilinear`    | False | 논문 플래그 |
| `multi_ori`    | False | 논문 플래그 |
| `clip_desc`    | False | 논문 플래그 |
| `upsample`     | False | 논문 플래그 |

Harris: `harris_sigma=1.0, k=0.05, thresh=1e-6, nms=5, desc_sigma=1.5` / `ratio=0.75`  
참조 H: 체크포인트 dense DLT (0-1: 8점 avg=1.26px, 1-2: 10점 avg=1.04px)

**인접 프레임 (dense H)**

| 쌍 | 검출기 | 매칭 | tol=2 n_ok | tol=2 prec | tol=4 n_ok | tol=4 prec | tol=6 n_ok | tol=6 prec | tol=8 n_ok | tol=8 prec |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | SIFT   |  70 | 12 | 17.1% | 21 | 30.0% | 32 | 45.7% | 39 | 55.7% |
| 0-1 | Harris | 154 | 16 | 10.4% | 29 | 18.8% | 41 | 26.6% | 53 | 34.4% |
| 1-2 | SIFT   | 112 | 14 | 12.5% | 37 | 33.0% | 42 | 37.5% | 50 | 44.6% |
| 1-2 | Harris | 174 | 24 | 13.8% | 53 | 30.5% | 63 | 36.2% | 73 | 42.0% |

**축소본 (test_pairs T, tol=2px)**

| 조건 | 검출기 | kps_a | kps_b | 매칭 | 정답(n_ok) | precision |
|---|---|---|---|---|---|---|
| 1.5× | SIFT   | 1515 |  938 | 208 | 117 | 56.2% |
| 1.5× | Harris | 3181 | 1379 |  95 |  33 | 34.7% |
| 2×   | SIFT   | 1515 |  541 |  88 |  67 | 76.1% |
| 2×   | Harris | 3181 |  807 |  63 |   8 | 12.7% |
| 3×   | SIFT   | 1515 |  221 |  82 |  19 | 23.2% |
| 3×   | Harris | 3181 |  342 | 125 |   1 |  0.8% |

### E1a 해석
- 이웃 프레임: 예측대로 두 detector가 비슷했다. 정답 수는 Harris가 조금 많고(0-1: 29 vs 21, 1-2: 53 vs 37), precision은 SIFT가 높거나 비슷했다(0-1: 30.0% vs 18.8%). Harris가 key point를 약 2배 찾기 때문에 정답도 오답도 많다. 크기 변화가 없는 조건에서는 scale invariance의 이점이 없다.
- downscale: 예측대로 Harris는 급격히(33 → 8 → 1, 97% 감소) 줄었고, SIFT는 그보다 완만히(117 → 67 → 19, 84% 감소) 줄었다. 모든 배율에서 SIFT의 정답 수가 Harris의 3.5배 이상이다. Harris는 고정 scale이라 크기가 바뀌면 같은 점을 다시 찾지 못한다.
- 예측과 다른 점: Harris가 1.5×에서도 SIFT의 1/3 이하로, 작은 크기 변화에도 약했다.
- SIFT도 1.5×(56.2%) < 2×(76.1%) 역전과 3× 23.2%의 낮은 precision을 보였다. baseline descriptor의 한계로, E1b에서 다룬다.
- 이웃 프레임은 tol 8px에서도 precision이 최대 56%라, 정답지 오차보다 실제 오매칭이 많다. 시점 변화, 반복 패턴, 반사 표면이 원인으로 보인다.

---

## 2026-12-13 E1b 2단계 예측: subpixel (실행 전)
추가 기능: DoG의 26-neighbor extremum 주변을 x, y, σ에 대한 2차 Taylor expansion으로 근사해 sub-pixel 위치와 sub-scale을 추정 (Brown & Lowe 2002, Lowe 2004 §4, 슬라이드 밖)
근거: step1 이후에도 1.5× downscale precision(91.9%)이 2×(96.2%)보다 낮은 역전이 남았다. scale 비율이 기댓값 ±10%를 벗어난 key point 쌍이 1.5×에서 46.5%, 3×에서 51.3%로, 2×(35.0%)보다 많다. 2×는 octave 하나와 정확히 맞지만 1.5×와 3×는 scale level 사이에 걸려 key point scale이 이웃 level로 어긋나고, 그만큼 descriptor window 크기가 달라진다.
예측: scale이 level 사이 값으로 보정되므로 1.5×와 3×에서 scale 비율이 기댓값 ±10% 안에 드는 비율이 늘고, 두 조건의 precision과 정답 수가 오를 것이다. 1.5× < 2× 역전은 해소될 것이다. 2×는 이미 octave와 맞아서 변화가 작을 것이다. 위치도 sub-pixel로 보정되어 2px 기준을 통과하는 정답이 조금 늘 것이다. rotation pair는 scale 변화가 없어 변화가 작을 것이다.

---

## 2026-12-13 E1b 3단계 예측: ori_gauss (실행 전)
추가 기능: dominant orientation을 구하는 36-bin histogram에 Gaussian weighting (σ = 1.5 × key point scale) 적용 (Lowe 2004 §5, 슬라이드 밖)
근거: step2 이후에도 key point의 52.8%가 ambiguous orientation(second peak ≥ 80%)이고, subpixel 추가 전후로 거의 변하지 않았다. window 가장자리의 gradient는 downscale이나 rotation으로 window에 들어오는 내용이 달라지기 쉬운데, 지금은 중심과 같은 비중으로 histogram에 더해진다.
참고: baseline 검증 중 이 기능이 의도치 않게 켜져 있던 것을 발견해 제거했고, 그때(edge 제거·subpixel 전 상태) ambiguous orientation이 36%→51%로 늘고 1.5× precision이 83%→56%로 떨어지는 것을 관찰했다.
예측: 중심 가까운 gradient에 가중치가 실려 dominant orientation이 안정되므로 ambiguous orientation 비율이 크게 줄고(50%대 → 30%대), rotation pair의 ±10° 안 비율이 오를 것이다. precision은 이미 93~100%라 변화가 작고, 효과는 주로 정답 수 증가로 나타날 것이다. 특히 orientation 의존이 큰 15°·30° rotation과 1.5× downscale에서 정답 수가 늘 것이다. 15°의 median error 5°는 10° 양자화 때문이라 그대로일 것이다.

---

## 2026-12-13 — 플래그 분리: multi_ori → multi_ori + ori_parabola

**경위**: `multi_ori=True`에 복수 orientation 탐색(⑤b)과 파라볼라 보간(⑤c)이 한 플래그에 묶여 있어, 개선 사항을 하나씩 추가하려면 분리가 필요함.

**변경**: `src/pano/sift_desc.py` `_assign_oris_multi`에서 파라볼라 보간 로직을 `ori_parabola` 플래그로 분리.
- `multi_ori=True` → 80% 이상 모든 피크를 복수 키포인트로 추가 (⑤b)
- `ori_parabola=True` → 파라볼라 보간으로 dominant orientation의 sub-bin 각도 추정 (⑤c)
- 기존에 `multi_ori=True`를 쓰던 모든 실험 파일에 `ori_parabola=True`를 함께 추가해 동작 보전
- `run.py` 단계별 목록에 `+⑤c ori_parabola` 단계 추가 (s3), 이후 단계 번호 한 칸씩 뒤로

**효과**: 코드 동작 변경 없음. 이후 multi_ori와 ori_parabola를 각각 단독 실험 가능.

---

## 2026-12-13 gradient 버그 수정 후 E1b 재실행 계획 (실행 전)
버그: orientation histogram과 descriptor의 gradient를 key point scale의 blurred 이미지가 아니라 원본 이미지에서 계산하고 있었다. 강의 슬라이드의 "window at the selected scale"과 맞지 않으므로 수정하고, SIFT 전체를 강의·과제 2.2절과 대조한 뒤 baseline부터 다시 실행한다. 이전 결과는 results/E1b/exploratory/gradient_bug/에 보관한다.
step1~3의 예측은 이전에 커밋한 내용을 그대로 사용한다. 예측의 논리는 버그와 무관하지만, 근거 숫자는 새 baseline 진단으로 다시 확인한다.
각 step을 넣는 조건 (미리 정함):
- step1 edge_kps: 새 baseline의 downscale pair에서 오답 key point의 edge 비율이 정답의 2배 이상일 때
- step2 subpixel: step1 이후 1.5× 또는 3×의 scale 비율 ±10% 안 비율이 2×보다 낮거나, 1.5× precision이 2×보다 낮을 때
- step3 ori_gauss: step2 이후 ambiguous orientation 비율이 30% 이상일 때
조건이 맞지 않으면 해당 step은 넣지 않고 멈춘다.

---

## 2026-12-13 — gradient 버그 수정 (Round 3 → Round 4)

**증상**: `_assign_oris_multi`와 `_describe_multi`가 각 키포인트의 scale에 맞는 Gaussian blurred 이미지 대신 원본 gray 이미지에서 gradient를 계산했다. 또한 orientation 창 반경이 옥타브 좌표 기준이 아니라 원본 좌표 기준이었다.

**변경**:
- `src/pano/sift_detect.py` `_find_extrema_with_info`: 반환값에 `oct_idxs`, `s_idxs` 추가 (각 키포인트가 속한 octave·scale 인덱스)
- `src/pano/sift_desc.py` `_assign_oris_multi`: 시그니처 변경 (`img` → `scale_space, oct_idxs, s_idxs`), 반환값에 `oct_out, s_out` 추가. gradient를 `scale_space[oct][s+1]` blurred 이미지에서 계산. 창 반경을 `round(8 × sigma_oct)` 옥타브 픽셀로 변경
- `src/pano/sift_desc.py` `_describe_multi`: 같은 방식으로 scale_space 기반 gradient 계산 및 옥타브 좌표계 샘플링으로 변경
- `assign_orientations`, `describe`, `harris_sift`, `sift` (공개 API): 내부에 pseudo scale_space 구성 또는 `ss`를 직접 전달하도록 갱신 — 외부 시그니처 변경 없음
- 실험 스크립트 7개(`diag_e1b_baseline.py`, `diag_step0~3`, `_step1_report`, `diag_contrast`): 새 내부 API 호출 방식으로 갱신

**효과**: 이전 Round 3 결과(`results/E1b/exploratory/round3_gradient_bug/`)보다 blur된 이미지의 gradient를 쓰므로 orientation 히스토그램이 더 부드럽고, 샘플링 범위가 octave 해상도에 맞게 좁아진다. step0~step3 모두 새 baseline부터 재실행한다.

---

## 2026-12-14 E1b 재시작 (A안): 수정된 baseline 기반 순서
이전 step1~3 결과(사전 기준 미달 상태로 진행)는 폐기하고 results/E1b/exploratory/round4_discarded/에 보관한다. 각 step은 직전 step의 결과와 진단에서 가장 큰 한계를 보고 하나씩 정한다.

baseline 진단 요약: precision 1.5× 80.2%, 2× 88.7%, 3× 76.4%, 15° 72.4%, 30° 62.1%, 90° 97.5%. ambiguous orientation 49.2%. dominant orientation ±10° 안 비율 15° 61.7%(median 5°), 30° 78.8%(median 0°), 90° 98.8%. 가장 약한 조건은 rotation(30°, 15°)이다.

### step1 ori_gauss (Lowe 2004 §5, 슬라이드 밖)
기능: dominant orientation을 구하는 36-bin histogram에 Gaussian weighting(σ = 1.5 × key point scale) 적용
근거: 가장 약한 조건이 rotation(30° 62.1%)이고, key point의 49.2%가 ambiguous orientation이다. 30°에서 21%, 15°에서 38%의 key point 쌍이 dominant orientation 오차 10°를 넘는다. window 가장자리 gradient가 중심과 같은 비중으로 histogram에 더해져 peak가 쉽게 바뀐다.
예측: ambiguous orientation이 줄고(30%대), 30°·15°의 ±10° 안 비율과 precision·정답 수가 오를 것이다. 15° median error 5°는 양자화 때문이라 그대로일 것이다. downscale은 orientation이 주원인이 아니라 변화가 작을 것이다.

## 2026-12-14 — E1b step2(edge_kps) 결과

**플래그**: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, 나머지=F  
frame0 kps: step1=1515 → step2=461

| 조건 | s1_정답 | s1_prec | s2_정답 | s2_prec |
|---|---|---|---|---|
| 1.5× 축소 | 504 | 78.4% | 168 | 87.0% |
| 2.0× 축소 | 375 | 85.4% | 137 | 92.6% |
| 3.0× 축소 | 160 | 67.8% |  81 | 90.0% |
| 15° 회전  | 245 | 74.7% | 223 | 84.8% |
| 30° 회전  | 482 | 61.2% | 250 | 86.5% |
| 90° 회전  | 788 | 96.1% | 307 | 97.5% |

**[1] orientation ±10% / median error**

| 조건 | step1 쌍 | ±10% | median | step2 쌍 | ±10% | median |
|---|---|---|---|---|---|---|
| 15° 회전  | 990 | 83.0% | 5.0° | 337 | 85.2% | 5.0° |
| 30° 회전  | 624 | 92.1% | 0.0° | 329 | 88.8% | 0.0° |
| 90° 회전  | 822 | 99.9% | 0.0° | 312 | 99.7% | 0.0° |
| 1.5× 축소 | 848 | 90.8% | 0.0° | 217 | 83.4% | 0.0° |
| 2.0× 축소 | 485 | 90.9% | 0.0° | 164 | 87.8% | 0.0° |
| 3.0× 축소 | 205 | 90.2% | 0.0° | 100 | 84.0% | 0.0° |

**[scale] sigma_b/sigma_a ±10% 이내**

| 배율 | 기댓 | step1 쌍 | step1 ±10% | step2 쌍 | step2 ±10% |
|---|---|---|---|---|---|
| 1.5× | 0.667 | 873 | 63.7% | 228 | 53.5% |
| 2.0× | 0.500 | 519 | 75.3% | 183 | 65.0% |
| 3.0× | 0.333 | 243 | 57.6% | 115 | 48.7% |

주요 비율값(step2): 1.5×=0.660(122) 0.758(54) 0.574(23), 2.0×=0.500(119) 0.574(25), 3.0×=0.330(56) 0.379(25)

**[30B] 30° 오답 분류**

| 버전 | 오답 | (a) 방향 오차>10° | (b) 방향 OK·위치 오류 | (b) 중 엣지 |
|---|---|---|---|---|
| step1 | 305 | 3 (1.0%) | 302 (99.0%) | 88.4% |
| step2 |  39 | 2 (5.1%) |  37 (94.9%) |  0.0% |

---

### step2 edge_kps (Lowe 2004 §4.1, 슬라이드 밖)
기능: key point 위치의 2×2 Hessian으로 Tr(H)²/Det(H) ≥ (r+1)²/r (r = 10)인 edge response 제거
근거: step1 이후 가장 약한 조건은 30° rotation(precision 61.2%)이다. 30° 오답 305개 중 99%는 dominant orientation이 맞는데 다른 위치와 매칭된 경우이고, 그중 88%가 edge key point다(정답은 47%). 15°도 오답의 49%가 edge인데 정답은 10%다. downscale도 오답의 edge 비율(84~88%)이 정답(47~66%)보다 높다. edge 위 key point는 edge를 따라 비슷한 patch가 반복되어 orientation이 맞아도 다른 위치와 혼동된다.
예측: 오답 대부분이 사라져 모든 조건에서 precision이 오를 것이고, 오답이 가장 많은 30°에서 가장 크게(60%대 → 80% 이상) 오를 것이다. 정답 수는 정답 중 edge 비율만큼 줄 것이다: 15°는 정답 edge 비율이 10%라 거의 유지되고, 30°는 절반 가까이, downscale과 90°는 절반 이상 줄 것이다. edge 위 key point는 orientation도 불안정하므로 ambiguous orientation 비율도 줄 것이다.

### step3 subpixel (Brown & Lowe 2002, Lowe 2004 §4, 슬라이드 밖)
기능: DoG extremum 주변을 x, y, σ에 대한 2차 Taylor expansion으로 근사해 sub-pixel 위치와 sub-scale 추정. 보정량이 0.5를 넘으면 이웃 칸으로 옮겨 다시 계산하고, 보정된 DoG 값으로 contrast threshold를 다시 판단
근거: step2 이후 1.5×(87.0%)가 2×(92.6%)보다 낮은 역전이 baseline부터 계속 남아 있다. scale 비율이 기댓값 ±10% 안에 드는 key point 쌍이 1.5× 53.5%, 3× 48.7%로 2×(65.0%)보다 낮다. 2×는 octave와 정확히 맞지만 1.5×와 3×는 scale level 사이에 걸려 key point scale이 이웃 level로 어긋난다(1.5×에서 0.758로 잡힌 쌍 54개). 또 30°의 남은 오답 39개 중 95%가 orientation은 맞고 위치가 틀린 경우다.
참고: 폐기한 탐색 실행(gradient 버그 상태)에서 subpixel을 넣어 본 적이 있다.
예측: scale이 level 사이 값으로 보정되어 1.5×와 3×의 scale ±10% 안 비율이 오르고, 1.5× precision이 2× 이상으로 올라 역전이 해소될 것이다. 2×는 이미 octave와 맞아 변화가 작을 것이다. 위치가 sub-pixel로 보정되어 2px 기준을 통과하는 정답이 늘고, 특히 interpolation으로 만든 rotation pair에서 정답이 늘 것이다. 보정 후 contrast threshold를 다시 적용해 key point 수는 소폭 줄 것이다.

### ablation 예측 (실행 전)
최종본: baseline + ori_gauss + edge_kps + subpixel. 하나씩 빼서 6개 조건의 정답 수와 precision 변화를 본다.
- ori_gauss 제거: rotation(15°, 30°)의 정답 수가 줄고 precision이 소폭 낮아질 것이다. downscale은 변화가 작을 것이다.
- edge_kps 제거: edge key point가 돌아와 정답 수는 크게 늘지만, 30°와 downscale에서 precision이 크게 떨어질 것이다. 셋 중 precision 하락이 가장 클 것이다.
- subpixel 제거: 1.5×와 3×의 precision이 떨어져 1.5× < 2× 역전이 다시 커지고, rotation precision도 위치 오차로 낮아질 것이다.

---

## 2026-12-14 — homography.py 강의 기준 대조 및 normalize/refit 인자 추가

**대조 결과 요약**

| 항목 | 판정 |
|------|------|
| A 행렬 구성 (2n×9) | 같음 (부호 반전이지만 Ah=0이므로 동일) |
| h 벡터 순서 (h00…h22 row-major) | 같음 |
| 해 계산 방법 | 수학적 동치 (SVD = AᵀA 최소 고유벡터, SVD가 수치적으로 안정) |
| 좌표 정규화 | **다름** — 코드에서 항상 ON, 강의에 없음 |
| RANSAC 4점 선택 | 같음 |
| 정해진 횟수 반복 | 같음 |
| inlier 판단 (거리 < tau) | 같음 |
| 최종 refit | **다름** — 코드에서 항상 ON, 강의에 없음 |
| adaptive 반복 / degenerate 검사 | 같음 (둘 다 없음) |

**SVD vs AᵀA 고유벡터 수치 검증** (임의 20점 대응, 노이즈 없음):
- SVD (코드): H_true 대비 최대 오차 **1.1×10⁻¹⁰** (기계 정밀도)
- AᵀA 고유벡터 (강의): 최대 오차 **2.1×10⁻⁴** (AᵀA 계산 시 조건수 제곱 → 오차 누적)
- 두 방법의 H 차이: 최대 2.1×10⁻⁴ — 수치 오차만, 이론적으로 동일한 결과

**강의 밖 추가 처리 목록 (homography.py)**

1. **좌표 정규화** (`normalize_points`, Hartley 1997): 무게중심 → 원점 이동, 평균 거리 → √2 스케일링으로 DLT 행렬 A의 조건수 감소. `normalize` 인자로 제어 가능.
2. **SVD로 null space 계산**: 강의는 AᵀA 최소 고유값의 고유벡터. 수학적으로 동일하지만 SVD가 조건수 제곱 없이 직접 null space를 구해 수치적으로 더 안정.
3. **RANSAC 후 인라이어 refit**: 최적 inlier 집합 전체로 DLT 재추정. `refit` 인자로 제어 가능.
4. **refit 후 inlier 마스크 갱신**: refit H로 거리를 다시 계산해 마스크 업데이트.
5. **try/except DLT 예외 처리**: 4점 DLT 예외 발생 시 해당 반복 건너뜀.
6. **fallback**: 최적 inlier < 4개이면 전체 점으로 DLT.
7. **H[2,2]=1 스케일 정규화**: 스케일 모호성 제거.

**변경**: `dlt(normalize=True)`, `ransac(normalize=True, refit=True)` 인자 추가.
`normalize=False, refit=False`이면 강의 기준과 정확히 동일하게 동작.

---

## 2026-12-14 E1a 실행 전 메모

### 원래 예측과 달라진 점
E1a 예측은 2026-12-13에 커밋했고 수정하지 않는다. 그 뒤 E1b 진단 과정에서 baseline 정의가 바뀌었다.
- descriptor window를 dominant orientation만큼 회전 (rotate_grid)
- gradient를 원본이 아니라 key point scale의 Gaussian-smoothed 이미지에서 계산
- Harris도 같은 방식으로 blur된 이미지 사용
따라서 E1a는 수정된 baseline(rotate_grid + contrast_kps)으로 실행한다.

### 이미 알고 있는 결과
SIFT의 downscale(1.5×/2×/3×) 결과는 E1b step0과 설정과 pair가 같아서 이미 측정되었다 (precision 80.2 / 88.7 / 76.4%). 이 부분은 blind prediction이 아니다. 새로 확인하는 것은 Harris 결과와 이웃 프레임 결과다.

### 보충 예측 (Harris, 이웃 프레임)
Harris는 고정 scale에서 key point를 찾고 descriptor window 크기도 고정이다. 이미지를 축소하면 같은 물체가 다른 크기로 보이는데 window는 그대로라, 서로 다른 영역을 비교하게 된다. 그래서 축소 배율이 커질수록 correct match가 급격히 줄 것이고, 2×와 3×에서는 거의 매칭되지 않을 것이다. 반면 이웃 프레임은 scale 차이가 거의 없으므로 Harris도 SIFT와 비슷한 수준으로 매칭될 것이다.

### E1a(b) 최종 SIFT 충분성 기준 (실행 전 고정)
최종 SIFT는 edge_kps와 subpixel 때문에 key point 수가 줄었다. 이웃 프레임 두 pair 모두 tol 4 px에서 correct match 50개 이상, precision 80% 이상이면 파노라마에 충분하다고 본다. 둘 중 하나라도 미달이면 multi_ori 추가를 검토한다.


---

## 2026-12-14 — E3 코드 교체 (run.py)

**배경**: E3 실험을 처음 작성했을 때 `_dlt_raw()`라는 내부 함수와 수동 RANSAC 루프를 E3 안에 직접 구현했다. 이는 `homography.py`의 `ransac()` 로직을 중복 구현한 것이었다.

**변경**: `_dlt_raw` + 수동 RANSAC 루프 제거. `ransac(normalize=normalize, refit=refit)`을 직접 호출하도록 교체. 4가지 조건은 `ransac(normalize=False, refit=False)` / `(True, False)` / `(False, True)` / `(True, True)`로 명시.

**효과**: 코드 중복 제거. `ransac()` 인자 명시적 전달로 기본값 의존 없음. `homography.py`에서 고친 사항(fallback 경고 등)이 E3에 자동 반영.

**결과 현황**: E3는 아직 실행하지 않음. 결과 없음. 위 코드 교체는 로직 변경 없이 API 호출로 대체한 것이므로 결과는 동일할 것으로 예상.

---

## 2026-12-14 — E4 refit 변경 및 fallback 추가

**변경 1**: `run_e4()`에서 `refit=True` → `refit=False`. RANSAC 자체의 iters/tau 효과만 측정하기 위해 refit(인라이어 전체 재추정) 없이 best 4-point sample H를 사용.

**변경 2**: E3와 E4 모두 fallback 발동 횟수(`fallback_count`: `inliers.sum() == 0`인 run 수)를 CSV에 기록.

**seed 확인**: `for seed in range(10)` → seed=0,1,...,9 — 모두 다름. 10회 run이 서로 독립.

---

## 2026-12-14 — fallback normalize 처리 (homography.py)

**결정**: fallback은 `dlt(src, dst, normalize=normalize)` — `ransac()`에 전달된 normalize 인자를 그대로 따름. 조건의 normalize 설정과 일관성 유지.

**위치**: `homography.py` ransac() fallback 분기, docstring fallback 항목에 명시.

---

## 2026-12-14 E1a 결과 메모 (진단 전)
- 재현성: E1a(a) SIFT downscale correct/precision이 E1b step0과 정확히 일치 (487/80.2, 377/88.7, 152/76.4). E1a(b)도 E1b step3과 일치. Claude Code가 E1a 매칭 수와 E1b correct 수를 비교해 "불일치"로 보고하고 원인을 잘못 설명했으나, 실제로는 일치한다.
- 충분성 기준: 사전 기준(이웃 두 pair 모두 tol 4에서 correct 50개 이상, precision 80% 이상) 미달. 0-1: 40개/34%, 1-2: 77개/48%.
- 관찰: precision이 tol에 따라 꾸준히 증가 (0-1: 22→34→44→58%). Harris와 baseline도 비슷하게 낮고, 정답 H가 정확한 downscale에서는 92~97%. 그래서 descriptor 문제보다 이웃 프레임 정답 H(checkpoint homography)의 오차일 가능성을 먼저 확인한다. multi_ori 추가는 진단 후 결정한다.

---

## 2026-12-14 E2~E9 예측 (실행 전)
최종 SIFT: baseline + ori_gauss + edge_kps + subpixel. 입력: set1_take4 (기본 추출 3장, E7은 --every 5/15/30/60), set2_take5 (E9).

### E2 ratio test: off / 0.6 / 0.75 / 0.9
ratio threshold가 클수록 매칭 수는 늘고 inlier ratio는 낮아질 것이다. off는 모든 key point가 매칭되어 매칭 수가 가장 많고 inlier ratio가 가장 낮다. RANSAC iterations needed는 N = log(1-p)/log(1-w^4)로 inlier ratio w에 매우 민감하므로, off와 0.9에서 급격히 커지고 0.6에서 가장 작을 것이다. 0.75가 매칭 수와 inlier ratio의 균형점일 것이다.

### E3 homography: 4-point RANSAC model vs inlier refit x normalization 유무
(E1a 진단 후 작성: pair 0-1에서 RANSAC H와 checkpoint H가 checkpoint 위치에서 평균 약 11 px 차이 나는 것을 이미 확인했다.)
4-point model은 매칭 4개의 위치 오차를 그대로 따르므로 reprojection error가 가장 클 것이고, 모든 inlier로 refit하면 오차가 평균되어 작아질 것이다. normalization이 없으면 A 행렬의 열 scale 차이 때문에 SVD 해가 불안정해져 오차가 커지고, 이 효과는 식이 많은 refit에서 더 클 것이다. refit + normalization이 가장 작겠지만, 0-1은 하나의 homography로 장면 전체가 설명되지 않으므로 약 10 px 수준에 머물 것이고, 1-2는 3~5 px 수준일 것이다.

### E4 RANSAC: iterations 20 / 100 / 500 x tau 1 / 3 / 10, 10 runs
iterations가 많을수록 inlier 수가 늘고 10 runs 간 variance가 줄 것이다. 다만 최종 SIFT는 inlier ratio가 높아 20회로도 대부분 성공해 iterations 효과는 작을 것이다. tau = 1은 sub-pixel 오차가 있는 맞는 매칭까지 버려 inlier가 적고 variance가 클 것이고, tau = 10은 오답과 parallax가 있는 매칭까지 inlier로 받아 inlier 수는 가장 많지만 homography가 부정확해질 것이다. tau = 3이 가장 안정적일 것이다.

### E5 warping: forward vs inverse x nearest vs bilinear
forward warping은 원본 픽셀을 캔버스로 보내므로, 변환이 이미지를 늘리는 영역(캔버스 가장자리)에서 아무 픽셀도 떨어지지 않은 hole이 생길 것이다. inverse warping은 캔버스 픽셀마다 원본을 샘플링하므로 hole이 없을 것이다. nearest와 bilinear는 hole 수에는 영향이 없고, bilinear가 계단 현상이 적어 더 매끄러울 것이다.

### E6 blending: band width 0 / 10 / 50 / 200 / whole overlap
band 0은 노출 차이와 정합 오차가 경계에 그대로 드러나 seam이 가장 잘 보이지만 ghosting은 없을 것이다. band가 넓어질수록 seam은 사라지지만, 정합이 덜 맞는 곳(가까운 조형물, 기둥)에서 두 이미지가 겹쳐 보이는 ghosting이 늘 것이다. 200과 whole overlap에서 ghosting이 가장 심하고, 50 근처가 균형점일 것이다.

### E7 frame interval: every 5 / 15 / 30 / 60 frames
set1_take4는 약 2도/s로 돌렸기 때문에 60프레임(2초) 간격도 약 4도 차이라 모든 간격에서 겹침이 충분하고, pair당 inlier 수는 간격이 좁을수록 약간 많을 것이다. 반면 간격이 좁으면 pair 수가 많아(5프레임 간격 약 177쌍) homography를 여러 번 곱하면서 오차가 쌓여, 마지막 프레임의 누적 오차는 5에서 가장 크고 60에서 가장 작을 것이다.

### E8 reference frame: first vs middle
first를 기준으로 하면 반대쪽 끝 프레임이 약 60도 떨어져 있어 perspective 때문에 크게 늘어나고 canvas도 커질 것이다. middle을 기준으로 하면 양 끝이 약 30도씩만 떨어져 늘어남이 작고 좌우 대칭이며 canvas도 작을 것이다.

### E9 parallax: Set 2
옆으로 걸으면서 찍어 카메라가 평행 이동했고 1m 안에 가까운 물체가 있으므로, 깊이가 다른 물체들이 서로 다르게 움직인다. homography는 순수 회전이나 평면 장면에서만 성립하므로 하나의 homography로 장면 전체를 맞출 수 없다. RANSAC은 key point가 많은 먼 배경을 inlier로 고를 것이고, 가까운 물체와 바닥은 inlier에서 빠져 파노라마에서 이중으로 보이거나 어긋날 것이다. inlier ratio는 Set 1보다 낮고 reprojection error는 클 것이다.

---

## 2026-12-14 — E6/E3 버그 수정

- **E6 band=0**: `alpha_blend`에서 overlap 전체를 img_b로 덮어 seam이 겹침 왼쪽 경계에 위치했으나, `seam_vis` 측정 위치(`x_mid`)와 불일치함. `_alpha_map`에 band=0 케이스를 추가해 행마다 겹침 중앙(`x_mid`)에서 img_a→img_b로 step 전환하도록 수정.
- **E3**: `'0-1'` 쌍만 평가하던 것을 `'0-1'`과 `'1-2'` 두 쌍으로 확장, CSV에 `pair` 열 추가.
