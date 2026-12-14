# experiments/_diag_ng_breakdown.py
# 오답 세분화 헬퍼 — step3 이후 진단 스크립트에서 임포트해 사용.
#
# 사용법:
#   from _diag_ng_breakdown import breakdown_incorrect, format_breakdown
#
# breakdown_incorrect()는 한 (조건, 버전) 쌍에 대한 오답 세분화 결과를 dict로 반환한다.
# format_breakdown_table()은 여러 결과를 나란히 비교할 텍스트 블록을 만든다.
import numpy as np


def breakdown_incorrect(matches, ok,
                        ang0_v, ang_b_v,
                        sig0_v, sig_b_v,
                        xy0_v,  xy_b_v,
                        T,
                        exp_angle_deg,   # 기댓 방향 차이 (°): 회전각, 축소=0
                        exp_scale_ratio  # 기댓 sigma_b/sigma_a: 1/factor, 회전=1.0
                        ):
    """오답 세분화.

    Returns dict:
      n_ng      : 오답 수
      n_a, r_a  : (a) orientation 오차 > 10° 개수·비율
      n_b, r_b  : (b) orientation OK·위치 오류 개수·비율
      dist_b    : (b)의 정답 위치까지 거리 배열 (None if n_b==0)
      d24, d48, d820, d20p : (b) 거리 구간 비율
      n_scale_off, r_scale_off : (b) 중 scale ±10% 초과 개수·비율
    """
    ng = matches[~ok]
    result = dict(n_ng=len(ng), n_a=0, r_a=0.0, n_b=0, r_b=0.0,
                  dist_b=None, d24=0.0, d48=0.0, d820=0.0, d20p=0.0,
                  n_scale_off=0, r_scale_off=0.0)
    if len(ng) == 0:
        return result

    ang_a = ang0_v[ng[:, 0]]
    ang_b = ang_b_v[ng[:, 1]]
    diff  = (ang_b - ang_a) % (2 * np.pi)
    exp_r = np.deg2rad(exp_angle_deg)
    e1    = np.abs(((diff - exp_r) + np.pi) % (2*np.pi) - np.pi)
    e2    = np.abs(((diff + exp_r) + np.pi) % (2*np.pi) - np.pi)
    err   = np.minimum(e1, e2)

    cat_a = np.rad2deg(err) > 10   # (a) 방향 오차
    cat_b = ~cat_a                  # (b) 방향 OK·위치 오류

    result['n_a'] = int(cat_a.sum());  result['r_a'] = float(cat_a.mean())
    result['n_b'] = int(cat_b.sum());  result['r_b'] = float(cat_b.mean())

    if cat_b.sum() == 0:
        return result

    idx_b = np.where(cat_b)[0]

    # (b) 정답 위치까지 거리
    ph    = np.c_[xy0_v[ng[idx_b, 0]], np.ones(len(idx_b))] @ T.T
    proj  = ph[:, :2] / ph[:, 2:3]
    dists = np.linalg.norm(xy_b_v[ng[idx_b, 1]] - proj, axis=1)
    result['dist_b'] = dists
    result['d24']  = float(((dists >= 2)  & (dists < 4)).mean())
    result['d48']  = float(((dists >= 4)  & (dists < 8)).mean())
    result['d820'] = float(((dists >= 8)  & (dists < 20)).mean())
    result['d20p'] = float( (dists >= 20).mean())

    # (b) scale ±10% 초과
    sig_a_b = sig0_v[ng[idx_b, 0]]
    sig_b_b = sig_b_v[ng[idx_b, 1]]
    actual  = sig_b_b / (sig_a_b + 1e-12)
    band    = 0.1 * exp_scale_ratio
    off     = (actual < exp_scale_ratio - band) | (actual > exp_scale_ratio + band)
    result['n_scale_off'] = int(off.sum())
    result['r_scale_off'] = float(off.mean())

    return result


def format_breakdown_table(results):
    """results: list of (cname, vtag, dict) → 비교 텍스트 블록 반환."""
    sep = "-" * 90
    hdr = (f"  {'조건':>12}  {'버전':>6}  {'오답':>5}  "
           f"{'(a)방향':>10}  {'(b)위치':>10}  "
           f"{'2~4px':>6}  {'4~8px':>6}  {'8~20px':>7}  {'20+px':>6}  "
           f"{'(b)scale>±10%':>14}")
    rows = ["[오답분류] 전체 6개 조건 오답 세분화", hdr, "  " + sep]
    for cname, vtag, r in results:
        if r['n_ng'] == 0:
            rows.append(f"  {cname:>12}  {vtag:>6}  오답 없음")
            continue
        rows.append(
            f"  {cname:>12}  {vtag:>6}  {r['n_ng']:>5}  "
            f"  {r['n_a']:>3}({r['r_a']:>5.1%})  "
            f"  {r['n_b']:>3}({r['r_b']:>5.1%})  "
            f"{r['d24']:>6.1%}  {r['d48']:>6.1%}  {r['d820']:>7.1%}  {r['d20p']:>6.1%}  "
            f"  {r['n_scale_off']:>3}({r['r_scale_off']:>5.1%})"
        )
    return "\n".join(rows)


# ── 다음 step 스크립트에서 호출하는 방법 (예시, 실행하지 않음) ──────────────
#
# conditions = [
#     ("1.5x 축소", downscaled_copy(gray0, 1.5), exp_angle=0, exp_scale=1/1.5),
#     ("2.0x 축소", downscaled_copy(gray0, 2.0), exp_angle=0, exp_scale=1/2.0),
#     ("3.0x 축소", downscaled_copy(gray0, 3.0), exp_angle=0, exp_scale=1/3.0),
#     ("15deg 회전", rotated_copy(gray0, 15),    exp_angle=15, exp_scale=1.0),
#     ("30deg 회전", rotated_copy(gray0, 30),    exp_angle=30, exp_scale=1.0),
#     ("90deg 회전", rotated_copy(gray0, 90),    exp_angle=90, exp_scale=1.0),
# ]
#
# ng_results = []
# for cname, (img_b, T), exp_angle, exp_scale in conditions:
#     for vtag, xy0_v, ang0_v, sig0_v, og, ek in VERSIONS:
#         xy_b, desc_b, ang_b, sig_b, *_ = _pipeline(img_b, ori_gauss=og, edge_kps=ek)
#         matches = ratio_test_match(desc0_v[vtag], desc_b)
#         ok = correct_matches(xy0_v, xy_b, matches, T) if len(matches) else np.zeros(0, bool)
#         r = breakdown_incorrect(matches, ok,
#                                 ang0_v, ang_b, sig0_v, sig_b,
#                                 xy0_v, xy_b, T, exp_angle, exp_scale)
#         ng_results.append((cname, vtag, r))
#
# lines.append(format_breakdown_table(ng_results))
