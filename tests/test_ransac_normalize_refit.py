# tests/test_ransac_normalize_refit.py
# ransac()의 normalize/refit 인자 동작 검증.
#
# 테스트 1: normalize=False, refit=False
#   -> best 4-point sample의 H와 inlier 마스크를 그대로 반환하는지 확인.
#      수동 RANSAC 루프(같은 seed)와 완전히 동일해야 함 (H diff == 0).
#
# 테스트 2: refit=True가 normalize 인자를 따르는지
#   -> H_ransac == dlt(inliers, normalize=N) 이어야 함 (H diff == 0).
#      normalize=False와 True의 refit H는 서로 달라야 함 (noisy data).
#
# 실행: python tests/test_ransac_normalize_refit.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.pano.homography import dlt, ransac, reproj_error

SEED, ITERS, TAU = 7, 500, 3.0


def make_data(n: int, n_outlier: int, seed: int = 42):
    """알려진 H_true로 대응점 생성 + outlier 추가."""
    H_true = np.array([[1.1, 0.05, 20.0],
                       [0.03, 1.2, -15.0],
                       [1e-4, 2e-4, 1.0]])
    rng = np.random.default_rng(seed)
    src = rng.uniform(50, 450, (n, 2))
    src_h = np.c_[src, np.ones(n)]
    dst_h = (H_true @ src_h.T).T
    dst = dst_h[:, :2] / dst_h[:, 2:3]
    out_idx = rng.choice(n, n_outlier, replace=False)
    dst[out_idx] += rng.uniform(-120, 120, (n_outlier, 2))
    return src, dst, H_true


# ═══════════════════════════════════════════════════════════
# 테스트 1: normalize=False, refit=False -> best sample H 그대로 반환
# ═══════════════════════════════════════════════════════════
def test_no_refit_returns_best_sample():
    src, dst, _ = make_data(n=60, n_outlier=15)
    n = len(src)

    # 수동 RANSAC (ransac()과 같은 seed/순서)
    rng_manual = np.random.default_rng(SEED)
    best_count, best_H_manual, best_mask_manual = 0, None, None
    for _ in range(ITERS):
        idx = rng_manual.choice(n, 4, replace=False)
        try:
            H_cand = dlt(src[idx], dst[idx], normalize=False)
        except Exception:
            continue
        errs = reproj_error(H_cand, src, dst)
        mask = errs < TAU
        if mask.sum() > best_count:
            best_count = int(mask.sum())
            best_H_manual = H_cand
            best_mask_manual = mask

    H_out, inliers_out = ransac(src, dst, n_iter=ITERS, tau=TAU, seed=SEED,
                                normalize=False, refit=False)

    h_diff   = np.abs(H_out - best_H_manual).max()
    mask_eq  = np.array_equal(inliers_out, best_mask_manual)
    cnt_eq   = inliers_out.sum() == best_count

    print("=== TEST 1: normalize=False, refit=False -> best sample H ===")
    print(f"  manual best_count  = {best_count}")
    print(f"  ransac inlier_count= {inliers_out.sum()}")
    print(f"  H max diff (manual vs ransac): {h_diff:.2e}")
    print(f"  inlier count equal : {cnt_eq}")
    print(f"  inlier mask identical: {mask_eq}")
    assert h_diff == 0.0,          f"FAIL: H differs by {h_diff:.2e}"
    assert mask_eq,                 "FAIL: inlier mask does not match"
    print("  PASS")


# ═══════════════════════════════════════════════════════════
# 테스트 2: refit=True가 normalize 인자를 DLT에 전달하는지
# ═══════════════════════════════════════════════════════════
def test_refit_respects_normalize():
    # noisy data: 충분한 inlier가 있으면서 normalize 차이가 드러날 정도
    rng = np.random.default_rng(55)
    H_true = np.array([[1.2, 0.1, 30.0],
                       [0.05, 1.3, -20.0],
                       [3e-4, 1e-4, 1.0]])
    n = 80
    src = rng.uniform(0, 500, (n, 2))
    src_h = np.c_[src, np.ones(n)]
    dst_h = (H_true @ src_h.T).T
    dst = dst_h[:, :2] / dst_h[:, 2:3]
    # 20개 outlier + 각 inlier에 작은 noise
    noise = rng.normal(0, 0.5, (n, 2))
    dst += noise
    out_idx = rng.choice(n, 20, replace=False)
    dst[out_idx] += rng.uniform(-80, 80, (20, 2))

    # refit=True, normalize=False
    H_rf, inliers_rf = ransac(src, dst, n_iter=ITERS, tau=TAU, seed=SEED,
                               normalize=False, refit=True)
    # refit=True, normalize=True
    H_rt, inliers_rt = ransac(src, dst, n_iter=ITERS, tau=TAU, seed=SEED,
                               normalize=True,  refit=True)

    # 직접 재현: normalize=False refit
    # (첫 refit 전 inlier 마스크가 필요 — refit=False로 얻음)
    _, inliers_base = ransac(src, dst, n_iter=ITERS, tau=TAU, seed=SEED,
                              normalize=False, refit=False)

    H_manual_F = dlt(src[inliers_base], dst[inliers_base], normalize=False)
    H_manual_T = dlt(src[inliers_base], dst[inliers_base], normalize=True)

    diff_F = np.abs(H_rf - H_manual_F).max()
    diff_T = np.abs(H_rt - H_manual_T).max()
    mutual = np.abs(H_rf - H_rt).max()

    print("\n=== TEST 2: refit=True가 normalize 인자를 따르는지 ===")
    print(f"  refit(norm=F): inlier={inliers_rf.sum()}")
    print(f"  refit(norm=T): inlier={inliers_rt.sum()}")
    print(f"  H_rf vs dlt(inliers, norm=F): {diff_F:.2e}  (expected 0)")
    print(f"  H_rt vs dlt(inliers, norm=T): {diff_T:.2e}  (expected 0)")
    print(f"  H(norm=F) vs H(norm=T) max diff: {mutual:.2e}  (expected >1e-10)")

    assert diff_F < 1e-10, f"FAIL: refit(norm=F) H differs from dlt(norm=F): {diff_F:.2e}"
    assert diff_T < 1e-10, f"FAIL: refit(norm=T) H differs from dlt(norm=T): {diff_T:.2e}"
    assert mutual > 1e-10, (
        f"FAIL: normalize=F와 T의 refit H가 동일 ({mutual:.2e}) "
        "-> normalize 인자가 전달되지 않은 것으로 의심"
    )
    print("  PASS: refit DLT가 normalize 인자를 올바르게 전달함")


# ═══════════════════════════════════════════════════════════
# 테스트 3: RANSAC fallback 반환값 확인
# ═══════════════════════════════════════════════════════════
def test_fallback_returns_dlt_all_false_inliers():
    """
    tau=0.0 으로 fallback 강제 발동.
    reproj_error는 np.linalg.norm >= 0이므로 errs < 0은 항상 False.
    → 모든 iteration에서 inlier 0개 → best_count < 4 → fallback 진입.
    반환값:
      H       = dlt(src_all, dst_all, normalize)  — 전체 점으로 DLT
      inliers = np.zeros(n, bool)                 — all-False
    """
    import warnings
    rng = np.random.default_rng(99)
    H_true = np.array([[1.1, 0.0, 10.0],
                       [0.0, 1.1, -5.0],
                       [0.0, 0.0,  1.0]])
    n = 20
    src = rng.uniform(50, 450, (n, 2))
    src_h = np.c_[src, np.ones(n)]
    dst_h = (H_true @ src_h.T).T
    dst = dst_h[:, :2] / dst_h[:, 2:3]
    # tau=0.0: errs < 0 는 항상 False → 항상 0 inlier → fallback 보장

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        H_out, inliers_out = ransac(src, dst,
                                    n_iter=50, tau=0.0, seed=0,
                                    normalize=True, refit=False)
    # fallback warning이 발생해야 함
    fallback_warned = any("fallback" in str(w.message).lower() for w in w_list)

    # inliers: all-False
    all_false = not inliers_out.any()

    # H: dlt(src_all, dst_all, normalize=True) 와 동일해야 함
    H_expected = dlt(src, dst, normalize=True)
    h_diff = np.abs(H_out - H_expected).max()

    print("\n=== TEST 3: RANSAC fallback 반환값 ===")
    print(f"  fallback warning 발생: {fallback_warned}")
    print(f"  inliers all-False    : {all_false}  (sum={inliers_out.sum()})")
    print(f"  H vs dlt(all, norm=T): {h_diff:.2e}  (expected 0)")

    assert fallback_warned, "FAIL: fallback warning이 발생하지 않음"
    assert all_false, f"FAIL: inliers에 True가 있음 (sum={inliers_out.sum()})"
    assert h_diff < 1e-10, f"FAIL: H가 dlt(all)와 다름 ({h_diff:.2e})"
    print("  PASS: fallback -> H=dlt(all), inliers=all-False, warning 발생")


if __name__ == "__main__":
    test_no_refit_returns_best_sample()
    test_refit_respects_normalize()
    test_fallback_returns_dlt_all_false_inliers()
    print("\n모든 테스트 통과")
