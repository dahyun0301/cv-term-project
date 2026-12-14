"""합성 데이터로 warp / blend / chain 모듈 단위 테스트."""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src.pano.warp  import inverse_warp, forward_warp, canvas_shape
from src.pano.blend import alpha_blend
from src.pano.chain import chain_to_reference


# ════════════════════════════════════════════════════════════════════════
# warp.py
# ════════════════════════════════════════════════════════════════════════

def _solid_rgb(h, w, color=(200, 100, 50)):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def test_inverse_warp_identity():
    """항등 호모그래피 → 출력이 입력과 동일 (유효 픽셀만 비교)."""
    src = _solid_rgb(60, 80)
    H   = np.eye(3, dtype=np.float64)
    warped, mask = inverse_warp(src, H, (60, 80), mode='nearest')
    assert warped.shape == (60, 80, 3)
    assert mask.all()
    np.testing.assert_array_equal(warped, src)


def test_inverse_warp_bilinear_identity():
    warped, mask = inverse_warp(_solid_rgb(50, 70), np.eye(3), (50, 70), mode='bilinear')
    assert warped.shape == (50, 70, 3)
    assert mask.all()


def test_inverse_warp_translation():
    """순수 평행이동 H: src를 오른쪽으로 10px 옮긴 출력."""
    src = _solid_rgb(60, 80, (255, 0, 0))
    H = np.eye(3, dtype=np.float64)
    H[0, 2] = 10.0   # x += 10
    warped, mask = inverse_warp(src, H, (60, 90), mode='nearest')
    # x=0..9 는 src 범위 밖 → invalid
    assert not mask[:, :10].any()
    assert mask[:, 10:].all()
    # 유효 영역: R=255, G=0, B=0
    np.testing.assert_array_equal(warped[:, 10:, 0], 255)
    np.testing.assert_array_equal(warped[:, 10:, 1], 0)
    np.testing.assert_array_equal(warped[:, 10:, 2], 0)


def test_inverse_warp_modes_close():
    """nearest와 bilinear 출력이 같은 영역에서 크게 다르지 않음 (단색 이미지)."""
    src = _solid_rgb(40, 60, (128, 64, 32))
    H   = np.eye(3, dtype=np.float64)
    H[0, 2] = 2.3
    w_n, mk_n = inverse_warp(src, H, (40, 65), mode='nearest')
    w_b, mk_b = inverse_warp(src, H, (40, 65), mode='bilinear')
    common = mk_n & mk_b
    diff = np.abs(w_n[common].astype(int) - w_b[common].astype(int)).max()
    assert diff <= 2, f"nearest vs bilinear 최대 차이 {diff}"


def test_forward_warp_identity():
    src = _solid_rgb(50, 60, (100, 150, 200))
    warped, mask = forward_warp(src, np.eye(3), (50, 60))
    assert warped.shape == (50, 60, 3)
    # 단색이므로 유효 픽셀 값이 모두 같아야 함
    assert (warped[mask] == np.array([100, 150, 200], dtype=np.uint8)).all()


def test_canvas_shape_basic():
    """H 목록이 2개 항등 → 출력 shape이 단일 프레임과 같음."""
    Hs = [np.eye(3), np.eye(3)]
    out_shape, (tx, ty) = canvas_shape(Hs, (100, 150))
    assert out_shape == (100, 150)
    assert abs(tx) < 1 and abs(ty) < 1


def test_canvas_shape_translation():
    """두 번째 H가 오른쪽으로 100px 평행이동 → 캔버스가 더 넓어야 함."""
    H1 = np.eye(3, dtype=np.float64)
    H2 = np.eye(3, dtype=np.float64); H2[0, 2] = 100.0
    out_shape, _ = canvas_shape([H1, H2], (100, 200))
    assert out_shape[1] > 200   # 너비가 200보다 커야 함


# ════════════════════════════════════════════════════════════════════════
# blend.py
# ════════════════════════════════════════════════════════════════════════

def _side_by_side_masks(h, w):
    """왼쪽 절반 = mask_a, 오른쪽 절반 = mask_b, 중간 25% overlap."""
    mask_a = np.zeros((h, w), bool)
    mask_b = np.zeros((h, w), bool)
    mask_a[:, : w * 3 // 4] = True
    mask_b[:, w // 4 :]     = True
    return mask_a, mask_b


def test_blend_only_a():
    """mask_b 없는 영역 → img_a 값 그대로."""
    h, w = 40, 80
    img_a = np.full((h, w, 3), 100, dtype=np.uint8)
    img_b = np.full((h, w, 3), 200, dtype=np.uint8)
    mask_a = np.zeros((h, w), bool); mask_a[:, :30] = True
    mask_b = np.zeros((h, w), bool); mask_b[:, 50:] = True
    out = alpha_blend(img_a, mask_a, img_b, mask_b, band_width=0)
    # 겹치지 않는 A 구간
    np.testing.assert_array_equal(out[:, :30], 100)


def test_blend_hard_seam():
    """band_width=0 → overlap에서 img_b가 덮어씀."""
    h, w = 30, 60
    img_a = np.full((h, w, 3), 50,  dtype=np.uint8)
    img_b = np.full((h, w, 3), 150, dtype=np.uint8)
    mask_a, mask_b = _side_by_side_masks(h, w)
    out = alpha_blend(img_a, mask_a, img_b, mask_b, band_width=0)
    overlap = mask_a & mask_b
    np.testing.assert_array_equal(out[overlap], 150)


def test_blend_whole_midpoint():
    """band_width='whole' → overlap 중심 픽셀이 약 50:50 혼합."""
    h, w = 10, 100
    img_a = np.full((h, w, 3), 0,   dtype=np.uint8)
    img_b = np.full((h, w, 3), 200, dtype=np.uint8)
    # overlap = 전체 (둘 다 True)
    mask_a = np.ones((h, w), bool)
    mask_b = np.ones((h, w), bool)
    out = alpha_blend(img_a, mask_a, img_b, mask_b, band_width='whole')
    mid_col = w // 2
    mid_val = int(out[0, mid_col, 0])
    assert 80 <= mid_val <= 120, f"중심 픽셀 혼합값 {mid_val} (기댓값 ≈100)"


def test_blend_band_n_edges():
    """band_width=N → overlap 왼쪽 끝은 img_a, 오른쪽 끝은 img_b 에 가까워야 함."""
    h, w = 10, 200
    img_a = np.full((h, w, 3), 0,   dtype=np.uint8)
    img_b = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_a = np.ones((h, w), bool)
    mask_b = np.ones((h, w), bool)
    out = alpha_blend(img_a, mask_a, img_b, mask_b, band_width=100)
    # 왼쪽 가장자리(x=0): α_a≈1 → 값≈0
    assert int(out[0, 0, 0]) < 10
    # 오른쪽 가장자리(x=199): α_a≈0 → 값≈255
    assert int(out[0, 199, 0]) > 240


def test_blend_no_overlap():
    """겹침 없음 → 각 영역에 원본 값."""
    h, w = 20, 60
    img_a = np.full((h, w, 3), 11, dtype=np.uint8)
    img_b = np.full((h, w, 3), 22, dtype=np.uint8)
    mask_a = np.zeros((h, w), bool); mask_a[:, :20] = True
    mask_b = np.zeros((h, w), bool); mask_b[:, 40:] = True
    out = alpha_blend(img_a, mask_a, img_b, mask_b)
    np.testing.assert_array_equal(out[:, :20], 11)
    np.testing.assert_array_equal(out[:, 40:], 22)
    np.testing.assert_array_equal(out[:, 20:40], 0)


# ════════════════════════════════════════════════════════════════════════
# chain.py
# ════════════════════════════════════════════════════════════════════════

def _dummy_H(tx, ty):
    H = np.eye(3, dtype=np.float64)
    H[0, 2] = tx; H[1, 2] = ty
    return H


def test_chain_ref0_identity():
    """ref=0 → chain[0]은 항등행렬."""
    Hs = [_dummy_H(10, 0), _dummy_H(20, 0)]
    chain = chain_to_reference(Hs, ref_idx=0)
    np.testing.assert_allclose(chain[0], np.eye(3))


def test_chain_ref0_forward():
    """H[0]이 10px 평행이동 → chain[1]은 inv(H[0]) = -10px."""
    Hs = [_dummy_H(10, 0)]
    chain = chain_to_reference(Hs, ref_idx=0)
    # chain[1] @ [10, 0, 1] = [0, 0, 1]  (역방향)
    p = chain[1] @ np.array([10., 0., 1.])
    p /= p[2]
    np.testing.assert_allclose(p[:2], [0., 0.], atol=1e-9)


def test_chain_ref_middle():
    """3개 프레임, ref=1 → chain[1]=I, chain[0]= H[0], chain[2]= inv(H[1])."""
    H0 = _dummy_H(5, 0)
    H1 = _dummy_H(0, 7)
    Hs = [H0, H1]
    chain = chain_to_reference(Hs, ref_idx=1)
    np.testing.assert_allclose(chain[1], np.eye(3), atol=1e-10)
    np.testing.assert_allclose(chain[0], H0, atol=1e-10)
    np.testing.assert_allclose(chain[2], np.linalg.inv(H1), atol=1e-10)


def test_chain_length():
    n_pairs = 5
    Hs = [np.eye(3) for _ in range(n_pairs)]
    chain = chain_to_reference(Hs, ref_idx=0)
    assert len(chain) == n_pairs + 1


def test_chain_roundtrip():
    """chain[k] @ chain[k]^-1 ≈ I."""
    rng = np.random.default_rng(0)
    Hs = []
    for _ in range(4):
        H = np.eye(3)
        H[:2, 2] = rng.uniform(-20, 20, 2)
        Hs.append(H)
    chain = chain_to_reference(Hs, ref_idx=2)
    for k, C in enumerate(chain):
        err = np.linalg.norm(C @ np.linalg.inv(C) - np.eye(3))
        assert err < 1e-8, f"chain[{k}] roundtrip 오차 {err}"


if __name__ == '__main__':
    # unittest 없이도 직접 함수 호출로 테스트
    funcs = [(n, v) for n, v in globals().items() if n.startswith('test_')]
    passed = failed = 0
    for name, fn in funcs:
        try:
            fn()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {name}  --  {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
