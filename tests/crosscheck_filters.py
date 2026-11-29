"""
crosscheck_filters.py — filters.py 를 OpenCV 결과와 비교 검증
(tests/ 및 crosscheck_*.py 에서만 금지 함수 사용 허용)

실행: python tests/crosscheck_filters.py
"""
import sys
import os

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # 화면 없이 파일로 저장
import matplotlib.pyplot as plt

# 프로젝트 루트를 경로에 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pano.filters import (
    gaussian_kernel_1d,
    gaussian_blur,
    gradients,
    downsample_half,
)

RESULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'results', 'debug')
os.makedirs(RESULT_DIR, exist_ok=True)

RNG = np.random.default_rng(42)


def make_test_image() -> np.ndarray:
    """검증용 합성 이미지: 그래디언트 + 가우시안 노이즈."""
    h, w = 256, 256
    # 수평 그래디언트 배경
    base = np.tile(np.linspace(0, 255, w), (h, 1))
    # 수직 성분 추가
    base += np.tile(np.linspace(0, 128, h)[:, None], (1, w))
    # 랜덤 노이즈
    base += RNG.normal(0, 15, base.shape)
    return np.clip(base, 0, 255).astype(np.float64)


# ---------------------------------------------------------------------------
# 1. gaussian_blur vs cv2.GaussianBlur
# ---------------------------------------------------------------------------

def check_gaussian_blur(img: np.ndarray) -> dict:
    """
    sigma 별로 MAE 와 최대 오차를 측정한다.

    비교 조건:
      - 커널 크기: 양쪽 모두 gaussian_kernel_1d 로 계산한 size 사용
      - 경계: BORDER_REFLECT_101 (NumPy 'reflect' 모드와 동일)
    """
    sigmas = [0.5, 1.0, 1.6, 2.0, 3.0]
    results = {}
    print("=" * 55)
    print("  Gaussian Blur  (우리 구현 vs cv2.GaussianBlur)")
    print("=" * 55)
    print(f"  {'sigma':>5}  {'ksize':>5}  {'MAE':>10}  {'MaxErr':>10}")
    print("-" * 55)

    for sigma in sigmas:
        k     = gaussian_kernel_1d(sigma)
        ksize = len(k)  # 양쪽 동일 크기 사용

        mine   = gaussian_blur(img, sigma)
        ref    = cv2.GaussianBlur(
            img, (ksize, ksize), sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )

        mae     = float(np.mean(np.abs(mine - ref)))
        max_err = float(np.max(np.abs(mine - ref)))
        results[sigma] = (mae, max_err, mine, ref)

        status = "OK" if max_err < 1e-6 else "WARN"
        print(f"  {sigma:>5.1f}  {ksize:>5}  {mae:>10.2e}  {max_err:>10.2e}  [{status}]")

    return results


# ---------------------------------------------------------------------------
# 2. gradients (dx, dy) vs cv2.Sobel
# ---------------------------------------------------------------------------

def check_gradients(img: np.ndarray) -> dict:
    """
    dx, dy 각각의 MAE 와 최대 오차를 측정한다.

    비교 조건:
      - ksize=3 Sobel 커널
      - 경계: BORDER_REFLECT_101
    """
    dx_mine, dy_mine, _, _ = gradients(img)
    dx_ref = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3,
                       borderType=cv2.BORDER_REFLECT_101)
    dy_ref = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3,
                       borderType=cv2.BORDER_REFLECT_101)

    print("\n" + "=" * 55)
    print("  Sobel Gradient  (우리 구현 vs cv2.Sobel ksize=3)")
    print("=" * 55)
    print(f"  {'방향':>5}  {'MAE':>10}  {'MaxErr':>10}")
    print("-" * 55)

    results = {}
    for name, mine, ref in [('dx', dx_mine, dx_ref), ('dy', dy_mine, dy_ref)]:
        mae     = float(np.mean(np.abs(mine - ref)))
        max_err = float(np.max(np.abs(mine - ref)))
        results[name] = (mae, max_err, mine, ref)
        status  = "OK" if max_err < 1e-6 else "WARN"
        print(f"  {name:>5}  {mae:>10.2e}  {max_err:>10.2e}  [{status}]")

    return results


# ---------------------------------------------------------------------------
# 3. downsample_half
# ---------------------------------------------------------------------------

def check_downsample(img: np.ndarray) -> None:
    """픽셀 값이 정확히 보존되는지(::2 선택) 확인한다."""
    down = downsample_half(img)
    expected = img[::2, ::2]
    max_err = float(np.max(np.abs(down - expected)))
    status  = "OK" if max_err == 0.0 else "FAIL"
    print("\n" + "=" * 55)
    print("  downsample_half")
    print("=" * 55)
    print(f"  입력 shape: {img.shape}  →  출력 shape: {down.shape}")
    print(f"  픽셀 값 보존 오차: {max_err:.2e}  [{status}]")


# ---------------------------------------------------------------------------
# 4. 시각적 디버그 그림 저장
# ---------------------------------------------------------------------------

def save_debug_figure(
    img: np.ndarray,
    blur_results: dict,
    grad_results: dict,
) -> None:
    """
    비교 결과를 한 그림에 담아 results/debug/filters_check.png 에 저장.

    확인 포인트:
      - 상단 행: 원본 / 블러(σ=1.6) / 오차 × 10
      - 하단 행: dx 그래디언트 / dy 그래디언트 / 오차(dx)
    """
    sigma_demo = 1.6
    _, _, mine_blur, ref_blur = blur_results[sigma_demo]
    _, _, mine_dx, ref_dx = grad_results['dx']
    _, _, mine_dy, _      = grad_results['dy']

    diff_blur = np.abs(mine_blur - ref_blur) * 10   # 10배 확대
    diff_dx   = np.abs(mine_dx   - ref_dx)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle(
        'filters.py 교차 검증 (우리 구현 vs OpenCV)\n'
        '왼쪽부터: 원본 / 우리 결과 / 오차',
        fontsize=12,
    )

    def _show(ax, data, title, cmap='gray', vmin=None, vmax=None):
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9)
        ax.axis('off')

    # 상단: Gaussian blur
    _show(axes[0, 0], img,         '원본')
    _show(axes[0, 1], mine_blur,   f'gaussian_blur(σ={sigma_demo})')
    _show(axes[0, 2], diff_blur,   '|오차| × 10  (거의 0이어야 함)', vmin=0)

    # 하단: 그래디언트
    vmax_g = np.percentile(np.abs(mine_dx), 99)
    _show(axes[1, 0], mine_dx, 'gradients → dx', cmap='RdBu_r',
          vmin=-vmax_g, vmax=vmax_g)
    _show(axes[1, 1], mine_dy, 'gradients → dy', cmap='RdBu_r',
          vmin=-vmax_g, vmax=vmax_g)
    _show(axes[1, 2], diff_dx, '|dx 오차|  (거의 0이어야 함)', vmin=0)

    out_path = os.path.join(RESULT_DIR, 'filters_check.png')
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\n  → 그림 저장: {out_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    img = make_test_image()
    print(f"\n테스트 이미지: {img.shape}, dtype={img.dtype}, "
          f"범위=[{img.min():.1f}, {img.max():.1f}]\n")

    blur_results = check_gaussian_blur(img)
    grad_results = check_gradients(img)
    check_downsample(img)
    save_debug_figure(img, blur_results, grad_results)

    print("\n모든 검사 완료.")
