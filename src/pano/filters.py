# filters.py — 가우시안 커널, 분리형 콘볼루션, Sobel 그래디언트, 다운샘플 (NumPy only)
# 경계 처리: reflect-101 패딩 (NumPy 'reflect' 모드 = OpenCV BORDER_REFLECT_101)
#   예) [a, b, c, d] → [c, b | a, b, c, d | c, b]  (경계 픽셀은 반사에 미포함)
import numpy as np


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """
    1D 가우시안 커널을 생성한다.

    크기 선택 이유:
      가우시안은 ±3σ 밖에서 최댓값의 0.1 % 미만이므로
      size = 6σ + 1 로 잘라도 에너지 손실이 무시 가능하다.
      | 1 비트 연산으로 항상 홀수를 보장한다 (짝수면 중심 픽셀이 없음).

    정규화 이유:
      커널 합을 1 로 맞춰야 블러 후 밝기가 보존된다.

    Returns
    -------
    k : (size,) float64
    """
    size = int(6 * sigma + 1) | 1          # 최소 1, 항상 홀수
    x = np.arange(size) - size // 2        # [-h, ..., 0, ..., h]
    k = np.exp(-x**2 / (2.0 * sigma**2))
    return k / k.sum()                      # 합 = 1 로 정규화


def _apply_1d(img: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """
    reflect-101 패딩 후 1D 커널 k 를 지정 축으로 슬라이딩 적용 (상관, correlation).

    구현 원리:
      padded 에서 커널 길이만큼 오프셋 슬라이스를 만들어 가중합한다.
        k = [k0, k1, k2]  →  out = k0*pad[0:N] + k1*pad[1:N+1] + k2*pad[2:N+2]
      이는 상관(correlation)이다. 대칭 커널(가우시안)에서는 콘볼루션과 같고,
      Sobel 차분 커널 [-1, 0, 1] 에서는 오른쪽-왼쪽 방향의 그래디언트를 준다.

    그레이(H,W) 와 컬러(H,W,3) 모두 지원한다.
    """
    pad = len(k) // 2
    # axis 방향으로만 패딩; 나머지 축은 그대로
    pad_width = [(pad, pad) if i == axis else (0, 0) for i in range(img.ndim)]
    padded = np.pad(img.astype(np.float64), pad_width, mode='reflect')

    out = np.zeros(img.shape, dtype=np.float64)
    for i, ki in enumerate(k):
        # axis 방향: i 번 오프셋 슬라이스; 나머지 축: 전체 선택
        sl = tuple(
            slice(i, i + img.shape[ax]) if ax == axis else slice(None)
            for ax in range(img.ndim)
        )
        out += ki * padded[sl]
    return out


def convolve_separable(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    같은 1D 커널 k 를 가로(axis=1) → 세로(axis=0) 순으로 적용한다.

    분리형 콘볼루션을 쓰는 이유:
      2D 가우시안 G(x,y) = g(x)·g(y) 로 인수분해되므로
      2D 커널을 직접 적용하면 O(N² · size²) 인데,
      1D 를 두 번 적용하면 O(N² · size · 2) 로 계산량이 줄어든다.

    Returns
    -------
    out : img 와 동일한 shape, float64
    """
    out = _apply_1d(img.astype(np.float64), k, axis=1)  # 수평 방향
    out = _apply_1d(out, k, axis=0)                      # 수직 방향
    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """
    가우시안 블러. gaussian_kernel_1d → convolve_separable 를 사용한다.

    Returns
    -------
    out : img 와 동일한 shape, float64
    """
    k = gaussian_kernel_1d(sigma)
    return convolve_separable(img, k)


def gradients(
    img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sobel 커널로 x/y 그래디언트, 크기, 방향을 계산한다.

    Sobel 커널의 분리형 표현:
      Gx = [1,2,1]^T (수직 평활) × [-1,0,1] (수평 차분)
        → [[-1,0,1],[-2,0,2],[-1,0,1]]
      Gy = [-1,0,1]^T (수직 차분) × [1,2,1] (수평 평활)
        → [[-1,-2,-1],[0,0,0],[1,2,1]]

    평활 커널 [1,2,1] 을 쓰는 이유:
      단순 차분 [-1,0,1] 은 노이즈에 취약하다.
      수직(또는 수평) 방향으로 먼저 가우시안-유사 평활을 적용해
      노이즈를 억제한 뒤 차분을 취한다.

    Returns
    -------
    dx    : (H, W) float64  — 수평 방향 그래디언트
    dy    : (H, W) float64  — 수직 방향 그래디언트
    mag   : (H, W) float64  — 그래디언트 크기  √(dx²+dy²)
    angle : (H, W) float64  — 그래디언트 방향  arctan2(dy, dx) ∈ [-π, π]
    """
    img_f  = img.astype(np.float64)
    smooth = np.array([1.0, 2.0, 1.0])   # 평활 커널 (합 = 4)
    diff   = np.array([-1.0, 0.0, 1.0])  # 중앙 차분 커널

    # Gx: 먼저 수직(axis=0) 평활 → 수평(axis=1) 차분
    dx = _apply_1d(_apply_1d(img_f, smooth, axis=0), diff, axis=1)
    # Gy: 먼저 수평(axis=1) 평활 → 수직(axis=0) 차분
    dy = _apply_1d(_apply_1d(img_f, smooth, axis=1), diff, axis=0)

    mag   = np.sqrt(dx**2 + dy**2)
    angle = np.arctan2(dy, dx)
    return dx, dy, mag, angle


def downsample_half(img: np.ndarray) -> np.ndarray:
    """
    2배 다운샘플링: 짝수 행·열(0, 2, 4, …)만 선택한다.

    주의: 앨리어싱 방지를 위해 호출 전에 gaussian_blur 를 적용해야 한다.
      (SIFT 스케일 공간에서는 sift_detect.py 에서 블러 후 이 함수를 호출)

    .copy() 이유:
      슬라이스(::2)는 비연속 메모리 뷰를 반환하므로 이후 연산에서
      의도치 않은 stride 버그가 발생할 수 있다.

    Returns
    -------
    out : (H//2, W//2, ...) — 입력의 절반 크기, 원본 dtype 유지
    """
    return img[::2, ::2].copy()
