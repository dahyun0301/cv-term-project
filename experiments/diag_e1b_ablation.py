# experiments/diag_e1b_ablation.py
# E1b ablation: 최종본(ori_gauss+edge_kps+subpixel)에서 플래그 하나씩 제거
# 사용법: python experiments/diag_e1b_ablation.py
import os, sys, csv, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))

import numpy as np
import cv2

from src.pano.sift_desc import _assign_oris_multi, _describe_multi
from src.pano.sift_detect import build_scale_space, dog, _find_extrema_with_info
from src.pano.filters import gradients as grad_fn
from src.pano.match import ratio_test_match
from test_pairs import downscaled_copy, rotated_copy, correct_matches

FRAME0 = os.path.join(os.path.dirname(__file__), '..', 'data', 'frames',
                      'set1_take4', 'frame_000.jpg')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'E1b', 'ablation')

N_OCT, N_SC, SIG0 = 4, 5, 1.6
SEP  = "=" * 76
SEP2 = "-" * 76

# ── ablation 구성 ─────────────────────────────────────────────────────────────
# 최종본: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, subpixel=T
# 하나씩 제거

CONFIGS = {
    'final':      dict(rotate_grid=True, contrast_kps=True,
                       ori_gauss=True,  edge_kps=True,  subpixel=True),
    '-ori_gauss': dict(rotate_grid=True, contrast_kps=True,
                       ori_gauss=False, edge_kps=True,  subpixel=True),
    '-edge_kps':  dict(rotate_grid=True, contrast_kps=True,
                       ori_gauss=True,  edge_kps=False, subpixel=True),
    '-subpixel':  dict(rotate_grid=True, contrast_kps=True,
                       ori_gauss=True,  edge_kps=True,  subpixel=False),
}
CONFIG_ORDER = ['final', '-ori_gauss', '-edge_kps', '-subpixel']


# ── 내부 파이프라인 (angle/sigma 반환) ───────────────────────────────────────

def _pipeline(gray, ori_gauss=False, edge_kps=False, subpixel=False):
    """반환: xy, desc, ang, sig, ss, xy_det, sigs_det, oct_idxs, s_idxs"""
    g   = gray.astype(np.float64)
    ss  = build_scale_space(g, N_OCT, N_SC, SIG0)
    dgs = dog(ss)
    xy_det, sigs_det, oct_idxs, s_idxs = _find_extrema_with_info(
        dgs, subpixel=subpixel, contrast_kps=True, edge_kps=edge_kps)
    if len(xy_det) == 0:
        z2 = np.zeros((0, 2)); z1 = np.zeros(0); zi = np.zeros(0, int)
        return z2, np.zeros((0, 128), np.float32), z1, z1, ss, z2, z1, zi, zi
    xy_ori, ang_ori, sig_ori, oct_ori, s_ori = _assign_oris_multi(
        ss, xy_det, sigs_det, oct_idxs, s_idxs,
        multi_ori=False, ori_gauss=ori_gauss)
    desc = _describe_multi(ss, xy_ori, ang_ori, sig_ori, oct_ori, s_ori,
                           rotate_grid=True, trilinear=False, clip_desc=False)
    return xy_ori, desc, ang_ori, sig_ori, ss, xy_det, sigs_det, oct_idxs, s_idxs


def _ambiguous_ratio(scale_space, xy_det, sig_det, oct_idxs, s_idxs, ori_gauss=False):
    """36-bin 히스토그램 2번째 봉우리 ≥ 80% 최고점 비율."""
    n_bins = 36
    bin_w  = 2 * np.pi / n_bins
    grad_cache = {}
    ambig = total = 0
    for i in range(len(xy_det)):
        oct_idx   = int(oct_idxs[i])
        s_idx     = int(s_idxs[i])
        sigma_abs = float(sig_det[i])
        oct_scale = 2.0 ** oct_idx
        sigma_oct = sigma_abs / oct_scale
        r         = max(int(round(8.0 * sigma_oct)), 1)
        key = (oct_idx, s_idx)
        if key not in grad_cache:
            img = scale_space[oct_idx][s_idx + 1]
            _, _, mag_img, ang_img = grad_fn(img.astype(np.float64))
            grad_cache[key] = (mag_img, ang_img)
        mag_img, ang_img = grad_cache[key]
        Ho, Wo = mag_img.shape
        cx_oct = xy_det[i, 0] / oct_scale; cy_oct = xy_det[i, 1] / oct_scale
        ci_oct = int(round(cx_oct));        ri_oct = int(round(cy_oct))
        r0 = max(ri_oct - r, 0);  r1 = min(ri_oct + r + 1, Ho)
        c0 = max(ci_oct - r, 0);  c1 = min(ci_oct + r + 1, Wo)
        if r1 <= r0 or c1 <= c0:
            continue
        mags = mag_img[r0:r1, c0:c1].copy()
        angs = ang_img[r0:r1, c0:c1] % (2 * np.pi)
        if ori_gauss:
            sigma_w = 1.5 * sigma_oct
            rows = np.arange(r0, r1) - ri_oct
            cols = np.arange(c0, c1) - ci_oct
            RR, CC = np.meshgrid(rows, cols, indexing='ij')
            mags = mags * np.exp(-(RR**2 + CC**2) / (2 * sigma_w**2))
        hist = np.zeros(n_bins)
        np.add.at(hist, (angs / bin_w).astype(int) % n_bins, mags)
        pk = hist.max()
        if pk == 0:
            continue
        total += 1
        h2 = hist.copy(); h2[np.argmax(h2)] = 0
        if h2.max() >= 0.8 * pk:
            ambig += 1
    return ambig / max(total, 1), total, ambig


def _find_reproj_pairs(xy_a, sig_a, xy_b, sig_b, T, pos_tol=2.0, scale_tol=0.5):
    sx   = float(np.sqrt(T[0, 0]**2 + T[1, 0]**2))
    ph   = np.c_[xy_a, np.ones(len(xy_a))] @ T.T
    proj = ph[:, :2] / ph[:, 2:3]
    ia, ib = [], []
    for i in range(len(xy_a)):
        dists     = np.linalg.norm(xy_b - proj[i], axis=1)
        exp_sig_b = sig_a[i] * sx
        scale_ok  = np.abs(np.log2(sig_b / (exp_sig_b + 1e-12))) < scale_tol
        ok        = (dists < pos_tol) & scale_ok
        js        = np.where(ok)[0]
        if len(js) > 0:
            j = int(js[np.argmin(dists[js])])
            ia.append(i); ib.append(j)
    return np.array(ia, int), np.array(ib, int)


def circ_err(diff_rad, exp_rad):
    e1 = np.abs(((diff_rad - exp_rad) + np.pi) % (2*np.pi) - np.pi)
    e2 = np.abs(((diff_rad + exp_rad) + np.pi) % (2*np.pi) - np.pi)
    return np.minimum(e1, e2)


def _write_txt(out_dir, name, lines):
    path = os.path.join(out_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines) + "\n")
    print(f"저장: {path}")


def _write_csv(out_dir, name, rows, header):
    path = os.path.join(out_dir, name)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(header)
        for r in rows:
            wr.writerow(r)
    print(f"저장: {path}")


# ── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    gray0 = cv2.imread(FRAME0, cv2.IMREAD_GRAYSCALE)
    assert gray0 is not None, f"프레임을 읽을 수 없음: {FRAME0}"

    # 조건 목록: (cname, img_b, T)
    conditions = []
    for f in (1.5, 2.0, 3.0):
        img_b, T = downscaled_copy(gray0, f)
        conditions.append((f"{f:.1f}x 축소", img_b, T))
    for a in (15, 30, 90):
        img_b, T = rotated_copy(gray0, a)
        conditions.append((f"{a}deg 회전", img_b, T))

    # ── 각 config별 파이프라인 실행 ──────────────────────────────────────────
    # frame0 kps
    frame0_data = {}   # cfg_name → (xy, desc, ang, sig, ss, xy_det, sigs_det, oct, s)
    print("frame0 파이프라인 실행 중...")
    for cfg_name in CONFIG_ORDER:
        flags = CONFIGS[cfg_name]
        result = _pipeline(gray0,
                           ori_gauss=flags['ori_gauss'],
                           edge_kps=flags['edge_kps'],
                           subpixel=flags['subpixel'])
        frame0_data[cfg_name] = result
        print(f"  {cfg_name:<12}: kps={len(result[0])}")

    # 조건별 파이프라인 실행
    cond_data = {}   # (cfg_name, cname) → (xy_b, desc_b)
    print("\n조건 이미지 파이프라인 실행 중...")
    for cfg_name in CONFIG_ORDER:
        flags = CONFIGS[cfg_name]
        for cname, img_b, T in conditions:
            xy_b, desc_b, *_ = _pipeline(img_b,
                                          ori_gauss=flags['ori_gauss'],
                                          edge_kps=flags['edge_kps'],
                                          subpixel=flags['subpixel'])
            cond_data[(cfg_name, cname)] = (xy_b, desc_b)
        print(f"  {cfg_name:<12}: 조건 파이프라인 완료")

    # ── [매칭] 4구성 × 6조건 ──────────────────────────────────────────────────
    print("\n[매칭] 4구성 × 6조건 비교")
    match_results = {}   # (cfg_name, cname) → (kp_a, kp_b, n_m, n_ok, prec)
    csv_rows = []

    for cfg_name in CONFIG_ORDER:
        xy0, desc0, *_ = frame0_data[cfg_name]
        for cname, img_b, T in conditions:
            xy_b, desc_b = cond_data[(cfg_name, cname)]
            m  = ratio_test_match(desc0, desc_b)
            ok = correct_matches(xy0, xy_b, m, T) if len(m) else np.zeros(0, bool)
            n_m  = len(m)
            n_ok = int(ok.sum())
            prec = float(ok.mean()) if len(ok) else 0.0
            match_results[(cfg_name, cname)] = (len(xy0), len(xy_b), n_m, n_ok, prec)
            csv_rows.append((cfg_name, cname, len(xy0), len(xy_b), n_m, n_ok, f"{prec:.4f}"))

    _write_csv(OUT_DIR, 'ablation_matches.csv', csv_rows,
               ['config', 'condition', 'kps_a', 'kps_b', 'matches', 'correct', 'precision'])

    # ── [1] final config의 15° orientation accuracy ───────────────────────────
    print("\n[1] 최종본 15° orientation accuracy")
    final_xy0  = frame0_data['final'][0]
    final_ang0 = frame0_data['final'][2]
    final_sig0 = frame0_data['final'][3]

    # 15° 회전 조건
    cname_15 = "15deg 회전"
    T15 = [T for cname, _, T in conditions if cname == cname_15][0]
    final_xy_b15, _, final_ang_b15, final_sig_b15, *_ = _pipeline(
        [img_b for cname, img_b, _ in conditions if cname == cname_15][0],
        ori_gauss=True, edge_kps=True, subpixel=True)

    ia15, ib15 = _find_reproj_pairs(final_xy0, final_sig0,
                                     final_xy_b15, final_sig_b15, T15)
    exp_r = np.deg2rad(15.0)
    if len(ia15) > 0:
        err15 = circ_err((final_ang_b15[ib15] - final_ang0[ia15]) % (2*np.pi), exp_r)
        med_err_15 = float(np.rad2deg(np.median(err15)))
        pct10_15   = float((np.rad2deg(err15) < 10).mean())
    else:
        med_err_15, pct10_15 = float('nan'), float('nan')

    # ── [2] final config ambiguous ratio ─────────────────────────────────────
    print("[2] 최종본 ambiguous orientation 비율")
    *_, ss_f, xy_det_f, sigs_det_f, oct_f, s_f = frame0_data['final']
    ab_f, tb_f, nb_f = _ambiguous_ratio(ss_f, xy_det_f, sigs_det_f, oct_f, s_f,
                                        ori_gauss=True)

    # ══════════════════════════════════════════════════════════════════════════
    # 보고서 출력
    # ══════════════════════════════════════════════════════════════════════════
    cnames = [c for c, _, _ in conditions]
    cfg_labels = {
        'final':      '최종본(O+E+S)',
        '-ori_gauss': '-ori_gauss',
        '-edge_kps':  '-edge_kps ',
        '-subpixel':  '-subpixel ',
    }

    lines = [SEP,
             "E1b ablation — frame_000.jpg",
             "  최종본: rotate_grid=T, contrast_kps=T, ori_gauss=T, edge_kps=T, subpixel=T",
             "  ablation: 플래그 하나씩 OFF",
             SEP, ""]

    # ── 최종본 단독 요약 ──────────────────────────────────────────────────────
    final_kps_a = frame0_data['final'][0].shape[0]
    lines += [SEP2,
              f"최종본(step3) 기본 정보",
              f"  frame0 kps: {final_kps_a}",
              f"  [1] 15° median orientation error: {med_err_15:.1f}°  (±10° 비율: {pct10_15:.1%}, 쌍={len(ia15)})",
              f"  [2] ambiguous orientation: {nb_f}/{tb_f} = {ab_f:.1%}",
              ""]

    # ── 매칭 비교 표 ─────────────────────────────────────────────────────────
    lines += [SEP2,
              "[매칭] 4구성 × 6조건 — kps_a | kps_b | 매칭 | 정답 | precision",
              ""]

    # 헤더
    hdr = f"  {'조건':<12}  " + "  ".join(f"{'kps_a':>5} {'kps_b':>5} {'m':>4} {'ok':>4} {'prec':>6}"
                                           for _ in CONFIG_ORDER)
    sub = f"  {'':12}  " + "  ".join(f"{cfg_labels[c]:>26}" for c in CONFIG_ORDER)
    lines.append(sub)
    lines.append(hdr)
    lines.append("  " + "-" * (12 + 2 + 26 * 4 + 2 * 3))

    for cname in cnames:
        row = f"  {cname:<12}  "
        for cfg_name in CONFIG_ORDER:
            ka, kb, nm, nok, prec = match_results[(cfg_name, cname)]
            row += f"{ka:>5} {kb:>5} {nm:>4} {nok:>4} {prec:>6.1%}  "
        lines.append(row.rstrip())
    lines.append("")

    # ── precision 비교 (차이 강조) ───────────────────────────────────────────
    lines += [SEP2,
              "[precision 차이] final 대비 각 ablation의 Δprecision",
              f"  {'조건':<12}  {'final':>8}  "
              f"{'-ori_gauss':>10}  {'Δ':>6}  "
              f"{'-edge_kps':>10}  {'Δ':>6}  "
              f"{'-subpixel':>10}  {'Δ':>6}"]
    lines.append("  " + "-" * 80)

    for cname in cnames:
        p_f  = match_results[('final',      cname)][4]
        p_og = match_results[('-ori_gauss', cname)][4]
        p_ek = match_results[('-edge_kps',  cname)][4]
        p_sp = match_results[('-subpixel',  cname)][4]
        d_og = p_og - p_f
        d_ek = p_ek - p_f
        d_sp = p_sp - p_f

        def fmt_d(d): return f"{'+' if d>=0 else ''}{d:>+6.1%}"

        lines.append(
            f"  {cname:<12}  {p_f:>8.1%}  "
            f"{p_og:>10.1%}  {fmt_d(d_og):>7}  "
            f"{p_ek:>10.1%}  {fmt_d(d_ek):>7}  "
            f"{p_sp:>10.1%}  {fmt_d(d_sp):>7}")
    lines.append("")

    # ── kps 수 비교 ──────────────────────────────────────────────────────────
    lines += [SEP2,
              "[kps_a] frame0의 key point 수 (4구성 비교)",
              f"  {'구성':<14}  {'kps':>6}"]
    for cfg_name in CONFIG_ORDER:
        kps_a = frame0_data[cfg_name][0].shape[0]
        lines.append(f"  {cfg_labels[cfg_name]:<14}  {kps_a:>6}")
    lines.append("")

    _write_txt(OUT_DIR, 'diag.txt', lines)

    # stdout 에도 출력
    print()
    for ln in lines:
        print(ln)

    print(f"\n완료 → {OUT_DIR}/")


if __name__ == '__main__':
    main()
