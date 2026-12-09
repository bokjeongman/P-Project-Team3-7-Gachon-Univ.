# 네덜란드 고도화 데이터: 128 패치 + 경사도·음영기복도 채널
# 입력: 2_합성오류_errors/*.npz 의 dem_err (오류 넣은 고도). 원본 dem은 쓰지 않음 (정답 누수 방지)
# 블록 방향: 행이 커질수록 남쪽, 열이 커질수록 동쪽 (nl_inject.py에서 북쪽이 위로 오게 이어 붙임)
import numpy as np

CELL = 5.0                  # m
AZIMUTH, ALTITUDE = 315.0, 45.0   # 음영기복도 빛 방향 (GDAL 기본값: 북서쪽, 고도각 45°)


def _slope_along(z, valid, axis):
    """한 방향의 기울기 = 고도 차이 / 거리.
    양옆이 다 있으면 (뒤 - 앞) / 10m, 한쪽만 있으면 (남은 옆 칸과의 고도 차이) / 5m, 둘 다 없으면 0.
    NoData 경계를 블록 끝과 똑같이 취급 (np.gradient가 배열 끝에서 하는 방식과 같음)."""
    pad = [(0, 0), (0, 0)]; pad[axis] = (1, 1)
    zp = np.pad(np.where(valid, z, 0.0), pad)
    vp = np.pad(valid, pad, constant_values=False)
    n = z.shape[axis]
    take = lambda a, s: np.take(a, np.arange(s, s + n), axis=axis)
    z_prev, z_next = take(zp, 0), take(zp, 2)
    has_prev, has_next = take(vp, 0), take(vp, 2)
    g = np.zeros(z.shape, np.float64)
    both = valid & has_prev & has_next
    only_next = valid & ~has_prev & has_next
    only_prev = valid & has_prev & ~has_next
    g[both] = (z_next[both] - z_prev[both]) / (2 * CELL)
    g[only_next] = (z_next[only_next] - z[only_next]) / CELL
    g[only_prev] = (z[only_prev] - z_prev[only_prev]) / CELL
    g[~valid] = np.nan
    return g


def terrain_channels(z):
    """z: (H, W) 고도, NoData는 NaN. 반환: 경사도(°), 음영기복도(0~1). NoData 위치는 NaN."""
    z = z.astype(np.float64)
    valid = np.isfinite(z)
    g_row = _slope_along(z, valid, axis=0)      # 남쪽으로 갈 때의 기울기
    g_col = _slope_along(z, valid, axis=1)      # 동쪽으로 갈 때의 기울기
    dz_east, dz_north = g_col, -g_row
    slope_deg = np.degrees(np.arctan(np.hypot(dz_east, dz_north)))
    # 음영 = 지표면 법선과 빛 방향의 내적 (0 미만은 그림자 -> 0)
    az, alt = np.radians(AZIMUTH), np.radians(ALTITUDE)
    light = np.array([np.sin(az) * np.cos(alt), np.cos(az) * np.cos(alt), np.sin(alt)])  # (동, 북, 위)
    norm = np.sqrt(dz_east**2 + dz_north**2 + 1.0)
    hillshade = (-dz_east * light[0] - dz_north * light[1] + light[2]) / norm
    hillshade = np.clip(hillshade, 0.0, 1.0)
    hillshade[~valid] = np.nan
    return slope_deg, hillshade


# ---------------------------------------------------------------- 패치 생성
# 기존 nl_patches.py와 같은 규칙: stride = 패치/2, NoData(라벨 255) 50% 넘는 패치는 버림, 무시 픽셀 입력값 0
# 고도:  (패치 고도 - 패치 평균) / 그 세트 training 표준편차        (기존과 같은 계산)
# 경사·음영: (값 - training 평균) / training 표준편차               (절대값이 의미라 패치 평균은 안 뺌)
# 사용법: python nl_patches_enhanced.py 64   또는   python nl_patches_enhanced.py 128
import json, sys
from pathlib import Path

MAX_IGNORE = 0.5
ERR_DIR = Path('2_합성오류_errors')
OUT_DIR = Path('3_학습패치_고도화_patches_enhanced')
CHANNELS = ['elev', 'slope', 'hillshade']
SETS = {64: {'64_elev_slope': ['elev', 'slope'],
             '64_elev_hillshade': ['elev', 'hillshade'],
             '64_elev_slope_hillshade': ['elev', 'slope', 'hillshade']},
        128: {'128_elev': ['elev'],
              '128_elev_slope_hillshade': ['elev', 'slope', 'hillshade']}}


def starts(n, patch, stride):
    s = list(range(0, n - patch + 1, stride))
    if s[-1] != n - patch:
        s.append(n - patch)
    return s


def load_blocks(patch):
    stride = patch // 2
    blocks = {}
    for f in sorted(ERR_DIR.glob('*.npz')):
        with np.load(f) as d:
            z, lab, split = d['dem_err'], d['label'], str(d['split'])
        slope, hs = terrain_channels(z)
        pos = [(r, c) for r in starts(lab.shape[0], patch, stride) for c in starts(lab.shape[1], patch, stride)
               if (lab[r:r + patch, c:c + patch] == 255).mean() <= MAX_IGNORE]
        blocks[f.stem] = dict(z=z, slope=slope.astype(np.float32), hs=hs.astype(np.float32),
                              lab=lab, split=split, pos=pos)
    return blocks


def build(patch):
    stride = patch // 2
    blocks = load_blocks(patch)
    A = {}
    for s in ['training', 'validation', 'test']:
        n = sum(len(b['pos']) for b in blocks.values() if b['split'] == s)
        A[s] = dict(x=np.zeros((n, 3, patch, patch), np.float32), label=np.zeros((n, patch, patch), np.uint8),
                    meta=np.zeros(n, dtype=[('block', 'U16'), ('row', 'i4'), ('col', 'i4')]), i=0)
    acc = {k: [0.0, 0.0, 0.0] for k in CHANNELS}        # training 유효 픽셀의 합, 제곱합, 개수
    for name, b in blocks.items():
        a = A[b['split']]
        for r, c in b['pos']:
            sl = (slice(r, r + patch), slice(c, c + patch))
            l = b['lab'][sl]; ign = l == 255; p = b['z'][sl]
            i = a['i']
            a['x'][i, 0] = np.where(ign, 0.0, p - p[~ign].mean()).astype(np.float32)   # nl_patches.py와 같은 식
            a['x'][i, 1] = np.where(ign, 0.0, b['slope'][sl])
            a['x'][i, 2] = np.where(ign, 0.0, b['hs'][sl])
            a['label'][i] = l; a['meta'][i] = (name, r, c); a['i'] += 1
            if b['split'] == 'training':
                for k, ch in enumerate(CHANNELS):
                    v = a['x'][i, k][~ign].astype(np.float64)
                    acc[ch][0] += v.sum(); acc[ch][1] += (v ** 2).sum(); acc[ch][2] += v.size
    stats = {}
    for ch, (s1, s2, cnt) in acc.items():
        mean = s1 / cnt
        stats[ch] = dict(mean=mean, std=float(np.sqrt(s2 / cnt - mean ** 2)))
    for s, a in A.items():
        x, valid = a['x'], a['label'] != 255
        x[:, 0] /= stats['elev']['std']                    # 고도: 표준편차로만 나눔 (기존과 같음)
        for k, ch in [(1, 'slope'), (2, 'hillshade')]:
            x[:, k] -= stats[ch]['mean']; x[:, k] /= stats[ch]['std']; x[:, k][~valid] = 0.0
    for set_name, chans in SETS[patch].items():
        out = OUT_DIR / set_name; out.mkdir(parents=True, exist_ok=True)
        idx = [CHANNELS.index(c) for c in chans]
        for s, a in A.items():
            np.savez(out / f'{s}.npz', dem=np.ascontiguousarray(a['x'][:, idx]), label=a['label'], meta=a['meta'])
        json.dump({
            "dataset": "AHN Veluwe 5m", "set": set_name, "source": "dem_err (오류 넣은 고도에서 계산, 원본 dem 사용 안 함)",
            "patch_mean_subtracted": True, "std": stats['elev']['std'], "ignore_input_value": 0.0,
            "patch": patch, "stride": stride, "max_ignore": MAX_IGNORE, "height_scale_vs_korea": 0.116,
            "channels": chans,
            "channel_stats": {c: ({"method": "(고도 - 패치 평균) / std", "std": stats['elev']['std']} if c == 'elev' else
                                  {"method": "(값 - mean) / std", "mean": stats[c]['mean'], "std": stats[c]['std']})
                              for c in chans},
            "terrain": {"cell_m": CELL,
                        "slope": "degrees, np.gradient(Zevenbergen-Thorne). NoData 옆은 남아 있는 옆 칸만으로 고도 차이 / 거리",
                        "hillshade": {"azimuth": AZIMUTH, "altitude": ALTITUDE, "range": "0~1, 그림자 0"},
                        "computed_on": "블록(1000x1000) 전체에서 계산 후 패치로 자름"},
            "stats_from": "training 패치의 유효 픽셀"}, open(out / 'norm_stats.json', 'w', encoding='utf-8'),
            ensure_ascii=False, indent=2)
    for s, a in A.items():
        L = a['label']; v = L != 255
        pct = [round(100 * float(((L == k) & v).sum() / v.sum()), 2) for k in range(5)]
        print(f'{patch} {s}: patches {len(L)} | 정상/단차/돌출/보간/형상 % {pct}')
    print('training stats:', {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in stats.items()})
    return blocks, stats


def check(patch, blocks, n=50):
    """validation 패치 n개를 블록에서 다시 계산해 저장값과 비교, 채널별 분포 출력"""
    rng = np.random.default_rng(0)
    for set_name, chans in SETS[patch].items():
        out = OUT_DIR / set_name
        st = json.load(open(out / 'norm_stats.json', encoding='utf-8'))
        d = np.load(out / 'validation.npz')
        X, L, M = d['dem'], d['label'], d['meta']
        assert X.shape[1:] == (len(chans), patch, patch) and X.dtype == np.float32 and np.isfinite(X).all()
        assert all((X[:, k][L == 255] == 0).all() for k in range(len(chans))), '무시 픽셀 입력값이 0이 아님'
        for i in rng.choice(len(M), n, replace=False):
            b, r, c = M[i]; B = blocks[b]; sl = (slice(r, r + patch), slice(c, c + patch)); m = B['lab'][sl] != 255
            assert (B['lab'][sl] == L[i]).all()
            for k, ch in enumerate(chans):
                if ch == 'elev':
                    zz = B['z'][sl][m]; ref = (zz - zz.mean()) / st['std']
                else:
                    cs = st['channel_stats'][ch]; ref = ((B['slope'] if ch == 'slope' else B['hs'])[sl][m] - cs['mean']) / cs['std']
                assert np.allclose(X[i, k][m], ref, atol=1e-4), (set_name, ch, b, r, c)
        v = L != 255
        desc = ', '.join(f'{ch} 평균 {X[:, k][v].mean():+.3f} 표준편차 {X[:, k][v].std():.3f}' for k, ch in enumerate(chans))
        print(f'[검사 통과] {set_name} validation {len(L)}개 | {desc}')


if __name__ == '__main__':
    # python nl_patches_enhanced.py <64|128> [출력 폴더]   (출력 폴더를 안 주면 3_학습패치_고도화_patches_enhanced)
    P = int(sys.argv[1])
    if len(sys.argv) > 2:
        OUT_DIR = Path(sys.argv[2])
    blocks, _ = build(P)
    check(P, blocks)
