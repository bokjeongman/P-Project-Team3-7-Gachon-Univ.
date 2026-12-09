"""네덜란드 데이터를 팀 저장소(한국 데이터)와 같은 형식으로 바꿔 팀 공유용 폴더를 만든다.

nl_inject.py → nl_patches.py 다음에 실행한다 (이 폴더 안에서: python nl_to_team_format.py).
원본 결과(분할표, 원본 타일, 합성 오류 블록, 패치)는 건드리지 않고 팀 공유용 폴더(data/nl 형식)를 새로 만든다.

한국 형식과 맞춘 것 (preprocess_split / preprocess_errors / baseline / evaluation 기준)
  split.csv        sheet_id,block_id,split  — sheet_id 오름차순, 사용 도엽(282장)만
  errors/*.npz     dem, dem_err, label, owner, origin, split
                   owner = split.csv의 행 번호(0부터), origin = 전체 모자이크 기준 [행, 열]
  patches/         training/validation/test.npz + norm_stats.json (내용 그대로)
  web_eval/        {split}/{sheet_id}_err|orig|label.img (HFA) + sheets.csv
  DEM_img/         {sheet_id}.img (HFA) — 받은 원본 400장 전부, 오류 없음 (MSA baseline 입력)
"""
import csv
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

CELL, TILE, IGNORE, NODATA = 5.0, 200, 255, -9999.0
CRS = 'EPSG:28992'
SRC_SPLIT = Path('0_분할_split/_ahn_split.csv')
SRC_RAW = Path('1_원본_AHN6_tif')
SRC_ERR = Path('2_합성오류_errors')
SRC_PATCH = Path('3_학습패치_patches')
OUT = Path('6_팀공유_data_nl/data/nl')
T0, LIMIT = time.time(), float(__import__('os').environ.get('TIME_LIMIT', '1e9'))
SIZE = {'float32': 268557, 'uint8': 71949}   # 200x200 HFA 파일 크기 (중간에 끊긴 파일 확인용)


def done(path, dtype):
    return path.exists() and path.stat().st_size == SIZE[dtype]


def out_of_time():
    if time.time() - T0 > LIMIT:
        print('시간 제한 — 다시 실행하면 이어서 합니다'); raise SystemExit(3)

rows = list(csv.DictReader(open(SRC_SPLIT)))
for r in rows:
    r['sheet_id'] = f"{r['x']}_{r['y']}"
assert len({r['sheet_id'] for r in rows}) == len(rows)
X_MIN = min(int(r['x']) for r in rows)
Y_TOP = max(int(r['y']) for r in rows) + 1000

# 1) split.csv — 사용 도엽만, sheet_id 오름차순 (owner 값 k = k번째 행)
used = sorted((r for r in rows if r['use'] == '1'), key=lambda r: r['sheet_id'])
index = {r['sheet_id']: k for k, r in enumerate(used)}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'split.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sheet_id', 'block_id', 'split'])
    for r in used:
        w.writerow([r['sheet_id'], r['block'], r['split']])
# 참고용: 받은 400장 전체 표 (사용 여부, NoData 비율, 높이차)
with open(OUT / 'tiles_all.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sheet_id', 'file', 'x', 'y', 'block_id', 'split', 'use', 'nodata', 'relief'])
    for r in sorted(rows, key=lambda r: r['sheet_id']):
        w.writerow([r['sheet_id'], r['file'], r['x'], r['y'], r['block'], r['split'], r['use'], r['nodata'], r['relief']])

# 2) errors — owner를 split.csv 행 번호로 바꾸고 origin 추가
blocks = defaultdict(list)
for r in rows:
    blocks[r['block']].append(r)
(OUT / 'errors').mkdir(exist_ok=True)
sheet_rows = []
web = OUT / 'web_eval'
for b in sorted(blocks):
    R = sorted(blocks[b], key=lambda r: (int(r['x']), int(r['y'])))  # nl_inject.py와 같은 순서
    x0 = min(int(r['x']) for r in R)
    y1 = max(int(r['y']) for r in R) + 1000
    with np.load(SRC_ERR / f'{b}.npz', allow_pickle=False) as d:
        dem, z, label, owner_local, split = d['dem'], d['dem_err'], d['label'], d['owner'], str(d['split'])
    owner = np.full(owner_local.shape, -1, np.int16)
    for t, r in enumerate(R):
        m = owner_local == t
        if m.any():
            assert r['use'] == '1'
            owner[m] = index[r['sheet_id']]
    origin = np.array([(Y_TOP - y1) // int(CELL), (x0 - X_MIN) // int(CELL)], dtype=np.int32)
    dst_npz = OUT / 'errors' / f'{b}.npz'
    try:
        with np.load(dst_npz, allow_pickle=False) as e:
            ok = 'origin' in e.files and np.array_equal(e['owner'], owner)
    except Exception:  # noqa: BLE001  없거나 중간에 끊긴 파일
        ok = False
    if not ok:
        np.savez_compressed(dst_npz, dem=dem, dem_err=z, label=label, owner=owner, origin=origin, split=np.array(split))

    # 3) web_eval — 도엽(1km)마다 err/orig/label .img
    (web / split).mkdir(parents=True, exist_ok=True)
    for r in R:
        if r['use'] != '1':
            continue
        c = (int(r['x']) - x0) // int(CELL)
        rr = (y1 - (int(r['y']) + 1000)) // int(CELL)
        sl = np.s_[rr:rr + TILE, c:c + TILE]
        tr = from_origin(int(r['x']), int(r['y']) + 1000, CELL, CELL)
        prof = dict(driver='HFA', width=TILE, height=TILE, count=1, crs=CRS, transform=tr)
        sid = r['sheet_id']
        out_of_time()
        for kind, arr in [('err', z[sl]), ('orig', dem[sl])]:
            if done(web / split / f'{sid}_{kind}.img', 'float32'):
                continue
            with rasterio.open(web / split / f'{sid}_{kind}.img', 'w', dtype='float32', nodata=NODATA, **prof) as dst:
                dst.write(np.where(np.isfinite(arr), arr, NODATA).astype(np.float32), 1)
        lab = label[sl]
        if not done(web / split / f'{sid}_label.img', 'uint8'):
          with rasterio.open(web / split / f'{sid}_label.img', 'w', dtype='uint8', nodata=IGNORE, **prof) as dst:
              dst.write(lab, 1)
        v = lab != IGNORE
        sheet_rows.append([sid, split, int(v.sum()), int(((lab > 0) & v).sum()), int((owner[sl] == index[sid]).sum()),
                           *[int((lab == k).sum()) for k in (1, 2, 3, 4)],
                           int((np.isfinite(z[sl]) & np.isfinite(dem[sl]) & (np.abs(z[sl] - dem[sl]) > 0)).sum())])
with open(web / 'sheets.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sheet_id', 'split', 'valid_px', 'error_px', 'own_valid_px', 'cls1', 'cls2', 'cls3', 'cls4', 'changed_px'])
    w.writerows(sorted(sheet_rows))

# 4) patches — 그대로 복사
(OUT / 'patches').mkdir(exist_ok=True)
for f in SRC_PATCH.iterdir():
    if not ((OUT / 'patches' / f.name).exists() and (OUT / 'patches' / f.name).stat().st_size == f.stat().st_size):
        shutil.copy2(f, OUT / 'patches' / f.name)

# 5) DEM_img — 원본 400장을 {sheet_id}.img로
(OUT / 'DEM_img').mkdir(exist_ok=True)
for r in rows:
    if done(OUT / 'DEM_img' / f"{r['sheet_id']}.img", 'float32'):
        continue
    out_of_time()
    with rasterio.open(SRC_RAW / r['file']) as src:
        a = src.read(1).astype(np.float32)
        a[~np.isfinite(a) | (a <= -9000)] = NODATA
        prof = dict(driver='HFA', width=src.width, height=src.height, count=1, crs=CRS,
                    transform=src.transform, dtype='float32', nodata=NODATA)
    with rasterio.open(OUT / 'DEM_img' / f"{r['sheet_id']}.img", 'w', **prof) as dst:
        dst.write(a, 1)

print('split.csv', len(used), '| errors', len(blocks), '| web_eval sheets', len(sheet_rows), '| DEM_img', len(rows))
