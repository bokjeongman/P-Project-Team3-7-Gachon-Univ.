"""data/errors 블록 66개 -> 도엽 233장 단위 원본/오류/정답 .img (웹 정답 비교용)"""
import sys, numpy as np, pandas as pd, rasterio
from pathlib import Path
from rasterio.transform import from_origin
W = Path(sys.argv[1]); OUT = Path.home() / "web_eval"
info = pd.read_csv(W / "dem_info.csv", dtype={"sheet_id": str}, encoding="utf-8-sig")
split = pd.read_csv(W / "splits" / "split.csv", dtype={"sheet_id": str})
with rasterio.open(W / "splits" / "owner_map.tif") as s:
    owner = s.read(1); T = s.transform; crs = s.crs
H, Wd = owner.shape
C = Path.home() / "cache"; C.mkdir(exist_ok=True)
if (C / "lab.npy").exists():
    orig, err, lab = (np.load(C / f"{n}.npy", mmap_mode="r") for n in ("orig", "err", "lab"))
    blocks = []
else:
    orig = np.full((H, Wd), np.nan, np.float32); err = orig.copy()
    lab = np.full((H, Wd), 255, np.uint8)
    blocks = sorted((W / "data" / "errors").glob("*.npz"))
for f in blocks:
    with np.load(f) as d:
        r0, c0 = map(int, d["origin"]); h, w = d["label"].shape
        m = d["owner"] >= 0                      # 이 블록 소유 픽셀만 칠함
        win = (slice(r0, r0 + h), slice(c0, c0 + w))
        orig[win][m] = d["dem"][m]; err[win][m] = d["dem_err"][m]; lab[win][m] = d["label"][m]
if blocks:
    for n, a in (("orig", orig), ("err", err), ("lab", lab)): np.save(C / f"{n}.npy", a)
A, B = int(sys.argv[2]), int(sys.argv[3])
sp = dict(zip(split.sheet_id, split.split)); rows = []
info = info[info.sheet_id.isin(split.sheet_id)].reset_index(drop=True)
for _, r in info.iloc[A:B].iterrows():
    sid = r.sheet_id
    rr = int(round((T.f - r.top) / 90)); cc = int(round((r.left - T.c) / 90))
    win = (slice(rr, rr + int(r.height)), slice(cc, cc + int(r.width)))
    o, e, l = orig[win], err[win], lab[win]
    assert o.shape == (r.height, r.width), sid
    d = OUT / sp[sid]; d.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="HFA", height=o.shape[0], width=o.shape[1], count=1, crs=crs,
                transform=from_origin(r.left, r.top, 90, 90))
    for name, a in (("orig", o), ("err", e)):
        with rasterio.open(d / f"{sid}_{name}.img", "w", dtype="float32", nodata=-9999.0, **prof) as dst:
            dst.write(np.where(np.isfinite(a), a, -9999.0).astype(np.float32), 1)
    with rasterio.open(d / f"{sid}_label.img", "w", dtype="uint8", nodata=255, **prof) as dst:
        dst.write(l, 1)
    own = owner[win] == split.index[split.sheet_id == sid][0]
    rows.append(dict(sheet_id=sid, split=sp[sid], valid_px=int((l != 255).sum()),
                     error_px=int(((l > 0) & (l < 255)).sum()), own_valid_px=int((own & (l != 255)).sum()),
                     **{f"cls{k}": int((l == k).sum()) for k in range(1, 5)},
                     changed_px=int((np.abs(e - o) > 1e-3).sum())))
df = pd.DataFrame(rows); df.to_csv(C / f"part_{A:03d}.csv", index=False, encoding="utf-8-sig")
print("done", A, B, len(df))
