"""1단계: DEM 원본 .img 구조 확인
사용법:  python inspect_dem.py "C:\\Users\\admin\\OneDrive\\바탕 화면\\P_workspace\\DEM_img\\DEM_img"
결과:    같은 위치에 dem_info.csv 저장 + 요약 출력
필요:    pip install rasterio pandas numpy
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

folder = Path(sys.argv[1])
files = sorted(folder.rglob("*.img"))
print(f".img 파일 {len(files)}개 발견")

rows = []
for f in files:
    with rasterio.open(f) as src:
        a = src.read(1, masked=True)           # NoData는 메타데이터 기준으로 마스킹
        valid = a.compressed()
        rows.append({
            "sheet_id": f.stem,
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "dtype": src.dtypes[0],
            "res_x": src.res[0],
            "res_y": src.res[1],
            "crs": src.crs.to_string() if src.crs else None,
            "nodata": src.nodata,
            "left": src.bounds.left,
            "bottom": src.bounds.bottom,
            "right": src.bounds.right,
            "top": src.bounds.top,
            "z_min": float(valid.min()) if valid.size else np.nan,
            "z_max": float(valid.max()) if valid.size else np.nan,
            "z_mean": float(valid.mean()) if valid.size else np.nan,
            "nodata_ratio": float(np.ma.getmaskarray(a).mean()),
            "le0_ratio": float((valid <= 0).sum() / a.size),  # 바다 후보(고도 0 이하)
        })

df = pd.DataFrame(rows)
out = Path.cwd() / "dem_info.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")
print(f"저장: {out}\n")

print("[요약]")
for col in ["width", "height", "bands", "dtype", "res_x", "res_y", "crs", "nodata"]:
    vc = df[col].value_counts(dropna=False)
    print(f"- {col}: {dict(vc.head(5))}{' ...' if len(vc) > 5 else ''}")
print(f"- 고도 범위: {df.z_min.min():.1f} ~ {df.z_max.max():.1f} m")
print(f"- NoData 비율 평균: {df.nodata_ratio.mean():.3f}, 최대: {df.nodata_ratio.max():.3f}")
print(f"- 0 이하 비율 > 0 인 도엽: {(df.le0_ratio > 0).sum()}장")
print("\n파일 이름 예시:", [f.name for f in files[:5]])
