"""Local DEM analysis API and static web application."""
from pathlib import Path
from threading import Lock
from uuid import uuid4
import io
import json
import os
import sys
import zipfile

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_bounds, transform_geom
from scipy import ndimage
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dem_pipeline import infer_raster, dem_valid_mask

WEB = Path(__file__).resolve().parent
CHECKPOINTS = Path(os.environ.get('DEM_CHECKPOINTS', str(ROOT / 'checkpoints')))
RUNS = Path(os.environ.get('DEM_WEB_RUNS', str(ROOT / 'outputs' / 'web')))
RAW = Path(os.environ.get('DEM_RAW', str(ROOT / 'DEM_img')))
MODELS = {'unet': 'U-Net', 'deeplabv3plus': 'DeepLabV3+', 'segformer': 'SegFormer'}
NAMES = {1: '단차', 2: '돌출·함몰', 3: '보간 오류', 4: '형상 왜곡'}
COLORS = {1: '#ff9418', 2: '#e7659e', 3: '#9470f5', 4: '#4a91f8'}
RUNS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title='DEM 이상 탐지')
app.mount('/assets', StaticFiles(directory=WEB / 'static'), name='assets')
app.mount('/results', StaticFiles(directory=RUNS), name='results')
analysis_lock = Lock()


@app.get('/')
def index():
    return FileResponse(WEB / 'static' / 'index.html')


@app.get('/api/config')
def config():
    return {'models': [{'id': k, 'name': v, 'available': (CHECKPOINTS / f'{k}_seed42_real.pt').is_file()} for k, v in MODELS.items()],
            'example_available': any(RAW.glob('*.img')) if RAW.is_dir() else False}


def render(run, source, model_name, original_name=None):
    prediction, score, prediction_path, score_path = infer_raster(source, CHECKPOINTS / f'{model_name}_seed42_real.pt', run / 'prediction.tif')
    with rasterio.open(source) as ds:
        elev = ds.read(1, masked=True).astype(np.float32)
        z = elev.filled(np.nan)
        valid = dem_valid_mask(z, ~np.ma.getmaskarray(elev))
        if not valid.any():
            raise ValueError('분석할 수 있는 유효 고도 픽셀이 없습니다.')
        # Display the original DEM independently of the analysis mask, so sea
        # and low-lying terrain remain visible even when excluded from inference.
        display_valid = (~np.ma.getmaskarray(elev)) & np.isfinite(z)
        fill = np.where(display_valid, z, np.nanmedian(z[display_valid]))
        gy, gx = np.gradient(fill, abs(ds.res[1]), abs(ds.res[0]))
        slope = np.arctan(np.hypot(gx, gy))
        aspect = np.arctan2(-gx, gy)
        shade = np.sin(np.deg2rad(45))*np.cos(slope) + np.cos(np.deg2rad(45))*np.sin(slope)*np.cos(np.deg2rad(315)-aspect)
        grey = np.clip((shade + 1) * 127.5, 0, 255).astype(np.uint8)
        rgba = np.stack([grey, grey, grey, np.where(display_valid, 255, 0).astype(np.uint8)], axis=-1)
        # Pixel-space image overlays are resampled in Leaflet within geographic bounds;
        # EPSG:5179 is not affine in latitude/longitude, so reproject before display.
        from rasterio.warp import calculate_default_transform, reproject, Resampling
        dst_transform, width, height = calculate_default_transform(ds.crs, 'EPSG:4326', ds.width, ds.height, *ds.bounds)
        def export_geo_png(array, filename, categorical):
            out = np.zeros((height, width, 4), dtype=np.uint8)
            for band in range(4):
                reproject(array[:, :, band], out[:, :, band], src_transform=ds.transform, src_crs=ds.crs,
                          dst_transform=dst_transform, dst_crs='EPSG:4326',
                          resampling=Resampling.nearest if categorical or band == 3 else Resampling.bilinear)
            Image.fromarray(out).save(run / filename)
        export_geo_png(rgba, 'hillshade.png', False)
        overlay = np.zeros((ds.height, ds.width, 4), dtype=np.uint8)
        for k, color in COLORS.items():
            rgb = tuple(bytes.fromhex(color[1:]))
            overlay[prediction == k] = (*rgb, 175)
        export_geo_png(overlay, 'anomalies.png', True)
        bounds = rasterio.transform.array_bounds(height, width, dst_transform)
        items = []
        region_id = 0
        for cls in range(1, 5):
            components, num = ndimage.label(prediction == cls, structure=np.ones((3, 3)))
            if not num:
                continue
            counts = np.bincount(components.ravel())
            for geom, val in shapes(components.astype(np.int32), mask=components > 0, connectivity=8, transform=ds.transform):
                idx = int(val)
                region_id += 1
                geo = transform_geom(ds.crs, 'EPSG:4326', geom, precision=6)
                items.append({'id': f'A-{region_id:04d}', 'type': cls, 'name': NAMES[cls],
                              'color': COLORS[cls], 'pixels': int(counts[idx]),
                              'area_km2': round(float(counts[idx] * abs(ds.res[0]*ds.res[1]) / 1_000_000), 4),
                              'geometry': geo})
        items.sort(key=lambda x: x['pixels'], reverse=True)
        geojson = {'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'geometry': x['geometry'], 'properties': {k:v for k,v in x.items() if k != 'geometry'}} for x in items]}
        (run / 'anomalies.geojson').write_text(json.dumps(geojson, ensure_ascii=False), encoding='utf-8')
        stats = {'filename': original_name or source.name, 'model': MODELS[model_name], 'valid_pixels': int(valid.sum()),
                 'anomaly_pixels': int(((prediction > 0) & (prediction < 5)).sum()), 'regions': len(items)}
        (run / 'summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
        return {'id': run.name, 'stats': stats, 'items': items, 'bounds': [[bounds[1], bounds[0]], [bounds[3], bounds[2]]],
                'hillshade': f'/results/{run.name}/hillshade.png', 'overlay': f'/results/{run.name}/anomalies.png'}


@app.post('/api/analyze')
async def analyze(model: str = Form(...), file: UploadFile | None = File(None), example: str = Form('false')):
    if model not in MODELS:
        raise HTTPException(400, '지원하지 않는 모델입니다.')
    if not (CHECKPOINTS / f'{model}_seed42_real.pt').is_file():
        raise HTTPException(400, '선택한 모델의 학습 가중치가 서버에 없습니다. 설정 안내를 확인하세요.')
    if not analysis_lock.acquire(blocking=False):
        raise HTTPException(409, '다른 분석이 진행 중입니다. 잠시 후 다시 시도하세요.')
    try:
        run = RUNS / uuid4().hex
        run.mkdir()
        if example == 'true':
            candidates = sorted(RAW.glob('*.img')) if RAW.is_dir() else []
            if not candidates:
                raise HTTPException(404, '예시 DEM 파일을 찾을 수 없습니다.')
            source = candidates[0]
        else:
            if not file or Path(file.filename or '').suffix.lower() not in {'.img', '.tif', '.tiff'}:
                raise HTTPException(400, '.img 또는 GeoTIFF 파일을 선택하세요.')
            source = run / ('input' + Path(file.filename).suffix.lower())
            total = 0
            with source.open('wb') as f:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > 200 * 1024 * 1024:
                        raise HTTPException(400, '파일 크기는 200MB 이하여야 합니다.')
                    f.write(chunk)
        return JSONResponse(render(run, source, model, None if example == 'true' else Path(file.filename).name))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f'분석할 수 없습니다: {exc}') from exc
    finally:
        analysis_lock.release()


@app.get('/api/download/{run_id}')
def download(run_id: str):
    if len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id):
        raise HTTPException(404, '결과를 찾을 수 없습니다.')
    run = RUNS / run_id
    names = ['prediction.tif', 'prediction_anomaly_score.tif', 'anomalies.geojson', 'summary.json', 'hillshade.png', 'anomalies.png']
    if not all((run / n).is_file() for n in names):
        raise HTTPException(404, '완료된 결과를 찾을 수 없습니다.')
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(run / name, name)
    data.seek(0)
    return StreamingResponse(data, media_type='application/zip', headers={'Content-Disposition': 'attachment; filename="dem_results.zip"'})
