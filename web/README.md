# DEM 이상 탐지 웹 실행 안내

학습된 체크포인트로 단일 DEM을 분석하는 로컬 웹 화면입니다. 패치 크기(64 또는 128), 간격, 입력 채널은 체크포인트 설정을 따릅니다. 기존 체크포인트에 채널 항목이 없으면 고도 1채널을 사용합니다.

## 준비 및 실행 (Windows PowerShell)

프로젝트 루트에서 Python 3.11을 이용해 실행합니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r web/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

브라우저에서 http://127.0.0.1:8000 을 엽니다. React와 Leaflet은 CDN에서 불러오므로 화면을 열 때 인터넷 연결이 필요합니다.

## 학습된 모델 연결

네덜란드 학습 가중치는 프로젝트 루트의 `checkpoints_nl`에 둡니다. 그 폴더가 없으면 기존 `checkpoints`를 사용하므로, 현재 파일을 교체해 둔 경우 이동할 필요가 없습니다. 다른 실험 폴더를 사용하려면 서버 실행 전에 아래 환경 변수를 지정합니다.

```powershell
$env:DEM_CHECKPOINTS = '.\checkpoints_nl_p128_terrain'
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

폴더 경로는 실제 위치로 바꿉니다. 모델마다 아래 이름의 파일이 필요하며, 존재하는 모델만 분석할 수 있습니다. 데이터셋 표시가 없는 기존 가중치는 서버 설정과 같은 지역에서 학습한 파일인지 확인하세요.

- `unet_seed42_real.pt`
- `deeplabv3plus_seed42_real.pt`
- `segformer_seed42_real.pt`

체크포인트에는 모델 구조, 정규화 통계와 가중치가 포함되어 있어 별도의 JSON을 지정하지 않습니다. 기존 프로젝트 학습 코드가 만든 신뢰할 수 있는 체크포인트를 사용하세요.

## 사용 및 결과

기본 입력은 네덜란드 **AHN 5m 단일 밴드 DEM**(EPSG:28992 또는 EPSG:7415)입니다. `data/nl/raw`의 원본을 예시로 선택하거나, `data/nl/web_eval/validation`의 `*_err.tif`를 올려 점검하세요. `*_label.tif`는 정답 파일입니다. 최대 업로드 크기는 200MB입니다. 한국 가중치와 원본을 사용하려면 서버 실행 전에 `$env:DEM_DATASET = 'kr'`로 지정합니다(EPSG:5179, 90m).

결과 ZIP에는 픽셀별 유형 GeoTIFF, 이상 점수 GeoTIFF, 영역 GeoJSON, 요약 JSON 및 지도 이미지가 들어갑니다. 서버 결과는 기본적으로 `outputs/web`에 저장됩니다. 네덜란드 도엽에서 픽셀 하나의 면적은 25m²입니다.

모델의 예측은 검토가 필요한 이상 후보입니다. 네덜란드에서는 NoData와 비유한 값만 제외하며, 해수면 이하의 유효 고도도 사용합니다. 한국 설정에서만 기존 바다 마스킹을 적용합니다.
