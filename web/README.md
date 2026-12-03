# DEM 이상 탐지 웹 실행 안내

학습된 체크포인트로 단일 DEM을 분석하는 로컬 웹 화면입니다. DEM 검증·마스킹, 64×64 패치 추론 및 중첩 병합, 유형별 영역 표시와 결과 다운로드를 수행합니다. 모델 학습은 기존 Colab 노트북에서 진행합니다.

## 준비 및 실행 (Windows PowerShell)

프로젝트 루트에서 Python 3.11을 이용해 실행합니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r web/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

브라우저에서 http://127.0.0.1:8000 을 엽니다. React와 Leaflet은 CDN에서 불러오므로 화면을 열 때 인터넷 연결이 필요합니다.

## 학습된 모델 연결

Colab의 `DEM_Project/checkpoints`에 저장한 학습 완료 파일을 프로젝트 루트의 `checkpoints` 폴더에 두거나, Google Drive가 PC에 동기화되어 있다면 서버 실행 전에 아래 환경 변수를 해당 폴더로 지정합니다.

```powershell
$env:DEM_CHECKPOINTS = 'G:\My Drive\DEM_Project\checkpoints'
.\.venv\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

드라이브 경로는 실제 PC 환경에 맞게 바꿉니다. 모델마다 아래 이름의 파일이 필요하며, 존재하는 모델만 분석할 수 있습니다.

- `unet_seed42_real.pt`
- `deeplabv3plus_seed42_real.pt`
- `segformer_seed42_real.pt`

체크포인트에는 모델 구조, 정규화 통계와 가중치가 포함되어 있어 별도의 JSON을 지정하지 않습니다. 기존 프로젝트 학습 코드가 만든 신뢰할 수 있는 체크포인트를 사용하세요.

## 사용 및 결과

`.img`, `.tif`, `.tiff` 단일 밴드 DEM을 선택하거나 프로젝트의 `DEM_img`에 원본이 있다면 예시 데이터를 선택합니다. 현재 추론 계약은 **EPSG:5179, 90m**입니다. 최대 업로드 크기는 200MB입니다. 모델을 선택하고 분석을 시작하면 결과가 지도와 우측 목록에 표시됩니다. 영역을 클릭하면 해당 위치로 이동합니다.

결과 ZIP에는 픽셀별 유형 GeoTIFF, 이상 점수 GeoTIFF, 영역 GeoJSON, 요약 JSON 및 지도 표시용 이미지가 들어갑니다. 서버 결과는 기본적으로 `outputs/web`에 저장됩니다. 면적은 90m 격자의 예측 픽셀을 기준으로 계산한 근사치입니다.

모델의 예측은 검토가 필요한 이상 후보이며 확정 판정이 아닙니다. 바다 마스킹은 입력된 단일 영상 범위에서 수행하므로 도엽 밖의 연결 관계를 반영하지 못합니다. 배포용 서버가 아닌 개인 PC에서 실행하는 시제품입니다.
