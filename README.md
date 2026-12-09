# GeoAI 기반 DEM 이상 탐지

공개 DEM에 합성 오류를 생성하고 MSA 기준 모델과 딥러닝 분할 모델 3종을 비교하는 팀 프로젝트입니다. 데이터 분할, 라벨 및 평가 기준은 [CONVENTIONS.md](CONVENTIONS.md)를 참고하세요.

## 프로젝트 구성

| 위치 | 내용 |
|---|---|
| [notebooks/preprocess_split.ipynb](notebooks/preprocess_split.ipynb) | 도엽 소유 영역 및 지역 블록 분할 |
| [notebooks/preprocess_errors.ipynb](notebooks/preprocess_errors.ipynb) | 합성 오류 및 정규화된 학습 패치 생성 |
| [notebooks/baseline.ipynb](notebooks/baseline.ipynb) | MSA 기준 모델 |
| [notebooks/dem_models.ipynb](notebooks/dem_models.ipynb) | U-Net, DeepLabV3+, SegFormer 학습 및 추론 |
| [dem_pipeline.py](dem_pipeline.py) | 딥러닝 모델 생성, 학습 및 추론 함수 |
| [web/](web/) | FastAPI 기반 추론 서버와 React·Leaflet 웹 화면 |
| [web/README.md](web/README.md) | 웹 실행 및 가중치 연결 방법 |
| [evaluation.ipynb](evaluation.ipynb) | validation 기반 모델 중간 점검 |
| [EVALUATION_RESULTS.md](EVALUATION_RESULTS.md) | 중간 점검 결과 및 해석 |
| [MODEL_GUIDE.md](MODEL_GUIDE.md) | 학습 데이터 형식 및 모델 실행 안내 |
| [splits/](splits/) | 고정된 도엽 분할 및 소유 영역 정보 |

로컬의 `DEM_img/`에는 원본 DEM, `data/errors/`에는 합성 오류 블록, `data/patches/`에는 전처리 패치가 놓입니다. 이 데이터와 모델 가중치(`*.pt`)는 Git에 포함하지 않습니다. `evaluation_output/`은 현재 로컬의 중간 점검 결과입니다.

## 실행 전 확인

각 노트북은 작성자의 환경에 맞춰 데이터와 출력 경로가 설정되어 있습니다. 전처리 노트북의 `DEM_RAW`, `DEM_OUT`, `DEM_META`와 Colab 노트북의 `PROJECT_DIR`을 실행 환경에 맞게 확인하세요. 서로 다른 Google Drive 프로젝트 경로가 사용될 수 있으므로 실제 파일 위치를 확인해야 합니다.

## 웹 기반 DEM 분석 시제품

Colab에서 학습한 `.pt`를 로컬 웹 서버에 연결합니다. 웹 화면에서 DEM을 선택하면 입력 검증과 NoData 마스킹, 체크포인트 설정에 따른 패치 추론과 병합을 수행합니다. 이어 이상 유형별 후보 영역을 음영기복도 위에 표시하고 영역 목록과 결과 다운로드를 제공합니다. 세 딥러닝 모델 중 가중치가 준비된 모델을 선택할 수 있습니다. MSA baseline은 현재 웹 추론에 연결되어 있지 않습니다.

기본 입력은 네덜란드 AHN 5m 단일 밴드 DEM(EPSG:28992 또는 EPSG:7415)입니다. 한국 90m DEM은 한국 체크포인트와 별도 서버 설정으로 실행할 수 있습니다. 업로드 크기는 최대 200MB입니다. 결과 ZIP에는 픽셀별 클래스와 이상 점수 GeoTIFF, 영역 GeoJSON, 요약 JSON, 시각화 이미지가 들어갑니다. 영역은 같은 유형의 연결된 예측 픽셀을 묶고 면적은 픽셀 수로 계산합니다.

실행 환경 설치, 가중치 파일 이름과 경로는 [웹 실행 안내](web/README.md)를 참고하세요. 웹 실행에는 기존 학습 코드가 생성한 `.pt`만 필요하며 정규화 정보도 체크포인트에 포함되어 있습니다. 실제 학습 가중치와 DEM은 Git에 포함하지 않으므로 별도로 준비해야 합니다. 현재 개인 PC용 시제품이며 단일 도엽 경계 밖 지형은 확인하지 못합니다.

현재 평가 결과는 validation set과 시드 42를 이용한 **중간 점검**이며 최종 시스템 성능이나 test set 평가 결과가 아닙니다. 최종 비교는 공통 규칙에 따라 진행합니다.
