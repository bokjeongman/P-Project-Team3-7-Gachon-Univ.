# 한국 90m DEM — 전처리·합성 오류 기록과 중간 점검 결과

국토정보플랫폼 공개 DEM 90m로 진행한 **초기 실험**입니다. 1차 멘토링(12/4) 뒤 실무 해상도에 가까운 네덜란드 AHN6 5m로 옮겼고, 최종 실험은 [`evaluation_output_netherland/`](../evaluation_output_netherland/README.md)에 있습니다.

- 데이터 출처: 국토정보플랫폼 공개 DEM (90m, EPSG:5179), 도엽 233장
- 공통 규칙: [`CONVENTIONS.md`](../CONVENTIONS.md)
- 작성: 송태규 (전처리·합성 오류)

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 원본 | `.img` 233장, 90m, 1밴드 float32 |
| 무시 영역 | NoData와 고도 0 이하(바다·갯벌·간척지) |
| 분할 | 약 50km 지역 블록 66개, 픽셀마다 주인 도엽 1개 → training 160 / validation 38 / test 35장 (세트끼리 픽셀 공유 없음) |
| 합성 오류 | 4종: 단차, 돌출·함몰, 보간 오류, 형상 왜곡 (근거: 공공측량 성과심사 오류사례집 5장, 57~66쪽) |
| 패치 | 64×64, stride 32 — training 7,463 / validation 1,527 / test 1,499 |
| 정규화 std | 103.73m |

## 폴더

```
evaluation_output/
  README.md                      이 파일
  WORKLOG.md                     작업 기록: 근거 자료, 1~7단계 과정, 결정, 한계
  tables/
    dem_info.csv                 원본 `.img`의 크기·좌표·고도 범위·NoData·0 이하 비율 (1단계)
    error_plan.csv               도엽별 split + clean(오류를 넣지 않은 도엽) (5단계)
  figures/                       단계별 확인 그림 13장 (WORKLOG에서 사용)
  training_history.csv           ┐
  validation_model_metrics.csv   ├ 딥러닝 3종 중간 점검 결과 (validation)
  validation_sheet_metrics.csv   ┘   해석: EVALUATION_RESULTS.md
```

## 코드와 실행 순서

코드는 모두 저장소의 `notebooks/`에 있습니다.

| 순서 | 코드 | 하는 일 | 결과 |
|---|---|---|---|
| 1 | `notebooks/inspect_dem.py` | 원본 `.img` 구조 확인 | `dem_info.csv` |
| 2 | `notebooks/preprocess_split.ipynb` | 도엽 주인 영역, 50km 블록 분할 | `splits/` |
| 3 | `notebooks/preprocess_errors.ipynb` | 모자이크, 무시 마스크, 합성 오류 4종, 64×64 패치 | `data/errors/`, `data/patches/`, `error_plan.csv` |
| 4 | `notebooks/export_sheets.py` | 블록을 도엽 단위 원본·오류·정답 `.img`로 다시 자름 (웹 정답 비교용) | `data/web_eval/` |

- `inspect_dem.py`: `python notebooks/inspect_dem.py DEM_img` → 실행한 위치에 `dem_info.csv`
- 노트북 2개는 첫 코드 셀의 `RAW_DIR`(원본 `.img` 폴더)과 `OUT_DIR`(결과 저장 폴더)을 자기 경로로 바꾸거나, 환경변수 `DEM_RAW` / `DEM_OUT`으로 지정합니다. 저장소 구조 그대로 쓰려면 `RAW_DIR` = `<저장소>/DEM_img`, `OUT_DIR` = `<저장소>`로 두면 됩니다 (`split.csv`·`owner_map.tif`는 `OUT_DIR/splits/`에서 읽음). 다시 돌려도 같은 결과가 나옵니다.
- `export_sheets.py`: `python notebooks/export_sheets.py <폴더> <시작> <끝>`
  - `<폴더>` 안에 `dem_info.csv`, `splits/`, `data/errors/`가 있어야 합니다. 저장소 최상위를 주고, `dem_info.csv`는 `evaluation_output/tables/`에서 최상위로 복사해 둡니다.
  - 도엽 목록의 `<시작>`~`<끝>` 번째만 처리합니다(나눠서 실행). 결과는 홈 폴더의 `web_eval/{split}/`, 도엽별 집계는 `cache/part_*.csv`에 저장되고, 이를 합친 것이 `sheets.csv`입니다.
- 필요 패키지: rasterio, scipy, pandas, matplotlib

## 데이터 위치

원본과 결과 데이터는 용량 때문에 Git에 올리지 않고 팀 Drive로 공유합니다.

| 넣는 곳 | 내용 |
|---|---|
| [`DEM_img/`](../DEM_img/README.md) | 원본 `.img` 233장 |
| [`data/errors/`](../data/errors/README.md) | 합성 오류 블록 66개 |
| [`data/patches/`](../data/patches/README.md) | 학습 패치 + `norm_stats.json` |
| [`data/web_eval/`](../data/web_eval/README.md) | 웹 테스트용 도엽 파일 |

파일 형식은 [`data/README.md`](../data/README.md)를 보세요. 오류별 기록 `error_logs.pkl`도 Drive에만 있습니다.

## 주의

- `error_plan.csv`는 기록용 사본입니다. `preprocess_errors.ipynb`를 실행하면 `OUT_DIR`에 다시 생깁니다.
- 중간 점검 결과는 validation, seed 42 기준이며 test 결과가 아닙니다.
- 한계(원본 자체의 스파이크, 90m 해상도 등)는 [`WORKLOG.md`](WORKLOG.md) 5절에 정리했습니다.
