# 네덜란드 AHN6 DTM 5m (Veluwe) — 해외 5m 데이터 실험

1차 멘토링(12/4) 의견에 따라 실무 해상도(5m)에 가까운 해외 DEM으로 같은 파이프라인을 돌려 본 결과입니다.
한국 데이터와 섞지 않고 **네덜란드만으로** 학습·평가했습니다.

- 데이터 출처: **AHN (Actueel Hoogtebestand Nederland), AHN6 DTM 5m — CC BY 4.0** (보고서·발표에 출처 표기 필요)
- 다운로드 목록: github.com/mapterhorn/mapterhorn (`source-catalog/nl5m/file_list.txt`)

## 데이터 요약

| 항목 | 내용 |
|---|---|
| 지역 | Veluwe 20km × 20km (RD 좌표 x 175000–195000, y 455000–475000) |
| 도엽 | 1km × 1km 타일 400장 → NoData 10% 이하·높이차 10m 이상인 **282장 사용** |
| 분할 | 5km 지역 16개(B00–B33): training 10 / validation 3 (B00, B03, B33) / test 3 (B01, B30, B32) |
| 합성 오류 | 한국 코드(`preprocess_errors.ipynb`)와 같은 4종, 높이만 ×0.116 (경사 비율), 정답 기준 0.12m |
| 패치 | 64×64, stride 32 — training 7,687 / validation 1,594 / test 1,521 |
| 정규화 std | **2.293m** (한국 103.7m) |

## 폴더

```
code/
  download_ahn.py           원본 타일 다운로드 (같은 폴더의 ahn_dtm5m_file_list.txt 사용)
  ahn_dtm5m_file_list.txt   AHN DTM 5m 다운로드 목록
  nl_inject.py              원본 → 합성 오류 블록 (.npz)
  nl_patches.py             합성 오류 블록 → 64×64 패치 + norm_stats.json
  eval_nl.py                validation 평가 (evaluation.ipynb와 같은 계산)
  nl_to_team_format.py      작업 폴더 결과 → 팀 형식 data/nl (한국 데이터와 같은 형식)
  nl_patches_enhanced.py    고도화 패치 5세트 (128 패치, 경사도·음영기복도 채널)
split/
  _ahn_stats.csv    타일별 NoData 비율·높이차·경사
  _ahn_split.csv    타일별 블록·split·사용 여부  (= data/nl/split.csv)
  _ahn_overview.png, _ahn_split.png
metrics/
  nl_training_history.csv          모델 3종 epoch별 loss·F1 (학습 로그 .json 모음)
  nl_validation_model_metrics.csv  모델별 validation 지표
  nl_validation_sheet_metrics.csv  도엽(1km 타일 42장)별 지표
  nl_validation_thresholds.json    validation에서 정한 임계값
enhanced/
  README.md                 고도화 데이터 결정·검증·통계·실험 설계
  B21_terrain_check.png     블록 하나의 경사도·음영기복도 계산 결과
```

## 데이터 위치

데이터(원본 tif, 오류 블록, 패치, 고도화 패치, 웹 테스트 파일)와 가중치(`.pt`)는 용량 때문에 Git에 올리지 않고 Drive(`nl/`)로 공유합니다.
넣는 위치와 형식은 [`data/nl/README.md`](../data/nl/README.md)를 보세요. 가중치는 `checkpoints_nl/`에 둡니다.

## 작업 폴더 구조와 실행 순서

`code/`의 스크립트는 저장소가 아니라 **작업 폴더** 기준 경로로 되어 있습니다. 스크립트를 작업 폴더에 두고 그 안에서 실행합니다.
`eval_nl.py`만 예외로, `--root <저장소>`를 주면 저장소의 `data/nl`을 읽습니다.

```
작업 폴더/
├─ 0_분할_split/                        타일별 통계·분할표·그림 (= split/)
├─ 1_원본_AHN6_tif/                     원본 1km 타일 400장
├─ 2_합성오류_errors/                   5km 블록 16개 .npz
├─ 3_학습패치_patches/                  64×64 패치 + norm_stats.json
├─ 3_학습패치_고도화_patches_enhanced/  고도화 5세트
├─ 4_웹테스트_web_eval/                 웹 테스트용 블록별 err/orig/label .tif
├─ 5_평가결과_validation/               validation 평가 결과 (= metrics/)
└─ 6_팀공유_data_nl/                    팀 형식으로 바꾼 data/nl
```

| 순서 | 실행 | 결과 |
|---|---|---|
| 1 | `python download_ahn.py` | 원본 타일 400장 (`ahn_dtm5m/`에 받아짐 → `1_원본_AHN6_tif/`로 옮김) |
| 2 | `python nl_inject.py` | `2_합성오류_errors/` (분할표 `0_분할_split/_ahn_split.csv` 사용) |
| 3 | `python nl_patches.py` | `3_학습패치_patches/` |
| 4 | `python nl_to_team_format.py` | `6_팀공유_data_nl/data/nl/` |
| 5 | `python nl_patches_enhanced.py 64`, `python nl_patches_enhanced.py 128` | `3_학습패치_고도화_patches_enhanced/` |
| 평가 | `python eval_nl.py --root <저장소> --ckpt <가중치 폴더> --out <결과 폴더>` | validation 지표 (`metrics/`) |

필요 패키지: numpy, scipy, rasterio (`nl_patches_enhanced.py`는 numpy만). `eval_nl.py`는 저장소의 `dem_pipeline.py`를 씁니다.

## 결과 (validation, seed 42, 20 epoch, 배치 2 — 한국과 같은 조건)

평가는 `evaluation.ipynb`와 같은 계산(도엽 단위 병합, validation에서 임계값 보정)입니다. 바꾼 것은 해상도 5m, 도엽 = 1km 타일, 정규화 std뿐입니다.

| 모델 | Precision | Recall | F1 | Recall 90% 검토 면적 | 한국 F1 |
|---|---|---|---|---|---|
| MSA | 0.101 | 0.170 | 0.127 | 82.1% | 0.031 |
| U-Net | 0.723 | 0.743 | 0.733 | 5.2% | 0.483 |
| DeepLabV3+ | 0.757 | 0.745 | 0.751 | 4.2% | 0.450 |
| **SegFormer** | **0.786** | **0.803** | **0.794** | **3.0%** | **0.565** |

SegFormer 클래스별 F1 (네덜란드 / 한국): 단차 0.93 / 0.30, 돌출·함몰 0.46 / 0.02, 보간 오류 0.75 / 0.89, 형상 왜곡 0.43 / 0.52

### 해석할 때 주의

- 한국과 순위는 같습니다(SegFormer 1등). 네덜란드 수치가 높은 것은 Veluwe가 평탄해 오류가 잘 드러났기 때문일 수 있습니다.
- **급경사 오탐률(`steep_fpr`)은 해석하지 않습니다.** 정상 도엽의 30° 이상 픽셀이 25개뿐입니다.
- 도엽당 처리 시간은 CPU에서 잰 값이고 도엽 크기도 달라 한국과 비교하지 않습니다.
- test는 아직 쓰지 않았습니다(최종 평가 때 1회).

## 고도화 데이터 (12/8)

기준 SegFormer(64 패치, 고도만)를 고도화하려고 128 패치와 경사도·음영기복도 채널을 더한 패치 5세트를 만들었습니다.

| 세트 | 채널 | 패치 / stride | training / validation / test |
|---|---|---|---|
| `64_elev_slope` | 고도, 경사도 | 64 / 32 | 7,687 / 1,594 / 1,521 |
| `64_elev_hillshade` | 고도, 음영기복도 | 64 / 32 | 7,687 / 1,594 / 1,521 |
| `64_elev_slope_hillshade` | 고도, 경사도, 음영기복도 | 64 / 32 | 7,687 / 1,594 / 1,521 |
| `128_elev` | 고도 | 128 / 64 | 1,803 / 379 / 357 |
| `128_elev_slope_hillshade` | 고도, 경사도, 음영기복도 | 128 / 64 | 1,803 / 379 / 357 |

- 경사도(Zevenbergen–Thorne, 각도°)와 음영기복도(방위각 315°, 고도각 45°)는 블록 전체에서 계산한 뒤 패치로 자릅니다.
- 입력은 오류를 넣은 `dem_err`만 씁니다. 원본 `dem`은 정답 누수라 쓰지 않습니다.
- 64 세트의 고도 채널·라벨은 기준 패치(`data/nl/patches`)와 비트 단위까지 같습니다. 기준과 다른 건 추가 채널뿐입니다.

결정 근거, 검증, 정규화 통계, 실험 설계: [`enhanced/README.md`](enhanced/README.md)
