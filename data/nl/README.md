# 네덜란드 AHN6 DTM 5m 데이터

출처: **AHN6 DTM 5m, CC BY 4.0** (보고서에 출처 표기) / Veluwe, EPSG:28992, 픽셀 5m

만든 과정과 코드: [`evaluation_output_netherland/`](../../evaluation_output_netherland/README.md)

## 넣는 위치

받은 `nl` 폴더를 **저장소의 `data` 폴더 안에 통째로** 넣으세요.

```
P-Project-Team3-7/        ← 각자 클론한 저장소
├─ data/
│  └─ nl/                 ← 여기 (예: data/nl/patches/training.npz)
└─ checkpoints_nl/        ← 네덜란드 가중치 *_seed42_real.pt
```

- Colab: Drive 프로젝트 폴더의 같은 위치 (예: `MyDrive/p-project/data/nl/`)
- ⚠️ 안의 파일을 꺼내 `data/patches/`에 풀면 **한국 데이터를 덮어씁니다.** 폴더째로 넣으세요.

## 내용

| 폴더 | 내용 |
|---|---|
| `patches/` | 64×64 패치 training / validation / test `.npz` + `norm_stats.json` (std 2.293m) |
| `errors/` | 5km 블록 16개 `.npz` (원본·오류 DEM, 라벨) |
| `web_eval/` | split별 `Bxx_err / orig / label.tif` |
| `raw/` | 원본 1km 타일 400장 (282장 사용) |
| `enhanced/` | 고도화 패치 5세트 (128 패치, 경사도·음영기복도 채널) — [설명](enhanced/README.md) |
| `split.csv` | 타일별 블록·split |

- 분할: validation **B00, B03, B33** / test **B01, B30, B32** / 나머지 10블록 training
- 라벨: 0 정상, 1 단차, 2 돌출·함몰, 3 보간 오류, 4 형상 왜곡, 255 무시

## 입력: 뭘 넣으면 되나

**딥러닝** → `patches/` 폴더
- 학습할 때: `training.npz`, `validation.npz`
- 최종 평가 때만: `test.npz`
- 이미 잘라 두고 정규화까지 해 둔 상태라 그대로 넣으면 됩니다.

**MSA** → `errors/`의 `B00.npz`, `B03.npz`, `B33.npz` (validation 3개)
- 입력: npz 안의 `dem_err` (같이 들어 있는 `dem`은 오류 없는 원본이라 쓰지 않음)
- 정답: 같은 npz 안의 `label` (255는 무시)

## 사용법

- **학습** (`dem_models.ipynb`): `DATA_DIR = .../data/nl/patches`, `OUTPUT_DIR = .../checkpoints_nl`
- **고도화 학습**: `DATA_DIR = .../data/nl/enhanced/<세트 폴더>`
- **MSA** (`baseline.ipynb`): `resolution=(5.0, 5.0)`

**test는 최종 평가 때 한 번만** 씁니다.
