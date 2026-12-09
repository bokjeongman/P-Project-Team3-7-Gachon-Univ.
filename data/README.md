# data/ 전처리 결과물

`notebooks/preprocess_errors.ipynb`가 만든 파일. 규칙은 `CONVENTIONS.md` 기준.

- 만든 과정: [`evaluation_output/README.md`](../evaluation_output/README.md)
- 네덜란드 데이터: [`data/nl/README.md`](nl/README.md)
- 폴더마다 넣는 곳 안내 README가 있음 (데이터 파일은 Git에 올리지 않음)

```
원본 .img 233장
   ↓ 블록 모자이크 + 바다·NoData 무시 + 합성 오류 넣기
data/errors/{block_id}.npz   ← 블록 지도 (m 단위, 원래 크기)
   ↓ 64×64로 자르기 + 정규화
data/patches/{split}.npz     ← DL 입력
```

## 누가 무엇을 쓰나

| 담당 | 필요한 파일 | 용도 |
|---|---|---|
| DL 학습 | `patches/` | 학습·validation 예측 |
| MSA baseline | `errors/` | `dem_err`(m 단위)로 경사 계산 |
| 평가 | `errors/`, `error_plan.csv` | 패치 예측을 블록에 되돌려 합치기, 도엽별 평가, 정상 급경사 오탐률 |

- `patches/`는 `errors/`에서 만든 것. `errors/`가 있으면 `patches/`는 다시 만들 수 있고 반대는 안 됨
- 용량이 커서(`errors` 약 79MB, `patches` 약 206MB) GitHub에 올리지 않고 드라이브로 공유

## errors/{block_id}.npz (블록 66개)

약 50km 지역 블록마다 1개. 블록 전체 크기 `(H, W)`.

| 키 | 형식 | 내용 |
|---|---|---|
| `dem` | float32 `(H, W)` | 원본 고도 (m), 무시 영역 NaN |
| `dem_err` | float32 `(H, W)` | 합성 오류 넣은 고도 (m), 무시 영역 NaN → **MSA·모델 입력** |
| `label` | uint8 `(H, W)` | 정답: 0 정상 / 1 단차 / 2 돌출·함몰 / 3 보간 오류 / 4 형상 왜곡 / 255 무시 |
| `owner` | int16 `(H, W)` | 픽셀의 주인 도엽 = `split.csv` 행 번호(0부터), 블록 밖 -1 |
| `origin` | `(2,)` | 전국 격자(`splits/owner_map.tif`)에서 블록 왼쪽 위 (행, 열) |
| `split` | str | training / validation / test |

```python
d = np.load('data/errors/16_33.npz')
score, pred = baseline_predict(d['dem_err'], d['label'] != 255, params)   # MSA
sheet_label = np.where(d['owner'] == k, d['label'], 255)                  # 도엽 k만 평가
```

## error_plan.csv

`split.csv`에 `clean` 열을 더한 표 (도엽 233장).

| 열 | 내용 |
|---|---|
| `sheet_id`, `block_id`, `split` | `split.csv`와 같음 |
| `clean` | True = 오류를 넣지 않은 도엽 (세트마다 20%) → 정상 급경사 오탐률은 이 도엽들로 계산 |

- 행 번호(0부터) = `owner` 값 = 합성 오류 시드 `42 + 행 번호`
- 오류 없는 도엽에도 이웃 도엽 단차의 경계 띠(2px)가 걸칠 수 있음 → 오탐률은 정답 0 픽셀만 사용

## patches/{split}.npz

| 키 | 형식 | 내용 |
|---|---|---|
| `dem` | float32 `(N, 1, 64, 64)` | 정규화 고도 (아래 참고), 무시 픽셀은 0 |
| `label` | uint8 `(N, 64, 64)` | 정답 (번호는 위와 같음) |
| `meta` | 구조 배열 `(N,)` | `block`(str), `row`, `col` = `errors/{block}.npz` 안의 패치 왼쪽 위 위치 |

- 패치 수: training 7,463 / validation 1,527 / test 1,499
- 64×64, 32px 간격(절반 겹침), 블록 마지막 행·열은 가장자리에 맞춰 하나 더
- 무시 영역이 50% 넘는 패치는 버림 → 해안 쪽 유효 픽셀 일부는 어떤 패치에도 없음 (training 1.16% / validation 1.84% / test 2.86%). 평가에서는 예측 0, 점수 0으로 채움 (CONVENTIONS 7절)
- test는 모델·설정 확정 후 마지막에 한 번만

**norm_stats.json**: 정규화 값

- 패치마다 유효 픽셀 평균 고도를 빼고 training set 표준편차 `std` = 103.73 m로 나눔
- 다시 m로: `dem * std` (패치 평균을 뺀 상대 고도. 경사 계산은 이걸로 가능)
- **MSA는 patches를 쓰지 말 것**: 단위가 m가 아니고, 무시 픽셀 0 때문에 해안에 가짜 절벽이 생김 → `errors/`의 `dem_err` 사용

```python
p = np.load('data/patches/validation.npz', allow_pickle=False)
x, y, meta = p['dem'], p['label'], p['meta']
block, row, col = meta[0]['block'], meta[0]['row'], meta[0]['col']
# 이 패치 = errors/{block}.npz 의 [row:row+64, col:col+64]
```

## 기타 결과물 (data/ 밖)

| 파일 | 내용 |
|---|---|
| `splits/split.csv`, `splits/owner_map.tif` | 데이터 분할, 픽셀별 주인 도엽 (고정본) |
| `error_plan.csv` | 노트북 실행 시 저장소 최상위(`OUT_DIR`)에 생김. 기록용 사본: `evaluation_output/tables/error_plan.csv` |
| `error_logs.pkl` | 도엽마다 넣은 오류 종류·위치·크기 기록 (Git 제외, 팀 Drive) |
| `evaluation_output/figures/step6_compare_a.png`, `step6_compare_b.png` | 오류 4종 비교 그림 (원본 / 오류 / 정답) |
