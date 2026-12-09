# data/nl/enhanced/ — 네덜란드 고도화 패치 5세트 (Git에 올리지 않음)

Drive `nl/enhanced/`의 세트 폴더를 **폴더째로** 넣습니다.

```
data/nl/enhanced/
├── 64_elev_slope/              고도, 경사도
├── 64_elev_hillshade/          고도, 음영기복도
├── 64_elev_slope_hillshade/    고도, 경사도, 음영기복도
├── 128_elev/                   고도 (128 패치)
└── 128_elev_slope_hillshade/   고도, 경사도, 음영기복도 (128 패치)
```

- 세트마다 `training.npz`, `validation.npz`, `test.npz`, `norm_stats.json`이 있습니다.
- ⚠️ 다섯 세트의 파일 이름이 같습니다. 파일만 꺼내 한 폴더에 풀면 서로 덮어씁니다. 학습 노트북의 `DATA_DIR`은 세트 폴더 하나를 가리키게 합니다 (예: `data/nl/enhanced/64_elev_slope`).
- 만든 코드: `evaluation_output_netherland/code/nl_patches_enhanced.py`
- 결정 근거·검증·통계·실험 설계: [`evaluation_output_netherland/enhanced/README.md`](../../../evaluation_output_netherland/enhanced/README.md)
