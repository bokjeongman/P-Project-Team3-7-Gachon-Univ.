# data/web_eval/ — 한국 웹 테스트용 도엽 파일 (Git에 올리지 않음)

도엽 단위로 다시 자른 원본·오류·정답 파일을 넣습니다.

- 파일: `{split}/{sheet_id}_err.img`, `_orig.img`, `_label.img` + 도엽 목록 `sheets.csv`
- 만드는 법: `notebooks/export_sheets.py` 실행
- 쓰는 곳: 웹에서 오류 DEM을 올리고 정답과 비교
