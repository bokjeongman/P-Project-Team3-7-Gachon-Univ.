"""AHN DTM 5m 도엽을 좌표 범위로 한꺼번에 받는 스크립트.

사용법 (이 파일과 ahn_dtm5m_file_list.txt를 같은 폴더에 두고):
    python download_ahn.py                 # 기본: Veluwe 20km x 20km (400장)
    python download_ahn.py 145000 165000 440000 460000   # x_min x_max y_min y_max (네덜란드 RD 좌표, m)

- 도엽은 1km x 1km, 파일 이름의 숫자가 왼쪽 아래 좌표(RD, EPSG:7415)
- 이미 받은 파일은 건너뜀
- 출처: AHN (www.ahn.nl), AHN6는 CC BY 4.0 → 보고서에 출처 표기
- 다운로드 목록: github.com/mapterhorn/mapterhorn (source-catalog/nl5m/file_list.txt)
"""
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST = HERE / "ahn_dtm5m_file_list.txt"
OUT = HERE / "ahn_dtm5m"

# 기본 범위: Veluwe (구릉지, 1km 도엽 400장)
x_min, x_max, y_min, y_max = 175000, 195000, 455000, 475000
if len(sys.argv) == 5:
    x_min, x_max, y_min, y_max = map(int, sys.argv[1:])

urls = []
for url in LIST.read_text().split():
    m = re.search(r"_(\d{6})_(\d{6})\.TIF$", url)
    if m and x_min <= int(m.group(1)) < x_max and y_min <= int(m.group(2)) < y_max:
        urls.append(url)
print(f"범위 x {x_min}~{x_max}, y {y_min}~{y_max}: 도엽 {len(urls)}장")
if not urls:
    sys.exit("이 범위에 1km 도엽이 없습니다. 다른 범위를 넣어 보세요.")

OUT.mkdir(exist_ok=True)


def fetch(url):
    dst = OUT / url.rsplit("/", 1)[1]
    if dst.exists() and dst.stat().st_size > 0:
        return "skip"
    try:
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"fail {dst.name}: {e}"


with ThreadPoolExecutor(max_workers=8) as pool:
    done = 0
    for result in pool.map(fetch, urls):
        done += 1
        if result.startswith("fail"):
            print(result)
        if done % 50 == 0 or done == len(urls):
            print(f"{done}/{len(urls)}")
print("저장 위치:", OUT)
