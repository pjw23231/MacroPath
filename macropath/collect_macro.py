"""한국은행 ECOS Open API에서 거시 지표를 받는다 (v4 업종 분석, NLP 응용).

    python -m macropath.collect_macro check          # 인증키가 승인됐는지 확인 (통계표 목록 5개를 받아 본다)
    python -m macropath.collect_macro items          # 아래 SERIES의 통계표·항목 코드가 맞는지 항목 목록으로 확인
    python -m macropath.collect_macro collect        # SERIES 전부 받기 -> data/external/macro/*.csv

인증키: 환경변수 ECOS_KEY 또는 data/external/macro/ecos_key.txt (처음 한 번 getpass로 입력, 공유하지 말 것).
이용 조건은 ECOS 누리집의 통계정보이용지침을 따른다 (출처: 한국은행 경제통계시스템).
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "macro"
KEY_FILE = OUT / "ecos_key.txt"
BASE = "https://ecos.bok.or.kr/api"

# 이름: (통계표 코드, 주기, 항목 코드1, 설명)  — 코드는 `items` 명령으로 확인한 뒤 쓴다
SERIES = {
    "기준금리": ("722Y001", "D", "0101000", "한국은행 기준금리"),
    "국고채3년": ("817Y002", "D", "010200000", "시장금리(일별) 국고채 3년"),
    "회사채3년AA-": ("817Y002", "D", "010300000", "시장금리(일별) 회사채 3년 AA-"),
    "원달러": ("731Y001", "D", "0000001", "원/달러 환율(매매기준율)"),
    "소비자물가": ("901Y009", "M", "0", "소비자물가지수 총지수"),
    "생산자물가": ("404Y014", "M", "*AA", "생산자물가지수 총지수"),
}


def get_key(ask=True) -> str:
    k = os.environ.get("ECOS_KEY")
    if k:
        return k.strip()
    if KEY_FILE.exists():
        return KEY_FILE.read_text(encoding="utf-8").strip()
    if not ask:
        raise RuntimeError("ECOS 인증키가 없습니다")
    OUT.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(getpass.getpass("ECOS 인증키: ").strip(), encoding="utf-8")
    return KEY_FILE.read_text(encoding="utf-8").strip()


def call(service: str, *parts, key=None, start=1, end=100) -> dict:
    import requests
    key = key or get_key()
    url = "/".join([BASE, service, quote(key), "json", "kr", str(start), str(end), *[quote(str(p)) for p in parts]])
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    d = r.json()
    if "RESULT" in d:                       # 오류 응답: {"RESULT": {"CODE": "INFO-100", "MESSAGE": "..."}}
        raise RuntimeError(f"{d['RESULT'].get('CODE')}: {d['RESULT'].get('MESSAGE')}")
    return d.get(service, d)


def check() -> bool:
    try:
        d = call("StatisticTableList", start=1, end=5)
    except Exception as e:
        print("[check] 실패:", str(e).replace(get_key(ask=False), "***"))
        print("  - INFO-100(인증키 무효)이면 아직 승인 전이거나 키를 잘못 붙여 넣은 것: ecos_key.txt를 지우고 다시 입력")
        return False
    print(f"[check] 인증키 정상. 통계표 {d.get('list_total_count')}개 중 앞 5개:")
    for r in d.get("row", []):
        print("  ", r.get("STAT_CODE"), r.get("STAT_NAME"), r.get("CYCLE"))
    return True


def items():
    for name, (code, cyc, item, desc) in SERIES.items():
        try:
            d = call("StatisticItemList", code, start=1, end=200)
        except Exception as e:
            print(f"[{name}] {code} 실패: {e}")
            continue
        rows = d.get("row", [])
        hit = [r for r in rows if r.get("ITEM_CODE") == item and r.get("CYCLE") == cyc]
        mark = "맞음" if hit else "확인 필요"
        print(f"[{name}] {code} {cyc} {item} -> {mark}" + (f" ({hit[0].get('ITEM_NAME')}, {hit[0].get('START_TIME')}~{hit[0].get('END_TIME')})" if hit else ""))
        if not hit:
            for r in rows[:15]:
                print("     ", r.get("ITEM_CODE"), r.get("ITEM_NAME"), r.get("CYCLE"))


def _fmt(cyc, ymd):
    return ymd if cyc == "D" else ymd[:6] if cyc == "M" else ymd[:4]


def collect(start="20190101", end=None, sleep=0.3):
    end = end or time.strftime("%Y%m%d")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (code, cyc, item, desc) in SERIES.items():
        rows, s = [], 1
        while True:
            d = call("StatisticSearch", code, cyc, _fmt(cyc, start), _fmt(cyc, end), item, start=s, end=s + 9999)
            part = d.get("row", [])
            rows += part
            if len(part) < 10000:
                break
            s += 10000
            time.sleep(sleep)
        path = OUT / f"{name}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "value", "unit", "stat_code", "item_code", "item_name"])
            for r in rows:
                w.writerow([r.get("TIME"), r.get("DATA_VALUE"), r.get("UNIT_NAME"), code, item, r.get("ITEM_NAME1")])
        print(f"[{name}] {len(rows)}개 -> {path.relative_to(ROOT)}" + (f" ({rows[0]['TIME']}~{rows[-1]['TIME']})" if rows else ""))
        time.sleep(sleep)
    (OUT / "source.json").write_text(json.dumps({"source": "한국은행 경제통계시스템(ECOS) Open API",
                                                "series": SERIES, "start": start, "end": end}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "items", "collect"])
    ap.add_argument("--start", default="20190101")
    a = ap.parse_args()
    {"check": check, "items": items, "collect": lambda: collect(a.start)}[a.cmd]()
