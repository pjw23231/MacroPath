"""v4 시장 자료 수집: 공공데이터포털 금융위원회_주식시세정보 (getStockPriceInfo_V2) 일별 전 종목.

    # 인증키: 환경변수 DATA_GO_KR_KEY 또는 data/external/market/api_key.txt (한 줄, 이 파일은 공유하지 않는다)
    python -m macropath.collect_market --test 20261204          # 하루만 받아 보기
    python -m macropath.collect_market --start 20200102 --end 20261208

저장: data/external/market/stock_daily/{연도}/{YYYYMMDD}.jsonl.gz  (휴장일은 빈 파일 = 다시 묻지 않음)
이용 조건: 공공누리 제4유형 (출처표시·상업적 이용금지·변경금지, 제3자 제공·재배포 금지).
          → 원자료는 이 컴퓨터 안에서만 쓰고, 보고서에는 계산 결과만 출처와 함께 싣는다.
출처 표기: 금융위원회, 「금융위원회_주식시세정보」, 공공데이터포털(data.go.kr)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from .data import ROOT

URL = "https://apis.data.go.kr/1160100/GetStockSecuritiesInfoService_V2/getStockPriceInfo_V2"
OUT = ROOT / "data" / "external" / "market" / "stock_daily"
KEY_FILE = ROOT / "data" / "external" / "market" / "api_key.txt"
# 남길 항목 (나머지는 버려 용량을 줄인다)
KEEP = {"basDt": "date", "srtnCd": "code", "isinCd": "isin", "itmsNm": "name", "mrktCtg": "market",
        "clpr": "close", "vs": "chg", "fltRt": "chg_pct", "mkp": "open", "hipr": "high", "lopr": "low",
        "trqu": "volume", "trPrc": "value", "lstgStCnt": "shares", "mrktTotAmt": "mktcap"}
NUM = {"close", "chg", "chg_pct", "open", "high", "low", "volume", "value", "shares", "mktcap"}


class ApiError(RuntimeError):
    pass


def api_key() -> str:
    k = os.environ.get("DATA_GO_KR_KEY") or (KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.exists() else "")
    if not k:
        raise ApiError(f"인증키가 없습니다. 환경변수 DATA_GO_KR_KEY 또는 {KEY_FILE.relative_to(ROOT)} 에 넣어 주세요.")
    return k


def _num(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return None


def parse(text: str) -> tuple[list[dict], int]:
    """응답 본문 -> (행 목록, 전체 건수). 오류 응답(XML 포함)은 ApiError."""
    t = text.lstrip()
    if t.startswith("<"):
        msg = re.search(r"<(returnAuthMsg|errMsg|resultMsg)>(.*?)</", t)
        code = re.search(r"<(returnReasonCode|resultCode)>(.*?)</", t)
        raise ApiError(f"API 오류: {msg.group(2) if msg else t[:200]} (코드 {code.group(2) if code else '?'})")
    d = json.loads(t)
    head = d.get("response", {}).get("header", {})
    if head.get("resultCode") not in (None, "00"):
        raise ApiError(f"API 오류: {head.get('resultMsg')} (코드 {head.get('resultCode')})")
    body = d["response"]["body"]
    items = body.get("items") or {}
    rows = items.get("item", []) if isinstance(items, dict) else []
    if isinstance(rows, dict):
        rows = [rows]
    out = []
    for r in rows:
        x = {KEEP[k]: r.get(k) for k in KEEP}
        for k in NUM:
            x[k] = _num(x[k])
        out.append(x)
    return out, int(body.get("totalCount") or 0)


def fetch_day(day: str, key: str | None = None, page_size: int = 1000, sleep: float = 0.2, session=None) -> list[dict]:
    """하루 전 종목. 휴장일이면 빈 목록."""
    import requests
    s = session or requests.Session()
    key = key or api_key()
    rows, page, total = [], 1, None
    while True:
        params = {"serviceKey": key, "resultType": "json", "basDt": day, "numOfRows": page_size, "pageNo": page}
        for attempt in range(3):
            try:
                r = s.get(URL, params=params, timeout=60)
                r.raise_for_status()
                got, total = parse(r.text)
                break
            except ApiError:
                raise
            except Exception:  # noqa: BLE001  (연결·시간 초과는 다시 시도)
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        rows += got
        if not got or len(rows) >= total:
            return rows
        page += 1
        time.sleep(sleep)


def day_path(day: str) -> Path:
    return OUT / day[:4] / f"{day}.jsonl.gz"


def save_day(day: str, rows: list[dict]) -> Path:
    p = day_path(day)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def load_day(day: str) -> list[dict]:
    p = day_path(day)
    if not p.exists():
        return []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def weekdays(start: str, end: str):
    d, e = datetime.strptime(start, "%Y%m%d").date(), datetime.strptime(end, "%Y%m%d").date()
    while d <= e:
        if d.weekday() < 5:
            yield d.strftime("%Y%m%d")
        d += timedelta(days=1)


def collect(start: str, end: str, max_calls: int = 9000, sleep: float = 0.2) -> dict:
    """[start, end] 평일을 받는다. 이미 받은 날은 건너뛴다. 하루 호출 한도(개발계정 10,000) 안에서 멈춘다."""
    import requests
    key, s = api_key(), requests.Session()
    st = {"saved": 0, "holiday": 0, "skipped": 0, "calls": 0}
    for day in weekdays(start, end):
        if day_path(day).exists():
            st["skipped"] += 1
            continue
        if st["calls"] >= max_calls:
            print(f"[멈춤] 오늘 호출 {st['calls']}회 — 내일 같은 명령으로 이어서 받으면 됩니다.")
            break
        rows = fetch_day(day, key, sleep=sleep, session=s)
        st["calls"] += max(1, -(-len(rows) // 1000))
        if not rows and (date.today() - datetime.strptime(day, "%Y%m%d").date()).days <= 7:
            # 최근 날짜가 비어 있으면 휴장이 아니라 아직 공개 전일 수 있다(기준일 다음 영업일 13시 이후 공개).
            # 저장하지 않아야 다음 실행 때 다시 받는다.
            st["pending"] = st.get("pending", 0) + 1
            continue
        save_day(day, rows)
        st["holiday" if not rows else "saved"] += 1
        if st["saved"] % 20 == 1 and rows:
            print(f"[{day}] {len(rows):,}종목  (저장 {st['saved']}일, 휴장 {st['holiday']}일)", flush=True)
        time.sleep(sleep)
    print(st)
    return st


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", metavar="YYYYMMDD", help="하루만 받아 앞 5줄을 보여 줌 (저장 안 함)")
    ap.add_argument("--start", default="20200102")
    ap.add_argument("--end", default=(date.today() - timedelta(days=1)).strftime("%Y%m%d"))
    ap.add_argument("--max_calls", type=int, default=9000)
    a = ap.parse_args()
    if a.test:
        rows = fetch_day(a.test)
        print(f"{a.test}: {len(rows):,}종목")
        for r in rows[:5]:
            print(r)
    else:
        collect(a.start, a.end, a.max_calls)
