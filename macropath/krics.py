"""KRICS(한국거래소 산업분류) 종목 분류 읽기: KRX 인덱스 누리집 '산업별 종목현황'에서 받은 엑셀 24개.

    python -m macropath.krics            # 확인: 그룹별 종목 수·시가총액, 빠진 그룹, 중복 종목

파일: data/external/market/krics/{산업그룹 이름 또는 코드}.xls   예) 에너지.xls 또는 10-10.xls
      (화면의 Excel 버튼 파일에는 그룹 정보가 없어서 파일 이름으로 그룹을 정한다)
이용 조건: KRX 자료 — 사전 허락 없이 복제·전송·제3자 배포 금지. 이 컴퓨터 안에서만 쓴다.
기준일: 받을 때 조회일자(2026-12-08). KRICS는 매년 4월 분류를 다시 정한다.
"""
from __future__ import annotations

import re
from pathlib import Path

from .data import ROOT

DIR = ROOT / "data" / "external" / "market" / "krics"

# (코드, 섹터, 산업그룹) — index.krx.co.kr KRICS 산업분류 화면 (2026-12-09 확인)
GROUPS = [
    ("10-10", "에너지화학", "에너지"), ("10-20", "에너지화학", "기초 화학"), ("10-30", "에너지화학", "유틸리티"),
    ("20-10", "소재", "소재"),
    ("30-10", "산업재", "자본재"), ("30-20", "산업재", "배터리 및 전기 장비"), ("30-30", "산업재", "기업 서비스"),
    ("30-40", "산업재", "무역 및 물류 서비스"), ("30-50", "산업재", "복합 기업"),
    ("40-10", "모빌리티", "자동차 및 부품"), ("40-20", "모빌리티", "모빌리티 서비스"),
    ("50-10", "정보기술", "IT 소프트웨어"), ("50-20", "정보기술", "IT 하드웨어"),
    ("50-30", "정보기술", "반도체 및 디스플레이"), ("50-40", "정보기술", "IT 서비스"),
    ("60-10", "금융 및 부동산", "금융"), ("60-20", "금융 및 부동산", "부동산"),
    ("70-10", "소비재", "필수소비재"), ("70-20", "소비재", "자유소비재"),
    ("80-10", "헬스케어", "헬스케어 제품 및 서비스"), ("80-20", "헬스케어", "제약 및 바이오"),
    ("90-10", "미디어·콘텐츠", "통신 서비스"), ("90-20", "미디어·콘텐츠", "미디어"), ("90-30", "미디어·콘텐츠", "콘텐츠"),
]
BY_NAME = {g: (c, s, g) for c, s, g in GROUPS}
BY_CODE = {c: (c, s, g) for c, s, g in GROUPS}
COLS = {"종목코드": "code", "종목명": "name", "상장시가총액(원)": "mktcap", "거래대금(원)": "value",
        "상장주식수(주)": "shares", "현재가": "close"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip()


def group_of_file(p: Path):
    stem = _norm(p.stem)
    if stem in BY_NAME:
        return BY_NAME[stem]
    m = re.fullmatch(r"(\d{2})-?(\d{2})", stem)
    if m and f"{m.group(1)}-{m.group(2)}" in BY_CODE:
        return BY_CODE[f"{m.group(1)}-{m.group(2)}"]
    return None


def read_file(p: Path):
    import pandas as pd
    import warnings
    try:
        df = pd.read_excel(p, dtype={"종목코드": str}, engine="calamine")   # pip install python-calamine
    except (ImportError, ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = pd.read_excel(p, dtype={"종목코드": str})                   # xlrd
    df = df[[c for c in COLS if c in df.columns]].rename(columns=COLS)
    df["code"] = df["code"].astype(str).str.strip().str.zfill(6)
    for c in ("mktcap", "value", "shares", "close"):
        if c in df:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    return df


def load(dir_: Path = DIR, strict: bool = False):
    """모든 그룹 파일 -> 한 표 (code, name, group_code, sector, group, mktcap, …)."""
    import pandas as pd
    frames, unknown = [], []
    for p in sorted(Path(dir_).glob("*.xls*")):
        g = group_of_file(p)
        if g is None:
            unknown.append(p.name)
            continue
        df = read_file(p)
        df["group_code"], df["sector"], df["group"] = g
        frames.append(df)
    if unknown:
        print("[확인 필요] 그룹을 알 수 없는 파일:", unknown)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    missing = [g for c, s, g in GROUPS if out.empty or c not in set(out["group_code"])]
    if missing:
        msg = f"빠진 산업그룹 {len(missing)}개: {missing}"
        if strict:
            raise FileNotFoundError(msg)
        print("[확인 필요]", msg)
    return out


def check(df) -> dict:
    dup = df[df.duplicated("code", keep=False)].sort_values("code")
    summary = (df.groupby(["group_code", "sector", "group"])
                 .agg(종목수=("code", "size"), 시가총액_조원=("mktcap", lambda x: round(x.sum() / 1e12, 1)))
                 .reset_index())
    return {"stocks": len(df), "unique": df["code"].nunique(), "groups": df["group_code"].nunique(),
            "duplicates": dup[["code", "name", "group"]].values.tolist(), "summary": summary}


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 160)
    d = load()
    r = check(d)
    print(r["summary"].to_string(index=False))
    print(f"\n종목 {r['stocks']:,}개 (고유 {r['unique']:,}), 산업그룹 {r['groups']}/24")
    if r["duplicates"]:
        print("두 그룹에 들어간 종목:", r["duplicates"][:20])
