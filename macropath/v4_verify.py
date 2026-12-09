"""v4-2: 거시 → 업종 민감도 가설(sectors.SENSITIVITY)을 실제 업종 수익률로 확인한다 (NLP 결과의 응용).

자료 (모두 이 컴퓨터 안에만 둔다)
  - 종목 일별 시세: data/external/market/stock_daily (15번, 공공데이터포털 주식시세, 2020-01-02~)
  - 종목 → 업종: KRICS 산업그룹 (data/external/market/krics, 2026-12-08 기준) + 금융 4분할 (sectors.unit_of)
  - 거시 지표: data/external/macro (ECOS: 기준금리·국고채3년·회사채3년AA-·원달러·소비자물가·생산자물가)

방법 (docs/v4_plan.md 4절)
  1. 업종 일별 수익률 = 종목 등락률(fltRt)의 시가총액 가중 평균 (전일 시가총액 ≈ 당일 시가총액/(1+r)). 시장 = 전체 종목 가중.
     |등락률| > 30%(가격제한폭 밖: 신규 상장일 등)는 뺀다.
  2. 월 회귀: 업종 초과수익률(업종 − 시장) = a + b × 거시 변화 + e, 뉴이-웨스트 표준오차(시차 3).
     거시 변화: 시장금리 = 국고채3년 월말 차이(%p), 금융불안 = 신용스프레드(회사채 − 국고채) 월말 차이(%p),
               환율 = 원/달러 월말 로그 변화(%), 물가 = 소비자물가 전월비(%).
     기준금리는 월 변화가 대부분 0이라 회귀에서 빼고 사건 연구로만 본다.
  3. 사건 연구: 기준금리가 바뀐 날 전후 [−1, +1] 거래일 업종 초과수익률 합(CAR) × 변경 방향(인상 +1, 인하 −1).
  4. 판정: 가설과 부호가 같고 BH 보정 q < 0.05 → 확인, 반대이고 q < 0.05 → 반박, 나머지 → 불확실.
     기간은 2020-01 ~ 2026-11로 정해 두고 바꾸지 않는다.

한계: KRICS 분류는 2026-12-08 기준을 과거에 그대로 적용한다 (그 전에 상장폐지된 종목은 빠짐 = 생존 편향).
     회귀 계수는 연관이지 인과가 아니다.

    python -m macropath.v4_verify          # 전부 -> artifacts/v4/
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _rel(p: Path) -> str:
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(p)


STOCK = ROOT / "data" / "external" / "market" / "stock_daily"
MACRO_DIR = ROOT / "data" / "external" / "macro"
ART = ROOT / "artifacts" / "v4"
PERIOD = ("2020-01", "2026-11")           # 월 회귀 기간 (고정)
MAX_ABS_RET = 0.30
NW_LAGS = 3
# 회귀에 쓰는 거시 변화 -> sectors.MACRO의 가설 열
VARS = {"시장금리": "시장금리", "금융불안": "금융불안", "환율": "환율", "물가": "물가", "기준금리": "기준금리"}


# ================================================================ 1. 업종 수익률
def stock_units():
    """종목코드 -> 분석 단위 (KRICS + 금융 4분할)."""
    from .krics import load
    from .sectors import assign
    d = assign(load())
    d["code"] = d["code"].astype(str).str.zfill(6)
    return dict(zip(d["code"], d["unit"]))


def sector_daily(force=False, log=print):
    """업종·시장 일별 수익률 (시가총액 가중, 동일 가중). artifacts/v4/sector_daily.csv에 캐시."""
    import pandas as pd
    ART.mkdir(parents=True, exist_ok=True)
    cache = ART / "sector_daily.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache, dtype={"date": str})
    units = stock_units()
    files = sorted(STOCK.rglob("*.jsonl.gz"))
    out = []
    for i, f in enumerate(files):
        try:
            d = pd.read_json(f, lines=True, compression="gzip", dtype={"code": str, "date": str})
        except ValueError:          # 빈 파일(휴장)
            continue
        if d.empty:
            continue
        d["code"] = d["code"].astype(str).str.zfill(6)
        d["unit"] = d["code"].map(units)
        d = d.dropna(subset=["unit", "chg_pct", "mktcap"])
        d["r"] = d["chg_pct"] / 100.0
        d = d[d["r"].abs() <= MAX_ABS_RET]
        d["w"] = d["mktcap"] / (1 + d["r"])
        day = str(d["date"].iloc[0])
        g = d.groupby("unit")
        sec = pd.DataFrame({"r_vw": g.apply(lambda x: np.average(x["r"], weights=x["w"])),
                            "r_ew": g["r"].mean(), "n": g.size(), "cap": g["mktcap"].sum()})
        sec.loc["시장"] = [np.average(d["r"], weights=d["w"]), d["r"].mean(), len(d), d["mktcap"].sum()]
        sec["date"] = day
        out.append(sec.reset_index().rename(columns={"index": "unit"}))
        if i % 200 == 0:
            log(f"  [업종 수익률] {i}/{len(files)} {day}")
    df = pd.concat(out, ignore_index=True)
    df.to_csv(cache, index=False)
    log(f"[업종 수익률] {df['date'].nunique()}거래일, 단위 {df['unit'].nunique() - 1}개 -> {_rel(cache)}")
    return df


# ================================================================ 2. 거시 지표
def macro_series():
    """ECOS csv -> {이름: pd.Series(index=날짜 문자열)}."""
    import pandas as pd
    s = {}
    for name in ("기준금리", "국고채3년", "회사채3년AA-", "원달러", "소비자물가", "생산자물가"):
        p = MACRO_DIR / f"{name}.csv"
        if p.exists():
            d = pd.read_csv(p, dtype={"time": str})
            s[name] = pd.Series(pd.to_numeric(d["value"], errors="coerce").values, index=d["time"]).dropna()
    return s


def _month_end(series):
    """일별 시리즈(YYYYMMDD) -> 월말 값 (YYYY-MM)."""
    import pandas as pd
    x = series.copy()
    x.index = pd.to_datetime(x.index, format="%Y%m%d")
    m = x.resample("ME").last()
    m.index = m.index.strftime("%Y-%m")
    return m


def macro_monthly():
    import pandas as pd
    s = macro_series()
    out = {}
    if "국고채3년" in s:
        out["시장금리"] = _month_end(s["국고채3년"]).diff()
    if "국고채3년" in s and "회사채3년AA-" in s:
        both = pd.concat([s["회사채3년AA-"], s["국고채3년"]], axis=1, join="inner")
        out["금융불안"] = _month_end(both.iloc[:, 0] - both.iloc[:, 1]).diff()
    if "원달러" in s:
        out["환율"] = np.log(_month_end(s["원달러"])).diff() * 100
    if "소비자물가" in s:
        c = s["소비자물가"].copy()
        c.index = [f"{t[:4]}-{t[4:6]}" for t in c.index]
        out["물가"] = c.pct_change() * 100
    if "기준금리" in s:
        out["기준금리"] = _month_end(s["기준금리"]).diff()
    return pd.DataFrame(out)


# ================================================================ 3. 월 회귀
def sector_monthly(daily):
    """업종 월 초과수익률(%) = 업종 월 수익률 − 시장 월 수익률."""
    import pandas as pd
    d = daily.copy()
    d["month"] = d["date"].str[:4] + "-" + d["date"].str[4:6]
    m = d.groupby(["unit", "month"])["r_vw"].apply(lambda r: float(np.prod(1 + r) - 1)).unstack("unit")
    ex = m.drop(columns="시장").sub(m["시장"], axis=0) * 100
    return ex, m["시장"] * 100


def _p_t(t, df):
    """양측 p값 (t분포). 사건 수가 적을 때 정규 근사는 지나치게 작은 p를 낸다."""
    from scipy.stats import t as tdist
    return float(2 * tdist.sf(abs(t), max(df, 1)))


def newey_west(y, x, lags=NW_LAGS):
    """y = a + b x 최소제곱 + 뉴이-웨스트 표준오차. (b, se, t, p(t분포, 자유도 n-2), n)."""
    ok = ~(np.isnan(y) | np.isnan(x))
    y, x = y[ok], x[ok]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    S = (X * u[:, None]).T @ (X * u[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * u[L:, None]).T @ (X[:-L] * u[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = math.sqrt(max(V[1, 1], 0.0))
    t = beta[1] / se if se > 0 else 0.0
    return float(beta[1]), se, t, _p_t(t, n - 2), n


def bh(pvals):
    """벤야미니-호크버그 q값."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        q[i] = prev
    return q


def regress(ex, macro, period=PERIOD):
    import pandas as pd
    from .sectors import SENSITIVITY
    months = [m for m in ex.index if period[0] <= m <= period[1]]
    rows = []
    for var in macro.columns:
        if var == "기준금리":      # 월 변화는 대부분 0이라 회귀가 몇 달에 좌우된다 -> 사건 연구로만 본다
            continue
        x = macro[var].reindex(months).values.astype(float)
        if np.nanstd(x) == 0:
            continue
        for unit in ex.columns:
            b, se, t, p, n = newey_west(ex[unit].reindex(months).values.astype(float), x)
            rows.append({"unit": unit, "var": var, "b": b, "se": se, "t": t, "p": p, "n": n,
                         "hyp": SENSITIVITY.get(unit, {}).get(VARS[var])})
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"].values)
    df["판정"] = [_verdict(h, b, q) for h, b, q in zip(df["hyp"], df["b"], df["q"])]
    return df


def _verdict(h, b, q, alpha=0.05):
    if h is None or (isinstance(h, float) and math.isnan(h)):
        return "가설 엇갈림" + (" (유의)" if q < alpha else "")
    if h == 0:
        return "가설 없음" + (" → 새로 유의" if q < alpha else "")
    if q >= alpha:
        return "불확실"
    return "확인" if np.sign(b) == np.sign(h) else "반박"


# ================================================================ 4. 사건 연구: 기준금리 변경일
def rate_events():
    s = macro_series().get("기준금리")
    if s is None:
        return []
    ev, prev = [], None
    for day, v in s.items():
        if prev is not None and v != prev:
            ev.append({"date": day, "from": prev, "to": v, "sign": 1 if v > prev else -1})
        prev = v
    return ev


def event_study(daily, events=None, window=(-1, 1)):
    import pandas as pd
    from .sectors import SENSITIVITY
    events = events if events is not None else rate_events()
    r = daily.pivot(index="date", columns="unit", values="r_vw").sort_index()
    ex = r.drop(columns="시장").sub(r["시장"], axis=0) * 100
    days = list(ex.index)
    rows, used = [], []
    for e in events:
        k = next((i for i, d in enumerate(days) if d >= e["date"]), None)
        if k is None or k + window[0] < 0 or k + window[1] >= len(days):
            continue
        car = ex.iloc[k + window[0]: k + window[1] + 1].sum()
        used.append({**e, "trade_day": days[k]})
        rows.append(car * e["sign"])
    if not rows:
        return pd.DataFrame(), used
    M = pd.DataFrame(rows)
    out = []
    for unit in M.columns:
        x = M[unit].dropna().values
        n = len(x)
        mean = float(x.mean())
        se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        t = mean / se if se and se > 0 else 0.0
        p = _p_t(t, n - 1) if n > 1 else 1.0
        out.append({"unit": unit, "CAR×방향 평균(%p)": mean, "t": t, "p": p, "n": n,
                    "hyp": SENSITIVITY.get(unit, {}).get("기준금리")})
    df = pd.DataFrame(out)
    df["q"] = bh(df["p"].values)
    df["판정"] = [_verdict(h, b, q) for h, b, q in zip(df["hyp"], df["CAR×방향 평균(%p)"], df["q"])]
    return df.sort_values("CAR×방향 평균(%p)"), used


# ================================================================ 5. 전부
def run(force=False, log=print):
    import pandas as pd
    ART.mkdir(parents=True, exist_ok=True)
    daily = sector_daily(force=force, log=log)
    ex, mkt = sector_monthly(daily)
    macro = macro_monthly()
    reg = regress(ex, macro)
    ev, used = event_study(daily)
    reg.to_csv(ART / "regression.csv", index=False)
    ev.to_csv(ART / "event_study.csv", index=False)
    verified = {}
    for _, r in reg.iterrows():
        verified.setdefault(r["unit"], {})[VARS[r["var"]]] = {"b": round(r["b"], 4), "q": round(r["q"], 4),
                                                             "판정": r["판정"], "방법": "월 회귀"}
    for _, r in ev.iterrows():
        verified.setdefault(r["unit"], {})["기준금리(사건)"] = {"CAR": round(r["CAR×방향 평균(%p)"], 4),
                                                            "q": round(r["q"], 4), "판정": r["판정"],
                                                            "방법": f"금리 변경일 [-1,+1], {r['n']}건"}
    (ART / "verified.json").write_text(json.dumps(verified, ensure_ascii=False, indent=1), encoding="utf-8")
    summ = pd.concat([reg["판정"].value_counts().rename("월 회귀"), ev["판정"].value_counts().rename("사건 연구")], axis=1)
    log(f"[v4] 월 회귀 {len(reg)}개 검정 · 사건 {len(used)}건 -> {_rel(ART)}")
    log(summ.fillna(0).astype(int).to_string())
    return {"daily": daily, "excess": ex, "macro": macro, "regression": reg, "event": ev, "events": used}


def load_verified() -> dict:
    p = ART / "verified.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


if __name__ == "__main__":
    run()
