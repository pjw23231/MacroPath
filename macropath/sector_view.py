"""시나리오 → 업종 가설 (응용, v4): 인과 그래프가 퍼뜨린 거시 변수의 방향에 업종 민감도 가설을 곱해 업종별 방향을 정리한다.

결과는 **가설**이다. 노트북 18(`v4_verify.py`)에서 통계적으로 확인되거나 반박된 연결은 하나도 없었고,
강한 가설(±2) 12칸 중 11칸만 방향이 같았다. 그래서 업종마다 그 가설을 이끈 거시 변수의 검증 결과를 함께 붙인다.

    rows = outlook("기준금리", "UP", graph.propagate("기준금리", "UP"), verified)
"""
from __future__ import annotations

from .sectors import MACRO, MECHANISM, SENSITIVITY

# verified.json의 변수 이름 (v4_verify.VARS). 기준금리는 월 회귀가 아니라 금리 변경일 사건 연구다.
VERIFY_KEY = {"시장금리": "시장금리", "금융불안": "금융불안", "환율": "환율", "물가": "물가", "기준금리": "기준금리(사건)"}


def macro_scores(start: str, sdir: str, prop: dict) -> dict[str, float]:
    """거시 변수마다 이 시나리오에서의 방향 점수 (+ 오름 / − 내림). 시작 변수는 ±1, 나머지는 그래프 경로 점수."""
    s = {m: prop[m]["score"] for m in MACRO if m in prop and abs(prop[m]["score"]) >= 0.05}
    if start in MACRO:
        s[start] = 1.0 if sdir == "UP" else -1.0
    return s


def verdict(sector: str, macro: str, hyp: int, verified: dict | None) -> dict:
    """그 업종·거시 변수 칸의 검증 결과를 사람이 읽을 말로."""
    key = VERIFY_KEY.get(macro)
    cell = (verified or {}).get(sector, {}).get(key) if key else None
    if not cell:
        return {"label": "검증 안 함", "kind": "none",
                "detail": f"{macro}는 업종 수익률로 검증하지 않은 변수입니다" if not key else "검증 결과 파일이 없습니다"}
    coef = cell.get("b", cell.get("CAR"))
    q = cell.get("q")
    j = cell.get("판정", "")
    how = cell.get("방법", "")
    if j in ("확인", "반박"):
        return {"label": "통계적으로 " + j, "kind": "ok" if j == "확인" else "bad", "detail": f"{how}, q {q:.2f}"}
    if coef is None or hyp == 0:
        return {"label": "검증 불가", "kind": "none", "detail": how}
    same = coef * hyp > 0
    return {"label": ("방향 일치" if same else "방향 반대") + " · 유의하지 않음", "kind": "weak" if same else "bad",
            "detail": f"{how}: 계수 {coef:+.2f}, q {q:.2f}"}


def outlook(start: str, sdir: str, prop: dict, verified: dict | None = None, min_score: float = 0.15) -> list[dict]:
    """업종별 가설 방향. 점수 = Σ (가설 크기 × 거시 변수 방향 점수). 점수가 작은 업종은 뺀다."""
    ms = macro_scores(start, sdir, prop)
    rows = []
    for sec, hyp in SENSITIVITY.items():
        parts = [(m, hyp[m] * v) for m, v in ms.items() if hyp.get(m)]
        mixed = [m for m in ms if hyp.get(m, 0) is None]
        score = sum(x for _, x in parts)
        if abs(score) < min_score or not parts:
            continue
        parts.sort(key=lambda x: -abs(x[1]))
        main, _ = parts[0]
        rows.append({"sector": sec, "score": round(score, 3), "dir": "UP" if score > 0 else "DOWN",
                     "via": [{"macro": m, "macro_dir": "UP" if ms[m] > 0 else "DOWN", "hyp": hyp[m], "part": round(x, 3),
                              "check": verdict(sec, m, hyp[m], verified)} for m, x in parts[:2]],
                     "mixed": mixed, "why": MECHANISM.get(sec, ""),
                     "check": verdict(sec, main, hyp[main], verified)})
    rows.sort(key=lambda r: -abs(r["score"]))
    return rows
