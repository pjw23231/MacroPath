"""v3 초벌(silver) 라벨: v1·v2 사전 규칙(macropath.silver)에 v3 라벨 지침을 반영한 확장.

v1·v2 규칙(silver.py, lexicon.py)은 고정 결과와 비교하기 위해 그대로 두고, 바뀐 점만 여기서 더한다.
출력 형식은 silver.label_sentence와 같아서 학습 코드(tasks.py, train.py)를 그대로 쓴다.

    python -m macropath.silver_v3 --check          # 개발용 라벨(파일럿 + G-dev)로 채점
    python -m macropath.silver_v3 --relabel data/processed_v3 data/processed_v3r   # 학습 데이터 다시 라벨

바뀐 점 (튜닝은 파일럿·G-dev만 보고 했다. G-test·G-time은 최종 확인용)
1. 구간: 라벨 지침("변수 이름 구간, 지표어 포함")에 맞춰 언급을 붙어 쓴 어절 전체로 넓힌다.
   '경기' -> '실물경기', '고용' -> '고용률', '연체율' -> '대출연체율'. 조사·용언 어미는 뺀다.
2. 사전: v1·v2 사전에 없던 일반적인 경제 표현 추가 (순유입·순유출, 농산물가격, 공공요금, 가산금리 …).
3. 소제목: '나. 주가 코스피는 …'처럼 번호 붙은 소제목 단어는 언급에서 뺀다.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List

from . import silver
from .silver import assign_region, attach_direction, modality, relations

# ---------------------------------------------------------------- 2. 사전 추가
EXTRA: dict[str, list[str]] = {
    "물가": ["농산물가격", "농산물 가격", "농축수산물가격", "공공요금", "공공서비스요금", "가공식품 가격", "가공식품가격",
            "개인서비스요금", "서비스물가", "서비스 물가", "외식물가", "식료품가격", "식료품 가격", "근원물가상승률"],
    "시장금리": ["가산금리", "내외금리차", "금리차", "수익률곡선", "장단기 금리차", "장단기금리차", "통안증권 금리",
              "통안증권금리", "대출금리", "예대금리차"],
    "고용": ["고용률", "실업률", "경제활동참가율", "경제활동인구", "취업자 증가", "고용상황", "고용 상황", "고용보조지표"],
    "임금": ["단위노동비용", "노동비용", "인건비"],
    "가계부채": ["집단대출", "신용대출", "전세대출", "주택관련대출", "가계대출 증가"],
    "자본유출입": ["순유입", "순유출", "외국인 증권투자", "외국인 채권투자", "외국인 주식투자", "자금유입", "자본유입",
              "포트폴리오 투자자금"],
    "소비": ["소매판매", "재화소비", "서비스소비"],
    "경기": ["GDP갭", "성장갭", "산출갭", "경기상황", "경기 상황", "경제활동"],
    "금융불안": ["투자심리", "가계대출 연체율", "대출 연체율", "부실채권", "신용스프레드", "신용 스프레드"],
    "주택가격": ["주택매매가격", "전세가격", "주택전세가격", "아파트 매매가격"],
}
# 단어 안에 방향이 들어 있는 추가 표현 (자본유출입은 순유입 기준)
EXTRA_SELF_DIR = {"순유입": "UP", "순유출": "DOWN", "자금유입": "UP", "자본유입": "UP"}
# 이미 v1·v2 사전에 있는 표현은 빼고 쓴다 (긴 표현 우선)
_OLD = {s for s, _, _ in silver._SURF}
_EXTRA = sorted([(s, v) for v, ss in EXTRA.items() for s in ss if s not in _OLD], key=lambda x: -len(x[0]))
_INV_EXTRA = {"실업률": True}   # 실업률 상승 = 고용 악화

# ---------------------------------------------------------------- 1. 구간 넓히기
_JOSA = sorted(["은", "는", "이", "가", "을", "를", "의", "에", "에서", "에서는", "에서도", "에는", "에도", "도", "와", "과",
                "로", "으로", "으로는", "로는", "만", "까지", "부터", "보다", "처럼", "이나", "나", "이며", "이고", "이다",
                "이라는", "라는", "과의", "와의", "마저", "조차", "만큼", "대비", "께서", "이란", "란", "에의", "으로의", "로의",
                "이었", "였", "이므로", "등", "등의", "등이", "등을", "에서의"], key=len, reverse=True)
# 넓힌 뒷부분이 용언·부사형이면 넓히지 않는다 ('물가상승하고', '경기회복되면서', '투자적')
_VERBISH = re.compile(r"(하|되|했|됐|한|된|할|될|해|돼|함|됨|하여|되어|하고|되고|하며|되며|하는|되는|하면|되면|"
                      r"적|적인|적으로|화|시키|시킨|시켜|중|간|상|별|용|측|면)$")
# 상태·방향 낱말만 붙은 경우는 넓히지 않는다 ('경기부진'의 변수는 '경기', 방향은 하락)
_STATE = {"부진", "안정", "관련", "둔화", "악화", "개선", "호조", "위축", "확대", "축소", "증가", "감소", "하락", "상승",
          "기대", "전망", "규모", "여건", "요인", "부문", "정책"}
_WORD = re.compile(r"[가-힣A-Za-z0-9]")


def _widen(text: str, ms: List[Dict]) -> None:
    """언급을 붙어 쓴 어절 전체로 넓힌다. 다른 언급과 겹치게 되면 넓히지 않는다."""
    for k, m in enumerate(ms):
        s, e = m["s"], m["e"]
        L = s
        while L > 0 and _WORD.match(text[L - 1]):
            L -= 1
        R = e
        while R < len(text) and _WORD.match(text[R]):
            R += 1
        tail = text[e:R]
        for j in _JOSA:
            if tail.endswith(j):
                tail = tail[: len(tail) - len(j)]
                break
        new_e = e + len(tail) if tail and not _VERBISH.search(tail) and tail not in _STATE else e
        new_s = L
        if new_s < s and re.match(r"^\d", text[new_s:s]):   # 숫자 접두('3월물가')는 넓히지 않음
            new_s = s
        others = [x for i, x in enumerate(ms) if i != k]
        if any(x["s"] < new_e and new_s < x["e"] for x in others):
            continue
        if (new_s, new_e) != (s, e):
            m["s"], m["e"] = new_s, new_e
            m["surface"] = text[new_s:new_e]
            if m.get("ds") is not None and new_s <= m["ds"] < new_e:   # 방향 단서가 구간 안으로 들어오면 단서 위치는 버림
                m["ds"] = m["de"] = None


# ---------------------------------------------------------------- 3. 소제목
_HEAD = re.compile(r"(^|\s)([가-하]|\d{1,2}|[ⅠⅡⅢⅣⅤ])\s?[.)]\s?$")


def _drop_headings(text: str, ms: List[Dict]) -> List[Dict]:
    """'나. 주가 코스피는' / '가. 시장금리 국고채금리는' 의 소제목 단어(뒤에 공백 + 다른 언급)를 뺀다."""
    out = []
    for i, m in enumerate(ms):
        if _HEAD.search(text[max(0, m["s"] - 5):m["s"]]) and i + 1 < len(ms) \
                and text[m["e"]:ms[i + 1]["s"]].strip() == "":
            continue
        out.append(m)
    return out


# ---------------------------------------------------------------- 묶기
def find_mentions(text: str) -> List[Dict]:
    ms = silver.find_mentions(text)
    taken = [False] * len(text)
    for m in ms:
        for k in range(m["s"], m["e"]):
            taken[k] = True
    for surface, var in _EXTRA:
        start = 0
        while True:
            i = text.find(surface, start)
            if i < 0:
                break
            j = i + len(surface)
            start = i + 1
            # 더 짧은 옛 언급이 이 표현 안에 통째로 있으면(예: '대출 연체율' 안의 '연체율') 옛 것을 지우고 새 것으로.
            # 이 표현 밖으로 걸친 언급이 있으면 건너뜀
            if any(m["s"] < j and i < m["e"] and not (i <= m["s"] and m["e"] <= j) for m in ms):
                continue
            if any(taken[i:j]) and not any(i <= m["s"] and m["e"] <= j for m in ms):
                continue
            for k in range(i, j):
                taken[k] = True
            ms = [m for m in ms if not (i <= m["s"] and m["e"] <= j)]
            ms.append({"s": i, "e": j, "surface": surface, "var": var, "inv": _INV_EXTRA.get(surface, False)})
    # 옛 언급이 새 언급을 부분적으로 가리면(겹침) 옛 것을 남긴다 — 위에서 이미 taken으로 막음
    ms.sort(key=lambda m: m["s"])
    assign_region(text, ms)   # 새로 넣은 언급에 지역을 붙인다 (이미 '해외'로 정해진 것은 그대로)
    return _drop_headings(text, ms)


def label_sentence(text: str) -> Dict:
    ms = find_mentions(text)
    attach_direction(text, ms)
    for m in ms:
        if m["surface"] in EXTRA_SELF_DIR and m["dir"] is None:
            m["dir"] = EXTRA_SELF_DIR[m["surface"]]
    rels = relations(text, ms)          # 관계는 넓히기 전 위치로 판단 (원래 규칙과 같은 조건)
    _widen(text, ms)
    for m in ms:
        m.pop("inv", None)
        m.pop("gov", None)
    return {"mentions": ms, "modality": modality(text), "relations": rels}


# ---------------------------------------------------------------- 학습 데이터 다시 라벨
LABEL_KEYS = ("mentions", "modality", "relations")


def relabel(src: str, dst: str) -> dict:
    """src 폴더의 train/val/test/holdout/corpus 문장을 그대로 두고 라벨만 v3 규칙으로 바꿔 dst에 쓴다.
    토크나이저는 문장이 같으므로 복사한다 (같은 어휘)."""
    from .data import ROOT, read_jsonl, resolve_dir, write_jsonl
    s, d = resolve_dir(src), resolve_dir(dst)
    d.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name in ("train", "val", "test", "holdout", "corpus"):
        p = s / f"{name}.jsonl"
        if not p.exists():
            continue
        rows = read_jsonl(p)
        n_m = 0
        for r in rows:
            r.update(label_sentence(r["text"]))
            n_m += len(r["mentions"])
        write_jsonl(rows, d / f"{name}.jsonl")
        stats[name] = {"sentences": len(rows), "mentions": n_m}
        print(f"[relabel] {name}: {len(rows):,}문장, 언급 {n_m:,}개", flush=True)
    if (s / "tokenizers").exists() and not (d / "tokenizers").exists():
        shutil.copytree(s / "tokenizers", d / "tokenizers")
    try:
        stats["source"] = s.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        stats["source"] = s.as_posix()
    stats["labeler"] = "macropath.silver_v3"
    (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def check(queues=("pilot", "G-dev")) -> dict:
    """개발용 라벨로 v1·v2 규칙과 v3 규칙을 나란히 채점."""
    from .gold_eval import mention_scores, modality_scores, pair_scores
    from .gold_v3_eval import load_gold
    gold = [g for q in queues for g in load_gold(q)]
    out = {}
    for name, fn in (("silver", silver.label_sentence), ("silver_v3", label_sentence)):
        P = [fn(g["text"]) for g in gold]
        out[name] = {**mention_scores([p["mentions"] for p in P], [g["mentions"] for g in gold]),
                     "m2_macro_f1": modality_scores([p["modality"] for p in P], [g["modality"] for g in gold])["macro_f1"],
                     "pair_f1": pair_scores(P, gold)["causal_pair_f1"]}
    out["n"] = len(gold)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--queues", nargs="*", default=["pilot", "G-dev"])
    ap.add_argument("--relabel", nargs=2, metavar=("SRC", "DST"))
    a = ap.parse_args()
    if a.check:
        r = check(a.queues)
        for k, v in r.items():
            print(k, v if k == "n" else {m: round(x, 3) for m, x in v.items()})
    if a.relabel:
        relabel(*a.relabel)
