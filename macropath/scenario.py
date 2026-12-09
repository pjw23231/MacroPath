"""시나리오 생성기.

입력: "물가가 오를 것 같다" 같은 자연어
1) 이해   : M1(또는 사전)로 변수와 방향, M2로 사실/전망/조건, '예상보다' 같은 서프라이즈 표현을 읽는다.
2) 전파   : 인과 그래프(문서에서 학습 + 교과서)를 따라 부호를 곱하며 영향이 퍼지는 경로를 찾는다.
3) 갈림길 : 같은 결과라도 '원인'에 따라 함께 움직이는 변수가 달라진다 → 그래프의 들어오는 간선으로 원인별 시나리오.
            시장 기대 반영 여부 → 서프라이즈 / 선반영 시나리오 (학습자료: 시장은 기대와 실제의 차이에 반응).
4) 근거   : 각 화살표마다 한국은행 의사록 원문 문장(회의일)과, 조건부 문장("~할 경우")을 붙인다.
생성형 모델 없이 정해진 틀에 추출 결과를 채운다 — 모든 문장에 출처가 있다.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional

from .lexicon import QUERY_SYNONYMS, VAR_LIST
from .silver import label_sentence
from .tasks import node_name
from .textbook import (ASSET_FX_UP, ASSET_RATE_HIKE, EXPECTATION_TRAPS, KEY_TARGETS, STRATEGY_RESPONSES,
                       TEXTBOOK_EDGES)

ARROW = {"UP": "▲", "DOWN": "▼", "FLAT": "─", "MIXED": "⇅", None: "?"}
STOCK_VERDICT = {"UP": "긍정", "DOWN": "부정", "FLAT": "중립", "MIXED": "엇갈림 (경로에 따라 반대)"}
KO_DIR = {"UP": "상승", "DOWN": "하락", "FLAT": "유지"}
SURPRISE_UP = re.compile(r"예상보다\s*(높|크|많|빠)|예상을\s*상회|예상치를\s*상회|서프라이즈|예상\s*밖|급등")
SURPRISE_DOWN = re.compile(r"예상보다\s*(낮|작|적|느)|예상을\s*하회|예상치를\s*하회")
PRICED_IN = re.compile(r"예상대로|예상\s*수준|예상치에\s*부합|이미\s*반영|선반영")


class CausalGraph:
    """학습된 간선 + 교과서 간선을 합친 추론용 그래프."""

    REVERSE_MIN_AGREEMENT = 0.65  # 교과서와 반대 방향 간선에 요구하는 일치도

    def __init__(self, learned_edges: List[Dict], min_support=5, min_agreement=0.55, use_textbook=True):
        self.adj = defaultdict(dict)
        tb_pairs = {(c, t) for c, t, *_ in TEXTBOOK_EDGES}
        sup = {(e["cause"], e["effect"]): e["support"] for e in learned_edges}
        self.dropped_reverse = []
        for e in learned_edges:
            pair = (e["cause"], e["effect"])
            # 역방향 잡음 거르기: '물가 상승으로 기준금리 인상'처럼 원인·결과 순서를 반대로 읽은 문장이 만드는
            # '기준금리 → 물가' 같은 간선. 교과서가 반대 방향 인과를 명시하고, 그 방향 근거가 더 많으며,
            # 이 간선의 일치도가 낮으면(0.65 미만) 잡음으로 보고 쓰지 않는다. '경기 → 수출'처럼 일치도가 높은
            # 역방향 관계(세계 경기 → 수출)는 그대로 둔다.
            rev = (e["cause"], e["effect"])[::-1]
            if rev in tb_pairs and pair not in tb_pairs and sup.get(rev, 0) >= e["support"] \
                    and e["agreement"] < self.REVERSE_MIN_AGREEMENT:
                self.dropped_reverse.append(pair)
                continue
            if e["support"] >= min_support and e["agreement"] >= min_agreement:
                self.adj[e["cause"]][e["effect"]] = {"sign": e["sign"], "support": e["support"],
                                                     "agreement": e["agreement"], "sources": ["문서"],
                                                     "evidence": e.get("evidence", [])[:5], "why": None}
        if use_textbook:
            for c, t, s, src, why in TEXTBOOK_EDGES:
                cur = self.adj[c].get(t)
                if cur and cur["sign"] == s:
                    cur["sources"].append(src)
                    cur["why"] = why
                elif cur and cur["sign"] != s:
                    cur["conflict"] = {"source": src, "sign": s, "why": why}   # 문서와 교과서가 다름: 문서 쪽 유지, 표시
                else:
                    self.adj[c][t] = {"sign": s, "support": 0, "agreement": 1.0, "sources": [src], "evidence": [], "why": why}

    def weight(self, e) -> float:
        doc = ("문서" in e["sources"]) * min(1.0, math.log1p(e["support"]) / math.log1p(200)) * (2 * e["agreement"] - 1)
        tb = 0.6 if any(s in ("학습자료", "표준 거시") for s in e["sources"]) else 0.0
        return max(doc, tb) + 0.25 * min(doc, tb)

    def branch_causes(self, var, min_support=20, exclude=("주가", "자산가격", "주택가격")):
        """갈림길 시나리오용 원인 후보: 충분히 자주 나오고, 반대 방향 간선이 더 강하지 않은 원인만.

        (예: '물가→유가'는 '유가→물가'의 역방향 잡음이므로 유가의 원인 후보에서 뺀다)
        """
        out = []
        for c, e in self.incoming(var).items():
            if c in exclude:
                continue
            sup = e["support"] if "문서" in e["sources"] else 30   # 교과서 간선은 기본 30으로 취급
            rev = self.adj.get(var, {}).get(c)
            rev_sup = (rev["support"] if rev and "문서" in rev["sources"] else 0)
            if sup < min_support or rev_sup > sup:
                continue
            out.append((c, e, sup * (2 * e["agreement"] - 1)))
        out.sort(key=lambda x: -x[2])
        return [(c, e) for c, e, _ in out]

    def incoming(self, var):
        return {c: es[var] for c, es in self.adj.items() if var in es}

    def propagate(self, start: str, sdir: str, max_depth=3, exclude: Optional[set] = None):
        """시작 (변수, 방향)에서 경로를 펼친다. 반환: 대상 변수 -> {score, paths}"""
        s0 = 1 if sdir == "UP" else -1
        best = defaultdict(lambda: {"score": 0.0, "paths": []})
        frontier = [(start, s0, 1.0, [start])]
        for depth in range(max_depth):
            nxt = []
            for node, sign, w, path in frontier:
                for tgt, e in self.adj.get(node, {}).items():
                    if tgt in path or (exclude and tgt in exclude):
                        continue
                    w2 = w * self.weight(e) * (0.85 ** depth)
                    if w2 < 0.05:
                        continue
                    s2 = sign * e["sign"]
                    rec = best[tgt]
                    rec["score"] += s2 * w2
                    rec["pos" if s2 > 0 else "neg"] = rec.get("pos" if s2 > 0 else "neg", 0.0) + w2
                    rec["paths"].append({"nodes": path + [tgt], "sign": s2, "weight": round(w2, 3)})
                    nxt.append((tgt, s2, w2, path + [tgt]))
            frontier = nxt
        for v in best.values():
            v["paths"].sort(key=lambda p: -p["weight"])
            first = v["paths"][:3]
            opp = [p for p in v["paths"] if p["sign"] != first[0]["sign"]][:1] if first else []
            v["paths"] = first + [p for p in opp if p not in first]
        return dict(best)


def parse_query(text: str, m1=None) -> Dict:
    """자연어 입력 -> 시작 변수·방향, 서프라이즈 여부."""
    rec = m1(text) if m1 else label_sentence(text)
    starts = [(node_name(m["var"], m.get("region", "국내")), m["dir"]) for m in rec["mentions"] if m.get("dir") in ("UP", "DOWN")]
    if not starts:  # 구어 표현 보정: "인플레 오면", "집값 뛰면"
        compact = text.replace(" ", "")
        for k, v in QUERY_SYNONYMS.items():
            if k in text or k.replace(" ", "") in compact:
                d = "DOWN" if re.search(r"내리|떨어|하락|낮아|인하|약세|줄|둔화|꺾", text) else "UP"
                if k in ("경기침체", "불황"):
                    d = "DOWN"
                elif k == "실업":  # 실업 증가 = 고용 감소
                    d = "DOWN" if d == "UP" else "UP"
                starts.append((v, d))
                break
    surprise = "UP" if SURPRISE_UP.search(text) else "DOWN" if SURPRISE_DOWN.search(text) else None
    priced = bool(PRICED_IN.search(text))
    return {"starts": starts[:2], "surprise": surprise, "priced_in": priced, "modality": rec.get("modality"),
            "mentions": rec["mentions"]}


def _impact_table(prop: Dict, start: str) -> List[Dict]:
    rows = []
    for tgt in KEY_TARGETS:
        if tgt == start or tgt not in prop:
            continue
        sc = prop[tgt]["score"]
        pos, neg = prop[tgt].get("pos", 0.0), prop[tgt].get("neg", 0.0)
        if min(pos, neg) >= 0.1 and min(pos, neg) / max(pos, neg) >= 0.5:
            d = "MIXED"   # 서로 반대 방향 경로가 비슷한 세기로 존재
        elif abs(sc) < 0.05:
            d = "FLAT"
        else:
            d = "UP" if sc > 0 else "DOWN"
        conf = "높음" if abs(sc) > 0.5 else "중간" if abs(sc) > 0.2 else "낮음"
        if d == "MIXED":
            conf = "낮음"
        rows.append({"target": tgt, "dir": d, "score": round(sc, 3), "confidence": conf,
                     "alt_path": next((" → ".join(p["nodes"]) for p in prop[tgt]["paths"][1:]
                                      if p["sign"] != prop[tgt]["paths"][0]["sign"]), ""),
                     "path": " → ".join(prop[tgt]["paths"][0]["nodes"]) if prop[tgt]["paths"] else ""})
    return rows


def _assets(prop: Dict) -> List[Dict]:
    out = []
    rate = prop.get("기준금리", {}).get("score", 0)
    if abs(rate) >= 0.1:
        hike = rate > 0
        for a, (s, why) in ASSET_RATE_HIKE.items():
            d = s if hike else -s
            out.append({"asset": a, "dir": {1: "UP", -1: "DOWN", 0: "FLAT"}[d], "why": why,
                        "via": f"기준금리 {'인상' if hike else '인하'} 압력"})
    fx = prop.get("환율", {}).get("score", 0)
    if abs(fx) >= 0.1:
        for a, (s, why) in ASSET_FX_UP.items():
            d = s if fx > 0 else -s
            out.append({"asset": a, "dir": {1: "UP", -1: "DOWN"}[d], "why": why, "via": f"환율 {'상승' if fx > 0 else '하락'}"})
    return out


def _evidence_for_path(graph: CausalGraph, nodes: List[str], k=1) -> List[Dict]:
    ev = []
    for a, b in zip(nodes, nodes[1:]):
        e = graph.adj[a][b]
        item = {"edge": f"{a} → {b}", "sign": e["sign"], "sources": e["sources"], "support": e["support"],
                "why": e.get("why"), "sentences": e["evidence"][:k]}
        if e.get("conflict"):
            item["conflict"] = e["conflict"]
        ev.append(item)
    return ev


def conditional_evidence(corpus_index: Dict, var: str, d: str, k=4) -> List[Dict]:
    """의사록에서 '해당 변수가 그 방향으로 움직일 경우' 조건문 (한국은행이 직접 그린 시나리오)."""
    return corpus_index.get((var, d), [])[:k]


def build_condition_index(records, per_key=12) -> Dict:
    from .silver import _CONDITION_RE
    idx = defaultdict(list)
    for r in records:
        if r.get("modality") != "CONDITION":
            continue
        cm = _CONDITION_RE.search(r["text"])
        if not cm:
            continue
        seen = set()
        for m in r["mentions"]:
            # 조건절 안(조건 표지 바로 앞 40자 이내)에 있는 변수만: "유가가 상승할 경우 …"의 '유가'
            if not (m["e"] <= cm.start() and cm.start() - m["e"] <= 40):
                continue
            key = (node_name(m["var"], m.get("region", "국내")), m.get("dir"))
            if m.get("dir") in ("UP", "DOWN") and key not in seen:
                seen.add(key)
                idx[key].append({"text": r["text"], "meeting_date": r.get("meeting_date"),
                                                  "doc_id": r.get("doc_id"), "sid": r["sid"]})
    for k in idx:  # 최근 회의 우선
        idx[k].sort(key=lambda x: x["meeting_date"] or "", reverse=True)
        seen_doc, uniq = set(), []
        for x in idx[k]:            # 한 회의에서 하나씩: 여러 시기의 조건문을 보여 준다
            if x["doc_id"] not in seen_doc:
                seen_doc.add(x["doc_id"])
                uniq.append(x)
        idx[k] = uniq[:per_key]
    return dict(idx)


def generate(text: str, graph: CausalGraph, cond_index: Optional[Dict] = None, m1=None) -> Dict:
    q = parse_query(text, m1)
    if not q["starts"]:
        return {"query": text, "error": "거시 변수와 방향을 찾지 못했습니다. 예: '물가가 오를 것 같다', '환율이 급등하면'"}
    start, sdir = q["starts"][0]
    base = graph.propagate(start, sdir)
    scenarios = []

    # A. 기본 경로
    scenarios.append({"id": "A", "title": f"{start} {KO_DIR[sdir]}의 기본 경로",
                      "summary": "문서와 교과서의 인과 경로를 따라 영향이 퍼지는 경우",
                      "impacts": _impact_table(base, start), "assets": _assets(base),
                      "evidence": _evidence_for_path(graph, base[next(iter(sorted(base, key=lambda t: -abs(base[t]['score']))))]["paths"][0]["nodes"]) if base else []})

    # B. 원인별 갈림길: 시작 변수로 들어오는 원인들 중 강한 것 3개 (물가라면 비용 쪽 유가·환율과 수요 쪽 경기)
    inc = graph.branch_causes(start)
    for cause, e in inc[:3]:
        cdir = sdir if e["sign"] > 0 else ("DOWN" if sdir == "UP" else "UP")
        both = graph.propagate(cause, cdir)
        imp = _impact_table(both, cause)
        side = [r for r in imp if r["target"] in ("경기", "소비", "투자", "수출") and r["dir"] != "FLAT"]
        label = f"{start} {KO_DIR[sdir]}의 원인이 '{cause} {KO_DIR[cdir]}'인 경우"
        note = ""
        if start == "물가" and sdir == "UP" and any(r["target"] == "경기" and r["dir"] == "DOWN" for r in imp):
            note = "물가는 오르는데 경기는 약해지는 조합 — 스태그플레이션 우려, 금리 정책이 딜레마에 놓인다."
        scenarios.append({"id": f"B{len(scenarios)}", "title": label, "summary": note or "원인이 다르면 함께 움직이는 변수가 달라진다.",
                          "impacts": imp, "assets": _assets(both), "side_effects": side,
                          "evidence": _evidence_for_path(graph, [cause, start])})

    # C. 시장 기대: 서프라이즈 vs 선반영
    trap = EXPECTATION_TRAPS.get((start, sdir))
    if q["priced_in"]:
        scenarios.append({"id": "C", "title": "이미 시장이 예상한 경우 (선반영)",
                          "summary": "예상에 부합하면 가격 변화가 제한적이다. 학습자료: 시장은 기대와 실제의 차이에 반응한다.",
                          "impacts": [{"target": "주가", "dir": "FLAT", "score": 0, "confidence": "중간", "path": "기대 = 실제"}]})
    else:
        s = q["surprise"]
        scenarios.append({"id": "C", "title": "예상보다 크게 움직인 경우 (서프라이즈)" if s else "시장 기대에 따라 달라지는 경우",
                          "summary": ("입력에 '예상보다' 표현이 있어 기본 경로의 영향이 더 강하게 나타날 수 있다."
                                      if s else "같은 결과라도 이미 예상된 수준이면 영향이 작고, 예상을 벗어나면 커진다."),
                          "trap": {"usual": trap[0], "possible": trap[1]} if trap else None, "impacts": []})

    for sc_ in scenarios:
        st = next((r for r in sc_.get("impacts", []) if r["target"] == "주가"), None)
        sc_["stock"] = {"verdict": STOCK_VERDICT[st["dir"]], "dir": st["dir"], "confidence": st["confidence"],
                        "path": st["path"], "alt_path": st.get("alt_path", "")} if st else None
    return {"query": text, "parsed": {"start": start, "dir": sdir, "surprise": q["surprise"], "priced_in": q["priced_in"],
                                      "modality": q["modality"]},
            "scenarios": scenarios,
            "bok_conditions": conditional_evidence(cond_index or {}, start, sdir),
            "strategies": STRATEGY_RESPONSES,
            "disclaimer": "이 결과는 예측이 아니라, 한국은행 의사록과 학습자료에 나타난 인과 경로의 정리입니다. 투자 권유가 아닙니다."}
