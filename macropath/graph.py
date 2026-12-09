"""인과 그래프: 문장 단위 인과 추출 결과를 모아 (원인 → 결과, 부호) 간선으로 만든다.

간선 속성
  sign       : +1 같은 방향 / -1 반대 방향 (다수결)
  support    : 이 관계가 나온 문장 수
  agreement  : 다수 부호를 지지하는 문장 비율 (0.5~1.0)
  by_year    : 연도별 등장 횟수 (관계가 언제 자주 논의됐는가)
  evidence   : 근거 문장 (회의일·공개일·문장 ID 포함)
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from .textbook import TEXTBOOK_EDGES

EVIDENCE_EXTRA = ("status", "caspect", "easpect", "cfact", "efact")   # build_v3가 붙이는 M4 의미 (있을 때만)
SIGN = {("UP", "UP"): 1, ("DOWN", "DOWN"): 1, ("UP", "DOWN"): -1, ("DOWN", "UP"): -1}


def build_graph(records: Iterable[Dict], edge_fn, max_evidence: int = 30, max_minority: int = 0) -> Dict:
    """records: 문장 레코드 (mentions/relations 포함). edge_fn(rec) -> [{cause,cdir,effect,edir}]
    max_minority: 다수 방향과 반대로 읽힌 근거도 이만큼 함께 저장한다 (앱의 '반대인 문장' 보기용, 기본 0 = v1과 같음)."""
    votes = defaultdict(Counter)
    years = defaultdict(Counter)
    evid = defaultdict(list)
    for r in records:
        for e in edge_fn(r):
            key = (e["cause"], e["effect"])
            s = SIGN.get((e["cdir"], e["edir"]))
            if s is None or e["cause"] == e["effect"]:
                continue
            votes[key][s] += 1
            years[key][r.get("year")] += 1
            # 후보는 모두 모은 뒤 아래에서 최근 회의 순으로 고른다 (예전에는 앞의 120개만 모아 옛 회의만 남는 문제가 있었다)
            evid[key].append({"sid": r["sid"], "text": r["text"], "meeting_date": r.get("meeting_date"),
                              "release_date": r.get("release_date"), "modality": r.get("modality"),
                              "cdir": e["cdir"], "edir": e["edir"], "sign": s, "doc_id": r.get("doc_id")}
                                 | {k: e[k] for k in EVIDENCE_EXTRA if k in e})
    edges = []
    for (c, t), v in votes.items():
        total = sum(v.values())
        sign = 1 if v[1] >= v[-1] else -1
        ev = [x for x in evid[(c, t)] if x["sign"] == sign]
        ev.sort(key=lambda x: x["meeting_date"] or "", reverse=True)   # 최근 회의 먼저
        ev.sort(key=lambda x: len(x["text"]) > 160)                    # 짧은 문장 먼저 (안정 정렬)
        if max_minority:
            mino = [x for x in evid[(c, t)] if x["sign"] != sign]
            mino.sort(key=lambda x: x["meeting_date"] or "", reverse=True)
            mino.sort(key=lambda x: len(x["text"]) > 160)
            ev = ev[:max_evidence] + mino[:max_minority]
        edges.append({"cause": c, "effect": t, "sign": sign, "support": total, "agreement": round(v[sign] / total, 3),
                      "pos": v[1], "neg": v[-1], "by_year": {str(k): n for k, n in sorted(years[(c, t)].items(), key=lambda x: str(x[0]))},
                      "evidence": ev[:max_evidence + max_minority]})
    edges.sort(key=lambda e: -e["support"])
    return {"edges": edges}


def filter_edges(graph: Dict, min_support: int = 5, min_agreement: float = 0.6) -> List[Dict]:
    return [e for e in graph["edges"] if e["support"] >= min_support and e["agreement"] >= min_agreement]


def compare_with_textbook(graph: Dict, min_support: int = 3) -> List[Dict]:
    """RQ4: 교과서 간선마다 학습된 그래프가 같은 관계·같은 부호를 찾았는가."""
    idx = {(e["cause"], e["effect"]): e for e in graph["edges"] if e["support"] >= min_support}
    rows = []
    for c, t, s, src, why in TEXTBOOK_EDGES:
        e = idx.get((c, t))
        rev = idx.get((t, c))
        if e is None:
            status = "역방향만 발견" if rev else "발견 안 됨"
        else:
            status = "일치" if e["sign"] == s else "부호 반대"
        rows.append({"원인": c, "결과": t, "교과서 부호": "+" if s > 0 else "−", "출처": src,
                     "학습 부호": ("+" if e["sign"] > 0 else "−") if e else "",
                     "지지 문장 수": e["support"] if e else 0, "일치도": e["agreement"] if e else None,
                     "판정": status, "근거": why})
    return rows


def novel_edges(graph: Dict, min_support: int = 20, min_agreement: float = 0.7, top: int = 15) -> List[Dict]:
    """교과서에 없지만 문서에서 강하게 나타난 관계 (문서가 알려주는 새 지식)."""
    tb = {(c, t) for c, t, *_ in TEXTBOOK_EDGES}
    out = [e for e in filter_edges(graph, min_support, min_agreement) if (e["cause"], e["effect"]) not in tb]
    return out[:top]


def save_graph(graph: Dict, path: Path):
    Path(path).write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")


def load_graph(path: Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
