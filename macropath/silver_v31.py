"""규칙 v3.1: 규칙 v3(silver_v3)에 진단(docs/nlp_diagnosis.md 3-3·3-4)에서 찾은 두 오류만 고친 판.

규칙 v3는 그대로 두고(비교 기준), 바뀐 점만 여기서 더한다. 출력 형식은 silver.label_sentence와 같다.

    python -m macropath.silver_v31 --check                                   # 개발용 라벨(파일럿·G-dev)로 v3와 비교
    python -m macropath.silver_v31 --relabel data/processed_v3 data/processed_v3r2   # 학습 데이터 다시 라벨

바뀐 점 (근거는 학습 데이터와 직접 쓴 대조 진단셋뿐이다. 평가셋 G-test·G-time·OOD는 보지 않았다)
1. 지표어: 언급 바로 뒤의 '상승률·증가율·상승폭·하락폭 …'을 언급 구간에 넣는다 (지침: 지표어 포함).
   ('상승세·증가세'는 개발용 라벨에서 구간 밖에 두므로 넣지 않는다.)
   그러면 그 안의 '상승'을 방향 단서로 잘못 읽지 않고, 뒤의 술어('낮아졌다', '둔화되었다')로 방향을 정한다.
   '하락폭·감소율' 같은 하락 지표어는 뒤 술어가 '축소·둔화·지속'이어도 하락(지침: 하락폭 축소 = 추세·하락).
2. 축약 활용형: '올랐·늘었'(상승), '줄었·내렸'(하락)을 방향 단서로 더한다 (v1·v2 사전에는 '오르·늘어·줄어·내려'만 있음).
부정·조건·기대는 기존 출력 형식(to_legacy)에 칸이 없어 여기서 고치지 않는다 (M4가 맡는다).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from typing import Dict, List

from . import silver, silver_v3
from .silver import attach_direction, modality, relations

# '률·율·폭'만 넣는다. '상승세·증가세'는 지침대로 변수 구간 밖에 두고(개발용 라벨 확인), 방향 처리는 규칙 v3 그대로.
UP_IND = ("상승률", "증가율", "상승폭", "증가폭", "오름폭")
DOWN_IND = ("하락률", "감소율", "하락폭", "감소폭", "내림폭")
_IND = re.compile(r"^(\s?)(" + "|".join(sorted(UP_IND + DOWN_IND, key=len, reverse=True)) + r")")
_CONTRACT = [("올랐", "UP"), ("늘었", "UP"), ("줄었", "DOWN"), ("내렸", "DOWN")]
_CONT = re.compile(r"^[은는이가을를도의]?\s?(계속\s|꾸준히\s)?(지속|이어|유지)")
_STOP = re.compile(r"(,|하고 |하며 |하였고|했고|되었고|으나 |지만 |반면)")


def _absorb_indicators(text: str, ms: List[Dict]) -> None:
    """언급 바로 뒤의 지표어를 구간에 넣고 어떤 지표어인지 기록한다. 다음 언급과 겹치면 넣지 않는다."""
    for k, m in enumerate(ms):
        mm = _IND.match(text[m["e"]:])
        if not mm or m["surface"].endswith(mm.group(2)):
            continue
        new_e = m["e"] + mm.end()
        if k + 1 < len(ms) and ms[k + 1]["s"] < new_e:
            continue
        m["e"] = new_e
        m["surface"] = text[m["s"]:new_e]
        m["ind"] = mm.group(2)


def _fix_direction(text: str, ms: List[Dict]) -> None:
    for k, m in enumerate(ms):
        if m.get("inv"):
            continue
        nxt = text[m["e"]:m["e"] + 22]
        if k + 1 < len(ms):
            nxt = nxt[: max(0, ms[k + 1]["s"] - m["e"] + 2)]
        st = _STOP.search(nxt)
        if st:
            nxt = nxt[:st.start()]
        ind = m.get("ind")
        if ind in DOWN_IND and (m["dir"] in ("UP", "DOWN") or _CONT.match(nxt)):
            m["dir"] = "DOWN"
        elif ind in UP_IND and m["dir"] in (None, "FLAT") and _CONT.match(nxt):
            m["dir"] = "UP"
        if m["dir"] is None:                      # 축약 활용형
            hits = [(nxt.find(c), c, d) for c, d in _CONTRACT if nxt.find(c) >= 0]
            if hits:
                p, c, d = min(hits)
                m["dir"], m["ds"], m["de"] = d, m["e"] + p, m["e"] + p + len(c)


def label_sentence(text: str) -> Dict:
    ms = silver_v3.find_mentions(text)
    _absorb_indicators(text, ms)
    attach_direction(text, ms)
    for m in ms:
        if m["surface"] in silver_v3.EXTRA_SELF_DIR and m["dir"] is None:
            m["dir"] = silver_v3.EXTRA_SELF_DIR[m["surface"]]
    _fix_direction(text, ms)
    rels = relations(text, ms)
    silver_v3._widen(text, ms)
    for m in ms:
        m.pop("inv", None)
        m.pop("gov", None)
        m.pop("ind", None)
    return {"mentions": ms, "modality": modality(text), "relations": rels}


def relabel(src: str, dst: str) -> dict:
    """src의 문장은 그대로 두고 라벨만 v3.1 규칙으로 바꿔 dst에 쓴다 (silver_v3.relabel과 같은 방식)."""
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
        print(f"[relabel v3.1] {name}: {len(rows):,}문장, 언급 {n_m:,}개", flush=True)
    if (s / "tokenizers").exists() and not (d / "tokenizers").exists():
        shutil.copytree(s / "tokenizers", d / "tokenizers")
    try:
        stats["source"] = s.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        stats["source"] = s.as_posix()
    stats["labeler"] = "macropath.silver_v31"
    (d / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def check(queues=("pilot", "G-dev")) -> dict:
    from .gold_eval import mention_scores, modality_scores, pair_scores
    from .gold_v3_eval import load_gold
    gold = [g for q in queues for g in load_gold(q)]
    out = {}
    for name, fn in (("silver_v3", silver_v3.label_sentence), ("silver_v31", label_sentence)):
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
