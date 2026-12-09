"""v3 학습 라벨: 봉인되지 않은 학습 문서 문장에 v3 스키마 라벨을 붙여 미세조정 데이터로 쓴다.

    python -m macropath.v3_train sample --n 150 --batch 1      # data/gold_v3/queue_train1.jsonl
    python -m macropath.v3_train expand --batch 1               # compact_train1.jsonl -> labels_train1.jsonl
    python -m macropath.v3_train sample_hard --batch 3        # 어려운 현상(부정·조건·압력·폭 변화·기대) 150문장
    python -m macropath.v3_train build                          # data/finetune_v3/{train,val}.jsonl

흐름
1. sample : data/processed_v3/train.jsonl(봉인 문서 없음)에서 문장을 뽑는다. 파일럿 문장은 뺀다.
            변수 언급(규칙 기준)이 있는 문장 75%, 없는 문장 25% (없는 문장은 놓침·헛짚음을 배우게 한다).
2. 라벨   : 지침(docs/labeling_guide_v3.md)대로 v3 라벨. 간단 형식(compact_train*.jsonl)으로 적고 expand로 펼친다.
3. build  : 파일럿 + 학습 라벨 -> to_legacy -> 미세조정 학습 파일. 검증은 G-dev(모델 선택용 평가셋).
            M1은 방향 단서 구간(ds/de)도 학습하므로, 정답 방향과 맞는 단서를 문장에서 찾아 붙인다.

간단 형식 (한 줄 = 한 문장)
  {"qid": "...", "m": [[표현, 유형, 개념, 국가, 측면, 방향, 사실성, 핵심(0/1), 몇번째(선택)], ...],
   "r": [[원인 번호, 결과 번호, 관계 유형], ...], "mod": "FACT", "note": "..."}
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from .data import ROOT, read_jsonl, write_jsonl
from .schema_v3 import (ASPECTS, CONCEPTS, COUNTRIES, DIRECTIONS, ENTITY_TYPES, FACTUALITY, REL_TYPES,
                        SCHEMA_VERSION, SENT_MODALITY, to_legacy)

GOLD_V3 = ROOT / "data" / "gold_v3"
FT = ROOT / "data" / "finetune_v3"
SRC = ROOT / "data" / "processed_v3" / "train.jsonl"
SEED = 20261209


# ---------------------------------------------------------------- 1. 표집
def sample(n=150, batch=1, seed=SEED, max_len=220) -> Path:
    from .sealed import sealed_doc_ids
    rows = read_jsonl(SRC)
    sealed = sealed_doc_ids()
    skip = set()
    for p in GOLD_V3.glob("queue_*.jsonl"):
        skip |= {r.get("sid") for r in read_jsonl(p)}
    rows = [r for r in rows if r["doc_id"] not in sealed and r["sid"] not in skip and 25 <= len(r["text"]) <= max_len]
    rng = random.Random(seed + batch)
    with_m = [r for r in rows if r["mentions"]]
    without = [r for r in rows if not r["mentions"]]
    k = round(n * 0.75)
    pick = rng.sample(with_m, k) + rng.sample(without, n - k)
    rng.shuffle(pick)
    out = GOLD_V3 / f"queue_train{batch}.jsonl"
    assert not out.exists(), f"이미 있음: {out} (대기열은 한 번만 만든다)"
    write_jsonl([{"qid": f"T{batch}-{i:04d}", "set": f"train{batch}", "sid": r["sid"], "doc_id": r["doc_id"],
                  "text": r["text"], "meeting_date": r.get("meeting_date")} for i, r in enumerate(pick)], out)
    return out


# ---------------------------------------------------------------- 1-2. 어려운 현상 표집 (17번 대조 진단에서 못 푼 것)
HARD = {   # 이름: (정규식, 몇 문장)
    "부정": (r"(지\s*(는|도)?\s*않|하지\s*못|되지\s*못|없었|않았)", 35),
    "조건": (r"(할\s*경우|될\s*경우|하면\s|된다면|한다면|라면\s|경우에는)", 30),
    "압력·부담": (r"(압력|압박|부담)", 25),
    "폭·세 변화": (r"((상승|하락|증가|감소)(폭|세|률|율)[이가은는]?\s*(축소|확대|둔화|완화|줄|커|작아|낮아|높아|지속))", 30),
    "기대·전망·가능성": (r"(기대|전망|예상|가능성|우려)", 30),
}


def sample_hard(batch=3, seed=SEED, max_len=200, src=None) -> Path:
    """학습 문서(봉인 아님)에서 어려운 현상이 든 문장을 현상별로 정해진 수만큼 뽑는다 -> queue_train{batch}.jsonl.
    한 문장이 여러 현상에 맞으면 앞 현상에 한 번만 넣는다. 다른 대기열 문장과 같은 문장은 뺀다."""
    from .sealed import sealed_doc_ids
    rows = read_jsonl(Path(src) if src else SRC)
    sealed = sealed_doc_ids()
    skip = set()
    for q in GOLD_V3.glob("queue_*.jsonl"):
        skip |= {r.get("sid") for r in read_jsonl(q)}
    seen_text = set()
    pool = []
    for r in rows:
        if r["doc_id"] in sealed or r["sid"] in skip or not (25 <= len(r["text"]) <= max_len) or r["text"] in seen_text:
            continue
        seen_text.add(r["text"])
        pool.append(r)
    rng = random.Random(seed + 100 + batch)
    rng.shuffle(pool)
    picked, used = [], set()
    for name, (pat, k) in HARD.items():
        rx = re.compile(pat)
        cand = [r for r in pool if r["sid"] not in used and rx.search(r["text"])]
        for r in cand[:k]:
            used.add(r["sid"])
            picked.append((name, r))
    rng.shuffle(picked)
    out = GOLD_V3 / f"queue_train{batch}.jsonl"
    assert not out.exists(), f"이미 있음: {out} (대기열은 한 번만 만든다)"
    write_jsonl([{"qid": f"T{batch}-{i:04d}", "set": f"train{batch}", "sid": r["sid"], "doc_id": r["doc_id"],
                  "text": r["text"], "meeting_date": r.get("meeting_date"), "focus": name}
                 for i, (name, r) in enumerate(picked)], out)
    from collections import Counter
    print(f"[sample_hard] {out.name}: {len(picked)}문장", dict(Counter(n for n, _ in picked)))
    return out


# ---------------------------------------------------------------- 2. 간단 형식 펼치기
def _find(text, surf, nth=0):
    i = -1
    for _ in range(nth + 1):
        i = text.find(surf, i + 1)
        if i < 0:
            return None
    return i


def expand(batch=1) -> Path:
    return expand_file(GOLD_V3 / f"queue_train{batch}.jsonl", GOLD_V3 / f"compact_train{batch}.jsonl",
                       GOLD_V3 / f"labels_train{batch}.jsonl", f"train{batch}")


def expand_queue(queue: str) -> Path:
    """평가 대기열(OOD-src 등)의 간단 형식 라벨 -> data/gold_v3/labels_{queue}.jsonl (gold_v3_eval이 읽는 형식)."""
    from .gold_v3 import QUEUES
    return expand_file(QUEUES[queue], GOLD_V3 / f"compact_{queue}.jsonl", GOLD_V3 / f"labels_{queue}.jsonl", queue)


def expand_file(queue_file, compact_file, out_file, set_name) -> Path:
    q = {r["qid"]: r for r in read_jsonl(queue_file)}
    out, errs = [], []
    for c in read_jsonl(compact_file):
        r = q[c["qid"]]
        text = r["text"]
        ms = []
        for m in c.get("m", []):
            surf, typ, con, cty, asp, d, fac, core = m[:8]
            nth = m[8] if len(m) > 8 else 0
            s = _find(text, surf, nth)
            ok = s is not None and typ in ENTITY_TYPES and con in CONCEPTS and cty in COUNTRIES and asp in ASPECTS \
                and d in DIRECTIONS and fac in FACTUALITY
            if not ok:
                errs.append((c["qid"], m))
                continue
            ms.append({"s": s, "e": s + len(surf), "surface": surf, "type": typ, "concept": con, "country": cty,
                       "aspect": asp, "direction": d, "factuality": fac, "anaphor": False, "core": bool(core)})
        rels = []
        for a, b, t in c.get("r", []):
            if t in REL_TYPES and a < len(ms) and b < len(ms):
                rels.append({"cause": a, "effect": b, "type": t})
            else:
                errs.append((c["qid"], [a, b, t]))
        mod = c.get("mod", "FACT")
        assert mod in SENT_MODALITY, (c["qid"], mod)
        out.append({"qid": c["qid"], "set": set_name, "sid": r["sid"], "doc_id": r["doc_id"], "text": text,
                    "meeting_date": r.get("meeting_date"), "mentions": ms, "relations": rels, "numbers": [],
                    "modality": mod, "hard": bool(c.get("hard")), "note": c.get("note", ""), "schema": SCHEMA_VERSION})
    p = Path(out_file)
    missing = set(q) - {o["qid"] for o in out}
    if missing:
        print(f"[확인 필요] 라벨 없는 문장 {len(missing)}개:", sorted(missing)[:10])
    write_jsonl(out, p)
    if errs:
        print(f"[확인 필요] {len(errs)}건:", errs[:10])
    print(f"[expand] {len(out)}문장 -> {p.relative_to(ROOT)}")
    return p


# ---------------------------------------------------------------- 3. 미세조정 데이터
_DIR_KO = {"UP": "UP", "DOWN": "DOWN", "FLAT": "FLAT"}
# 규칙 사전(lexicon.DIRECTION)에 없는 활용형: 정답 방향의 단서 위치를 찾을 때만 쓴다
_EXTRA_CUES = {"UP": ["올랐", "늘었", "늘어났", "높아졌", "커졌", "불어났", "뛰었", "치솟"],
               "DOWN": ["내렸", "줄었", "줄어들", "낮아졌", "떨어졌", "꺾였", "주저앉"],
               "FLAT": ["그대로", "변동 없", "비슷한 수준", "같은 수준"]}


def cue_spans(text: str, mentions: list[dict], window: int = 30) -> None:
    """정답 방향과 맞는 방향 단서 위치(ds, de)를 붙인다. 규칙이 같은 방향을 찾으면 그 단서를,
    아니면 언급 뒤 window 글자 안에서 정답 방향의 단서어를 찾는다. 못 찾으면 비워 둔다(방향 태그 없이 학습)."""
    from .silver import _DIR_CUES, _FLIP, _attach_direction
    tmp = [{"s": m["s"], "e": m["e"], "surface": m.get("surface", text[m["s"]:m["e"]]), "var": m["var"], "inv": False}
           for m in mentions]
    _attach_direction(text, tmp)
    for m, t in zip(mentions, tmp):
        m["ds"] = m["de"] = None
        if m.get("dir") not in _DIR_KO:
            continue
        if t["dir"] in (m["dir"], _FLIP[m["dir"]]) and t.get("ds") is not None:
            m["ds"], m["de"] = t["ds"], t["de"]          # 반전 표현(원화 강세 등)은 단서 위치만 쓴다
            continue
        seg = text[m["e"]:m["e"] + window]
        best = None
        for cue, d in list(_DIR_CUES) + [(c, k) for k, cs in _EXTRA_CUES.items() for c in cs]:
            if d != m["dir"]:
                continue
            p = seg.find(cue)
            if p >= 0 and (best is None or p < best[0]):
                best = (p, cue)
        if best:
            m["ds"], m["de"] = m["e"] + best[0], m["e"] + best[0] + len(best[1])
    # 단서가 다른 언급과 겹치면 버린다 (tasks.char_spans도 버림)
    for m in mentions:
        if m["ds"] is not None and any(x["s"] < m["de"] and m["ds"] < x["e"] for x in mentions):
            m["ds"] = m["de"] = None


def to_train(rec: dict) -> dict:
    g = to_legacy(rec)
    cue_spans(rec["text"], g["mentions"])
    return {"sid": rec.get("sid", rec["qid"]), "doc_id": rec["doc_id"], "text": rec["text"], **g}


def build(train_sets=None, val_sets=("G-dev",)) -> dict:
    """train_sets 기본: pilot + labels_train*.jsonl 전부."""
    from .sealed import sealed_doc_ids
    if train_sets is None:
        train_sets = ["pilot"] + sorted(p.stem[len("labels_"):] for p in GOLD_V3.glob("labels_train*.jsonl"))
    sealed = sealed_doc_ids()
    tr = []
    for s in train_sets:
        rows = read_jsonl(GOLD_V3 / f"labels_{s}.jsonl")
        bad = [r["qid"] for r in rows if r["doc_id"] in sealed]
        assert not bad, f"{s}: 봉인 문서 문장이 학습 라벨에 있음 {bad[:5]}"
        tr += [to_train(r) for r in rows]
    va = [to_train(r) for s in val_sets for r in read_jsonl(GOLD_V3 / f"labels_{s}.jsonl")]
    FT.mkdir(parents=True, exist_ok=True)
    write_jsonl(tr, FT / "train.jsonl")
    write_jsonl(va, FT / "val.jsonl")
    info = {"train_sets": train_sets, "val_sets": list(val_sets), "train": len(tr), "val": len(va),
            "train_mentions": sum(len(r["mentions"]) for r in tr),
            "train_dir_cues": sum(m["ds"] is not None for r in tr for m in r["mentions"]),
            "train_causal": sum(x["label"] != "NONE" for r in tr for x in r["relations"])}
    (FT / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(info)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "sample_hard", "expand", "expand_queue", "build"])
    ap.add_argument("--queue", default=None, help="expand_queue: 평가 대기열 이름 (OOD-src, OOD-src-time)")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "sample":
        print(sample(a.n, a.batch))
    elif a.cmd == "sample_hard":
        print(sample_hard(a.batch))
    elif a.cmd == "expand":
        expand(a.batch)
    elif a.cmd == "expand_queue":
        expand_queue(a.queue)
    else:
        build()
