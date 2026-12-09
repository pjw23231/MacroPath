"""공공문서(그린북·보도자료) 평가셋 봉인과 라벨링 대기열.

    python -m macropath.sealed_public build      # 한 번만: 문서 봉인 + OOD-src / OOD-src-time 대기열
    python -m macropath.sealed_public status

- 입력: data/processed_public/sentences.jsonl (08 노트북 3번 셀 결과)
- 봉인 단위는 문서다. 봉인된 문서는 앞으로 공공문서를 학습에 넣을 때 통째로 뺀다(assert_no_sealed_public).
- OOD-src      : T0 이전 공공문서. 출처(그린북·보도자료) × 시기(P1 2007~2010, P2 2011~2017, P3 2018~T0) 칸마다 같은 수.
- OOD-src-time : T0(2025-11-01) 이후 공공문서. 출처마다 같은 수.
- 문장은 경제 변수가 하나 이상 나오는 것(econ>0)만, 한 문서에서 최대 PER_DOC개. 규칙 라벨·모델 예측과 무관하게 무작위.
- 대기열 행 형식은 의사록 대기열(sealed.queue)과 같다 (qid, set, era, sid, doc_id, heading, context, text) + source.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import ROOT, read_jsonl, write_jsonl
from .sealed import SEAL_DIR, SEED, T0

SENTENCES = ROOT / "data" / "processed_public" / "sentences.jsonl"
SEAL_FILE = SEAL_DIR / "sealed_public.json"
PERIODS = [("P1", 2007, 2010), ("P2", 2011, 2017), ("P3", 2018, 2100)]
SOURCES = ["greenbook", "press"]
QUOTA = {"OOD-src": 34, "OOD-src-time": 75}   # 칸마다 문장 수: OOD-src 2출처×3시기×34 = 204, time 2출처×75 = 150
PER_DOC = 5
# 2026-12-08 r2: 라벨링 전에 경제 문장 기준 강화(맨 '투자'만 있는 문장, 지명 '경기도' 제외) 후 다시 봉인
REVISION = "r2"


def period_of(r: dict) -> str:
    if r["release_date"] >= T0:
        return "T"
    y = int(r["release_date"][:4])
    return next(n for n, a, b in PERIODS if a <= y <= b)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(force: bool = False) -> dict:
    if SEAL_FILE.exists() and not force:
        print(f"[public] 이미 있음: {SEAL_FILE.relative_to(ROOT)} (다시 뽑지 않음)")
        return json.loads(SEAL_FILE.read_text(encoding="utf-8"))
    from .collect_public import econ_vars
    rows = read_jsonl(SENTENCES)
    for r in rows:              # 경제 문장 판정은 지금 기준(econ_vars)으로 다시 계산
        r["econ"] = econ_vars(r["text"])
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc_id"]].append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sid"])
    rng = random.Random(SEED + 2)

    # 칸(출처, 시기)별 후보 문서: 경제 문장이 있는 문서
    cells = defaultdict(list)
    for d, v in by_doc.items():
        econ = [r for r in v if r.get("econ", 0) > 0]
        if econ:
            cells[(v[0]["source"], period_of(v[0]))].append(d)
    sealed_docs, queues = {}, defaultdict(list)
    for set_name, periods in (("OOD-src", [p[0] for p in PERIODS]), ("OOD-src-time", ["T"])):
        for src in SOURCES:
            for per in periods:
                docs = sorted(cells[(src, per)])
                rng.shuffle(docs)
                need, picked = QUOTA[set_name], []
                for d in docs:   # 문서를 무작위 순서로 넣으며, 문서당 최대 PER_DOC문장
                    if need <= 0:
                        break
                    econ = [r for r in by_doc[d] if r.get("econ", 0) > 0]
                    take = rng.sample(econ, min(PER_DOC, len(econ), need))
                    picked += take
                    need -= len(take)
                    sealed_docs[d] = {"doc_id": d, "set": set_name, "source": src, "period": per,
                                      "release_date": by_doc[d][0]["release_date"], "title": by_doc[d][0]["title"]}
                if need > 0:
                    print(f"[public] {set_name} {src} {per}: 후보가 모자라 {QUOTA[set_name] - need}문장만")
                queues[set_name] += [(r, per) for r in picked]

    def ctx(r, k=2):
        v = by_doc[r["doc_id"]]
        i = v.index(r)
        return [x["text"] for x in v[max(0, i - k):i]]

    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for set_name, items in queues.items():
        rng.shuffle(items)
        write_jsonl([{"qid": f"{set_name}-{i:04d}", "set": set_name, "era": per, "source": r["source"],
                      "sid": r["sid"], "doc_id": r["doc_id"], "meeting_date": None, "release_date": r["release_date"],
                      "heading": r.get("heading"), "context": ctx(r), "text": r["text"]}
                     for i, (r, per) in enumerate(items)], SEAL_DIR / f"queue_{set_name}.jsonl")
        counts[set_name] = len(items)
    seal = {"T0": T0, "revision": REVISION, "seed": SEED + 2, "periods": PERIODS, "quota_per_cell": QUOTA, "per_doc": PER_DOC,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "sentences": SENTENCES.relative_to(ROOT).as_posix(), "sentences_sha256": _sha256(SENTENCES),
            "counts": counts, "docs": sorted(sealed_docs.values(), key=lambda d: (d["set"], d["release_date"]))}
    SEAL_FILE.write_text(json.dumps(seal, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[public] 봉인 문서 {len(sealed_docs)}개, 대기열 {counts}")
    return seal


def sealed_public_ids() -> set:
    if not SEAL_FILE.exists():
        return set()
    return {d["doc_id"] for d in json.loads(SEAL_FILE.read_text(encoding="utf-8"))["docs"]}


def assert_no_sealed_public(rows, where=""):
    ids = sealed_public_ids()
    bad = [r.get("sid") for r in rows if r.get("doc_id") in ids]
    if bad:
        raise RuntimeError(f"봉인된 공공문서가 {where}에 섞여 있습니다: {len(bad)}문장 (예: {bad[:3]})")


def status():
    if not SEAL_FILE.exists():
        print("[public] 아직 봉인하지 않음")
        return
    s = json.loads(SEAL_FILE.read_text(encoding="utf-8"))
    by = defaultdict(int)
    for d in s["docs"]:
        by[(d["set"], d["source"], d["period"])] += 1
    print("대기열", s["counts"])
    for k, v in sorted(by.items()):
        print(" ", *k, f"문서 {v}개")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "status"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build(a.force) if a.cmd == "build" else status()
