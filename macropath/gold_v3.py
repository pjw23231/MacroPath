"""v3 맹검 라벨 저장소.

- 대기열: data/sealed/queue_{G-test,G-dev,G-time,B}.jsonl (macropath.sealed queue), data/gold_v3/queue_pilot.jsonl
- 라벨:   data/gold_v3/labels_{대기열}.jsonl — 문장(qid)마다 한 줄, 다시 저장하면 덮어쓴다
- 대기열에는 규칙(silver) 라벨·모델 예측이 없다. 라벨링 화면도 이것들을 읽지 않는다.
- 초안: data/gold_v3/draft_{대기열}.jsonl — 파일럿 등 학습용 대기열에서만 읽는다(DRAFT_ALLOWED). 평가셋은 늘 빈 화면.

python -m macropath.gold_v3 pilot   # 파일럿 100문장 대기열 (봉인·기존 gold 문서 제외, 무작위)
python -m macropath.gold_v3 status  # 대기열별 진행 상황
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from .data import ROOT, read_jsonl, write_jsonl

GOLD_V3 = ROOT / "data" / "gold_v3"
SEAL_DIR = ROOT / "data" / "sealed"
QUEUES = {
    "pilot": GOLD_V3 / "queue_pilot.jsonl",
    "train3": GOLD_V3 / "queue_train3.jsonl",               # 학습용: 어려운 현상 150문장 (v3_train.sample_hard)
    "G-test": SEAL_DIR / "queue_G-test.jsonl",
    "G-dev": SEAL_DIR / "queue_G-dev.jsonl",
    "G-time": SEAL_DIR / "queue_G-time.jsonl",
    "B": SEAL_DIR / "queue_B.jsonl",
    "OOD-src": SEAL_DIR / "queue_OOD-src.jsonl",            # 공공문서 (sealed_public.build)
    "OOD-src-time": SEAL_DIR / "queue_OOD-src-time.jsonl",
    "OOD-news": SEAL_DIR / "queue_OOD-news.jsonl",          # 신문 말뭉치 (collect_news.seal)
    "OOD-news-causal": SEAL_DIR / "queue_OOD-news-causal.jsonl",   # 신문 인과 문장 집중 (collect_news.seal_causal)
}
# 초안(미리 채운 라벨)을 읽어도 되는 대기열. 평가셋(G-test·G-dev·G-time·B)은 맹검이라 절대 넣지 않는다.
# 2026-12-08 파일럿을 초안 없이 처음부터 다시 라벨링하기로 함 -> 초안을 화면에 띄우지 않는다.
# 초안 파일(draft_pilot.jsonl)은 남겨 두고, 라벨링이 끝난 뒤 사람 라벨과 비교하는 데만 쓴다.
DRAFT_ALLOWED: set[str] = set()
PILOT_N = 100
PILOT_SEED = 20261209


def labels_path(queue: str):
    return GOLD_V3 / f"labels_{queue}.jsonl"


def load_queue(queue: str) -> list[dict]:
    p = QUEUES[queue]
    return read_jsonl(p) if p.exists() else []


def drafts_path(queue: str):
    return GOLD_V3 / f"draft_{queue}.jsonl"


def load_drafts(queue: str) -> dict:
    """검토용 초안. 평가 대기열에서는 파일이 있어도 읽지 않는다."""
    if queue not in DRAFT_ALLOWED:
        return {}
    p = drafts_path(queue)
    return {r["qid"]: r for r in read_jsonl(p)} if p.exists() else {}


def load_labels(queue: str) -> dict:
    p = labels_path(queue)
    return {r["qid"]: r for r in read_jsonl(p)} if p.exists() else {}


def save_labels(queue: str, labels: dict):
    GOLD_V3.mkdir(parents=True, exist_ok=True)
    # 줄바꿈을 \n으로 고정: Windows와 다른 환경에서 같은 파일이 같은 해시를 갖게
    with labels_path(queue).open("w", encoding="utf-8", newline="\n") as f:
        for r in labels.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_pilot(force: bool = False):
    out = QUEUES["pilot"]
    if out.exists() and not force:
        print(f"[pilot] 이미 있음: {out.relative_to(ROOT)}")
        return read_jsonl(out)
    from .sealed import sealed_doc_ids
    corpus = read_jsonl(ROOT / "data" / "processed_v3" / "corpus.jsonl")
    gold_docs = {g["doc_id"] for g in read_jsonl(ROOT / "data" / "gold" / "gold.jsonl")}
    sealed = sealed_doc_ids()
    by_doc = defaultdict(list)
    for r in corpus:
        by_doc[r["doc_id"]].append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sid"])
    pool = [r for d, v in by_doc.items() if d not in sealed and d not in gold_docs for r in v]
    rng = random.Random(PILOT_SEED)
    picked = rng.sample(pool, PILOT_N)

    def ctx(r):
        v = by_doc[r["doc_id"]]
        i = v.index(r)
        return [x["text"] for x in v[max(0, i - 2):i]]

    rows = [{"qid": f"pilot-{i:04d}", "set": "pilot", "sid": r["sid"], "doc_id": r["doc_id"],
             "meeting_date": r["meeting_date"], "heading": r.get("heading"), "context": ctx(r), "text": r["text"]}
            for i, r in enumerate(picked)]
    GOLD_V3.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, out)
    print(f"[pilot] {len(rows)}문장 (후보 {len(pool):,}문장, 봉인·기존 gold 문서 제외) -> {out.relative_to(ROOT)}")
    return rows


def status():
    for q in QUEUES:
        n, done = len(load_queue(q)), len(load_labels(q))
        if n:
            print(f"{q:7s} {done:4d} / {n:4d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "status"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    make_pilot(a.force) if a.cmd == "pilot" else status()
