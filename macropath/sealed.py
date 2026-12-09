"""v3 0단계: 기준선 동결(해시 목록)과 봉인 평가 문서 선정.

python -m macropath.sealed freeze        # 기존 실험·데이터 파일의 SHA-256 목록 작성
python -m macropath.sealed verify        # 동결 목록과 지금 파일 비교 (바뀐 파일·사라진 파일 보고)
python -m macropath.sealed select        # 봉인 문서 선정 (문서 단위, 이미 있으면 덮어쓰지 않음)
python -m macropath.sealed queue         # 라벨링 대기열 작성 (문장 분할을 고친 최종 말뭉치로 한 번만)

원칙
- 평가 문장은 규칙(silver)·모델 출력을 보지 않고 무작위로 뽑는다. 규칙이 찾은 문장만 고르면 평가가 규칙 쪽으로 기운다.
- 라벨링 대기열에는 문장과 앞 문장 문맥만 넣는다. 규칙 라벨·모델 예측은 넣지 않는다(맹검).
- 봉인 문서는 v3의 silver 학습·사전학습에서 뺀다(data.py --exclude_sealed).
- 한 번 만든 봉인 목록은 다시 뽑지 않는다. 다시 뽑으면 평가셋을 보고 고른 것이 된다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import PROC, ROOT, read_jsonl, write_jsonl

T0 = "2025-11-01"                     # 시간 기준일: 이후 의사록은 G-time (학습 제외)
SEED = 20261208                       # 봉인 선정 전용 seed (학습 seed와 분리)
ERAS = [("E1", "1999-01-01", "2004-12-31"), ("E2", "2005-01-01", "2010-12-31"),
        ("E3", "2011-01-01", "2017-12-31"), ("E4", "2018-01-01", "2025-10-31")]
QUOTA = {"G-test": 100, "G-dev": 25}  # 시기별 문장 수 (4개 시기 → 400 / 100)
GTIME_N = 250
B_N = 80                              # 기존 gold 맹검 재라벨 (1차·2차 배치 반씩)

SEAL_DIR = ROOT / "data" / "sealed"
SEAL_FILE = SEAL_DIR / "sealed_docs.json"
MANIFEST = ROOT / "data" / "manifests" / "frozen_baselines.json"
FREEZE_DIRS = ["experiments", "experiments_v2", "experiments_ablation", "data/gold", "data/raw",
               "data/processed_silver_v1", "artifacts_silver_v1", "data/tokenizers"]


# ---------------------------------------------------------------- 동결
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _files():
    for d in FREEZE_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                yield p


def freeze():
    if MANIFEST.exists():
        print(f"[freeze] 이미 있음: {MANIFEST.relative_to(ROOT)} (덮어쓰지 않음, 비교는 verify)")
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": _sha256(p)} for p in _files()]
    out = {"created": dt.datetime.now().isoformat(timespec="seconds"), "dirs": FREEZE_DIRS, "files": rows}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[freeze] 파일 {len(rows):,}개, {sum(r['bytes'] for r in rows) / 1e6:,.1f} MB -> {MANIFEST.relative_to(ROOT)}")
    return out


def verify():
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    old = {r["path"]: r["sha256"] for r in m["files"]}
    now = {p.relative_to(ROOT).as_posix(): p for p in _files()}
    changed = [k for k, h in old.items() if k in now and _sha256(now[k]) != h]
    missing = [k for k in old if k not in now]
    added = [k for k in now if k not in old]
    print(f"[verify] 동결 {len(old):,}개 | 바뀜 {len(changed)} | 사라짐 {len(missing)} | 새로 생김 {len(added)}")
    for k in changed[:20]:
        print("  바뀜:", k)
    for k in missing[:20]:
        print("  사라짐:", k)
    # 새 파일은 정상일 수 있다(예: 새 평가 결과). 기존 파일이 바뀌거나 사라진 경우만 문제로 본다.
    return {"changed": changed, "missing": missing, "added": added}


# ---------------------------------------------------------------- 봉인 선정
def _era(date: str):
    for name, a, b in ERAS:
        if a <= date <= b:
            return name
    return None


def _pick_docs(docs, rng, need_sents, min_docs, sents_of):
    """무작위 순서로 문서를 더해 문장 수가 need_sents 이상, 문서 수가 min_docs 이상이 될 때까지."""
    out, n = [], 0
    for d in rng.sample(docs, len(docs)):
        out.append(d)
        n += sents_of[d]
        if n >= need_sents and len(out) >= min_docs:
            break
    return out


def select(force: bool = False):
    if SEAL_FILE.exists() and not force:
        print(f"[select] 이미 있음: {SEAL_FILE.relative_to(ROOT)} (다시 뽑지 않음)")
        return json.loads(SEAL_FILE.read_text(encoding="utf-8"))
    corpus = read_jsonl(PROC / "corpus.jsonl")
    gold = read_jsonl(ROOT / "data" / "gold" / "gold.jsonl")
    gold_docs = {g["doc_id"] for g in gold}
    by_doc = defaultdict(list)
    for r in corpus:
        by_doc[r["doc_id"]].append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sid"])
    date_of = {d: v[0]["meeting_date"] for d, v in by_doc.items()}
    sents_of = {d: len(v) for d, v in by_doc.items()}
    rng = random.Random(SEED)

    sealed = {}  # doc_id -> (set, era)
    # 문서 단위로 봉인한다. 문장 분할을 고쳐도 문서 ID는 그대로라 봉인 목록은 바뀌지 않는다.
    gtime_docs = sorted(d for d in by_doc if date_of[d] >= T0)
    for d in gtime_docs:
        sealed[d] = ("G-time", "T")
    for name, _, _ in ERAS:
        pool = sorted(d for d in by_doc if _era(date_of[d]) == name and d not in gold_docs)
        test = _pick_docs(pool, rng, 3 * QUOTA["G-test"], 3, sents_of)
        rest = [d for d in pool if d not in test]
        dev = _pick_docs(rest, rng, 2 * QUOTA["G-dev"], 1, sents_of)
        for d in test:
            sealed[d] = ("G-test", name)
        for d in dev:
            sealed[d] = ("G-dev", name)

    docs = [{"doc_id": d, "set": s, "era": e, "meeting_date": date_of[d], "title": by_doc[d][0]["title"],
             "sentences": sents_of[d]} for d, (s, e) in sorted(sealed.items(), key=lambda x: date_of[x[0]])]
    gold_in_sealed = sorted(g["sid"] for g in gold if g["doc_id"] in sealed)
    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    body = {"T0": T0, "seed": SEED, "eras": ERAS, "quota": QUOTA, "gtime_n": GTIME_N, "b_n": B_N,
            "created": dt.datetime.now().isoformat(timespec="seconds"), "docs": docs,
            "gold_sids_in_sealed_docs": gold_in_sealed}
    # 생성 시각은 빼고 해시: 같은 말뭉치·seed면 어느 컴퓨터에서 만들어도 같은 값이 나와야 한다
    body["sha256"] = hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "created"},
                                               ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    SEAL_FILE.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")

    cnt = defaultdict(lambda: [0, 0])
    for x in docs:
        cnt[x["set"]][0] += 1
        cnt[x["set"]][1] += x["sentences"]
    print(f"[select] 봉인 문서 {len(docs)}개 / 말뭉치 {len(by_doc)}개 -> {SEAL_FILE.relative_to(ROOT)}")
    for k, (nd, ns) in sorted(cnt.items()):
        print(f"  {k:7s} 문서 {nd:3d}  문장 {ns:6,d}")
    print(f"  봉인 문서 안의 기존 gold 문장 {len(gold_in_sealed)}개 (v3 미세조정에서 제외)")
    return body


def queue(force: bool = False):
    """봉인 문서에서 라벨링할 문장을 균등 무작위로 뽑는다. 문장 분할을 고친 최종 말뭉치로 한 번만 실행한다."""
    marker = SEAL_DIR / "queue_meta.json"
    if marker.exists() and not force:
        print(f"[queue] 이미 있음: {marker.relative_to(ROOT)} (다시 뽑지 않음)")
        return json.loads(marker.read_text(encoding="utf-8"))
    seal = json.loads(SEAL_FILE.read_text(encoding="utf-8"))
    sealed = {d["doc_id"]: (d["set"], d["era"]) for d in seal["docs"]}
    # v3 말뭉치(문장 분할 수정판)가 있으면 그것을 쓴다. 대기열은 최종 분할로 한 번만 만든다.
    v3 = ROOT / "data" / "processed_v3" / "corpus.jsonl"
    corpus_path = v3 if v3.exists() else PROC / "corpus.jsonl"
    print(f"[queue] 말뭉치: {corpus_path.relative_to(ROOT)}")
    corpus = read_jsonl(corpus_path)
    gold = read_jsonl(ROOT / "data" / "gold" / "gold.jsonl")
    by_doc = defaultdict(list)
    for r in corpus:
        by_doc[r["doc_id"]].append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sid"])
    gtime_docs = [d for d, (s, _) in sealed.items() if s == "G-time"]
    rng = random.Random(SEED + 1)

    def ctx(r, k=2):
        v = by_doc[r["doc_id"]]
        i = v.index(r)
        return [x["text"] for x in v[max(0, i - k):i]]

    # 문장 표본: 규칙 라벨과 무관하게 균등 무작위
    gold_sids = {g["sid"] for g in gold}
    queues = defaultdict(list)
    for set_name in ("G-test", "G-dev"):
        for name, _, _ in ERAS:
            cand = [r for d, (s, e) in sealed.items() if s == set_name and e == name for r in by_doc[d]]
            for r in rng.sample(cand, min(QUOTA[set_name], len(cand))):
                queues[set_name].append((r, name))
    cand = [r for d in gtime_docs for r in by_doc[d] if r["sid"] not in gold_sids]
    for r in rng.sample(cand, min(GTIME_N, len(cand))):
        queues["G-time"].append((r, "T"))
    # 기존 gold 맹검 재라벨 B: 배치별 반씩
    by_batch = defaultdict(list)
    for g in gold:
        by_batch[g.get("batch", 1)].append(g)
    b_rows = []
    for k in sorted(by_batch):
        b_rows += rng.sample(by_batch[k], min(B_N // max(len(by_batch), 1), len(by_batch[k])))

    SEAL_DIR.mkdir(parents=True, exist_ok=True)
    for set_name, items in queues.items():
        rng.shuffle(items)
        write_jsonl([{"qid": f"{set_name}-{i:04d}", "set": set_name, "era": era, "sid": r["sid"], "doc_id": r["doc_id"],
                      "meeting_date": r["meeting_date"], "heading": r.get("heading"), "context": ctx(r), "text": r["text"]}
                     for i, (r, era) in enumerate(items)], SEAL_DIR / f"queue_{set_name}.jsonl")
    rng.shuffle(b_rows)
    sid_row = {r["sid"]: r for r in corpus}
    write_jsonl([{"qid": f"B-{i:04d}", "set": "B", "batch": g.get("batch", 1), "sid": g["sid"], "doc_id": g["doc_id"],
                  "context": ctx(sid_row[g["sid"]]) if g["sid"] in sid_row else [], "text": g["text"]}
                 for i, g in enumerate(b_rows)], SEAL_DIR / "queue_B.jsonl")

    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "corpus_sha256": _sha256(corpus_path),
            "corpus": corpus_path.relative_to(ROOT).as_posix(), "sealed_sha256": seal["sha256"], "counts": {k: len(v) for k, v in queues.items()} | {"B": len(b_rows)}}
    marker.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[queue] {meta['counts']} -> {SEAL_DIR.relative_to(ROOT)}")
    return meta


# ---------------------------------------------------------------- 학습 쪽에서 쓰는 함수
def sealed_doc_ids() -> set:
    if not SEAL_FILE.exists():
        return set()
    return {d["doc_id"] for d in json.loads(SEAL_FILE.read_text(encoding="utf-8"))["docs"]}


def assert_no_sealed(rows, where=""):
    ids = sealed_doc_ids()
    bad = [r["sid"] for r in rows if r.get("doc_id") in ids]
    if bad:
        raise RuntimeError(f"봉인 문서가 {where}에 섞여 있습니다: {len(bad)}문장 (예: {bad[:3]})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "verify", "select", "queue"])
    ap.add_argument("--force", action="store_true", help="select: 봉인 목록을 다시 뽑는다 (평가 전에만, 이유를 기록할 것)")
    a = ap.parse_args()
    {"freeze": freeze, "verify": verify, "select": lambda: select(a.force), "queue": lambda: queue(a.force)}[a.cmd]()
