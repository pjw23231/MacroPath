"""v3-3 출처 추가 학습 데이터: 의사록(v3r) 학습 데이터에 공공문서·신문 문장을 더한다.

    python -m macropath.sources_v3 --build pub news all      # data/processed_v3r_{pub,news,all}

만드는 것
  processed_v3r_pub  : 의사록 + 공공문서(그린북·보도자료)
  processed_v3r_news : 의사록 + 신문 경제 기사
  processed_v3r_all  : 의사록 + 둘 다
  (의사록만 = 14번의 processed_v3r)

같게 두는 것 (차이가 '출처 추가' 때문인지만 보이게)
  - val / test / holdout / 토크나이저: processed_v3r 것을 그대로 복사 (모델 선택 기준도 같다)
  - 라벨: 모두 사전 규칙 v3 (macropath.silver_v3)

빼는 것
  - 봉인 문서: 의사록 G 계열(sealed_docs), 공공문서 OOD-src(sealed_public), 신문 OOD-news·OOD-news-causal(sealed_news*)
  - T0(2025-11-01) 이후 문서: G-time·OOD-src-time이 '시간 일반화'를 재도록
  - RQ3 홀드아웃 표현(data.HOLDOUT_SURFACES)이 든 문장: 사전 너머 일반화 시험이 오염되지 않게
  - 출처마다 최대 cap문장(기본: 의사록 학습 문장 수). 문서 단위로 무작위로 고른다.
  - 변수 언급이 없는 문장은 15%만 남긴다 (경제와 무관한 문장이 대부분이라).

신문 말뭉치: 국립국어원 약정(연구 목적, 재배포 금지, 2026-12-31까지). 이 컴퓨터 안에서만 만든다.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from .data import HOLDOUT_SURFACES, ROOT, read_jsonl, resolve_dir, write_jsonl

BASE = "data/processed_v3r"
SOURCES = {"public": ROOT / "data" / "processed_public" / "sentences.jsonl",
           "news": ROOT / "data" / "processed_news" / "sentences.jsonl"}
BUILDS = {"pub": ["public"], "news": ["news"], "all": ["public", "news"]}
NO_MENTION_KEEP = 0.15
SEED = 20261209


def _sealed(src: str) -> set:
    if src == "public":
        from .sealed_public import sealed_public_ids
        return sealed_public_ids()
    from .collect_news import sealed_news_ids
    return sealed_news_ids()


def _iter(path: Path):
    """큰 파일(신문 약 700MB)을 한 줄씩."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _eligible(r: dict, sealed: set, t0: str) -> bool:
    t = r.get("text") or ""
    return (r["doc_id"] not in sealed and (r.get("release_date") or "9999") < t0 and 10 <= len(t) <= 300
            and not any(s in t for s in HOLDOUT_SURFACES))


def _keep(rec: dict, rng: random.Random) -> bool:
    return bool(rec["mentions"]) or rng.random() < NO_MENTION_KEEP


def pick_docs(src: str, cap: int, seed: int = SEED) -> tuple[set, dict]:
    """1차: 문서마다 남길 문장 수를 세고, 문서를 무작위 순서로 골라 cap 문장까지."""
    from .sealed import T0
    from .silver_v3 import label_sentence
    sealed = _sealed(src)
    rng = random.Random(seed)
    per_doc, n_all = Counter(), 0
    for r in _iter(SOURCES[src]):
        n_all += 1
        if _eligible(r, sealed, T0) and _keep(label_sentence(r["text"]), rng):
            per_doc[r["doc_id"]] += 1
    docs = sorted(per_doc)
    random.Random(seed + 1).shuffle(docs)
    chosen, total = set(), 0
    for d in docs:
        if total >= cap:
            break
        chosen.add(d)
        total += per_doc[d]
    return chosen, {"sentences_read": n_all, "eligible_docs": len(per_doc), "eligible_sentences": sum(per_doc.values()),
                    "chosen_docs": len(chosen), "chosen_sentences_est": total, "sealed_docs": len(sealed)}


def rows_for(src: str, docs: set, seed: int = SEED) -> list[dict]:
    """2차: 고른 문서의 문장을 라벨해 학습 레코드로 (1차와 같은 난수 순서라 같은 문장이 남는다)."""
    from .sealed import T0
    from .silver_v3 import label_sentence
    sealed = _sealed(src)
    rng = random.Random(seed)
    out = []
    for r in _iter(SOURCES[src]):
        if not _eligible(r, sealed, T0):
            continue
        rec = label_sentence(r["text"])
        if not _keep(rec, rng) or r["doc_id"] not in docs:
            continue
        out.append({"sid": r["sid"], "doc_id": r["doc_id"], "text": r["text"], "src": src,
                    "meeting_date": None, "release_date": r.get("release_date"), "year": r.get("year"), **rec})
    return out


def check_no_sealed(rows: list[dict]) -> None:
    from .sealed import assert_no_sealed
    from .sealed_public import assert_no_sealed_public
    from .collect_news import sealed_news_ids
    assert_no_sealed(rows, "train")
    assert_no_sealed_public(rows, "train")
    bad = [r["sid"] for r in rows if r["doc_id"] in sealed_news_ids()]
    if bad:
        raise RuntimeError(f"봉인된 신문 기사가 학습 데이터에 섞여 있습니다: {len(bad)}문장 (예: {bad[:3]})")


def build(name: str, cap: int | None = None, base: str = BASE, force: bool = False) -> dict:
    out = resolve_dir(f"data/processed_v3r_{name}")
    if (out / "train.jsonl").exists() and not force:
        print(f"[sources] 이미 있음: {out.relative_to(ROOT)}")
        return json.loads((out / "stats.json").read_text(encoding="utf-8"))
    b = resolve_dir(base)
    train = read_jsonl(b / "train.jsonl")
    for r in train:
        r.setdefault("src", "minutes")
    cap = cap or len(train)
    stats = {"base": base, "cap_per_source": cap, "minutes_train": len(train), "added": {}}
    for src in BUILDS[name]:
        print(f"[sources] {name}: {src} 문서 고르는 중 (1차)…", flush=True)
        docs, info = pick_docs(src, cap)
        print(f"[sources] {name}: {src} 라벨 붙이는 중 (2차)…", flush=True)
        rows = rows_for(src, docs)
        train += rows
        info["added_sentences"] = len(rows)
        info["added_mentions"] = sum(len(r["mentions"]) for r in rows)
        stats["added"][src] = info
        print(f"[sources] {name}: {src} +{len(rows):,}문장 (문서 {len(docs):,}개)", flush=True)
    check_no_sealed(train)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, out / "train.jsonl")
    for split in ("val", "test", "holdout"):
        shutil.copyfile(b / f"{split}.jsonl", out / f"{split}.jsonl")
    if (out / "tokenizers").exists():
        shutil.rmtree(out / "tokenizers")
    shutil.copytree(b / "tokenizers", out / "tokenizers")
    stats["train_total"] = len(train)
    stats["train_by_src"] = dict(Counter(r.get("src", "minutes") for r in train))
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", nargs="+", choices=list(BUILDS), default=list(BUILDS))
    ap.add_argument("--cap", type=int, default=None, help="출처마다 최대 문장 수 (기본: 의사록 학습 문장 수)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for n in a.build:
        build(n, a.cap, force=a.force)
