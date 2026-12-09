"""국립국어원 신문 말뭉치(data/raw_news/*.zip)에서 경제 기사를 연도별로 고르게 뽑는다.

    python -m macropath.collect_news sample --per_year 5000
    python -m macropath.collect_news seal          # OOD-news 평가 문서 봉인 + 대기열 (한 번만)
    python -m macropath.collect_news seal_causal   # OOD-news-causal: 인과 문장 집중 평가셋 150문장 (한 번만)

- 압축을 풀지 않는다. 압축 안의 JSON을 ijson으로 조금씩 읽어(가장 큰 파일 1GB) 메모리가 넘치지 않는다.
- 주제(topic)에 '경제'가 들어간 기사만 쓴다. 연도마다 저수지 표집(reservoir sampling)으로 per_year건을 고르게 뽑는다
  -> 어느 판·매체·달에 기사가 몰려 있어도 연도 안에서는 균등 무작위.
- 결과: data/raw_news/econ_sample.jsonl (공공문서와 같은 문서 형식: nttId, source, dept, title, reg, license, pages)
        data/processed_news/sentences.jsonl (collect_public.doc_sentences 로 나눈 문장, econ 표시 포함)
- 이용 조건: 국립국어원 말뭉치 이용 약정(연구 목적, 재배포 금지, 사용 기간). 원문은 이 컴퓨터 밖으로 내보내지 않는다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .data import ROOT, read_jsonl, write_jsonl

NEWS = ROOT / "data" / "raw_news"
SAMPLE = NEWS / "econ_sample.jsonl"
SENTENCES = ROOT / "data" / "processed_news" / "sentences.jsonl"
LICENSE = "NIKL-신문말뭉치(약정)"
SEED = 20261212

TAG = re.compile(r"<[^>]+>")
# 기사 본문의 정형 문구: 기자 서명·이메일, 저작권 고지, 사진 설명
NEWS_BOILER = re.compile(r"[\w.\-]+@[\w\-]+\.\w|무단\s*전재|재배포\s*금지|저작권자|ⓒ|©|\[사진|<사진|사진\s*=|"
                         r"^\s*\[?[가-힣]{2,4}\s*(?:기자|특파원)\]?\s*$|기자\s*=\s*\S")


def _clean_para(s: str) -> str:
    s = TAG.sub("", s or "")
    s = s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&amp;", "&")
    return re.sub(r"\s+", " ", s).strip()


def iter_docs(zip_path: Path):
    """압축 안 JSON들의 기사를 하나씩 (메타데이터, 문단 목록)으로 낸다."""
    import ijson
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if not info.filename.lower().endswith(".json"):
                continue
            with z.open(info) as f:
                for doc in ijson.items(f, "document.item"):
                    yield info.filename, doc


def is_econ(meta: dict) -> bool:
    return "경제" in (meta.get("topic") or "")


def to_doc(doc: dict) -> dict | None:
    meta = doc.get("metadata") or {}
    date = re.sub(r"\D", "", str(meta.get("date") or ""))[:8]
    if len(date) != 8:
        return None
    paras = [_clean_para(p.get("form", "")) for p in doc.get("paragraph") or []]
    title = _clean_para(meta.get("title") or "")
    paras = [p for p in paras if p and p != title and not NEWS_BOILER.search(p)]
    # 문단 끝에 마침표가 없으면 붙인다 (문장 경계)
    paras = [p if p.endswith((".", "?", "!", "”", '"', "’", ")")) else p + "." for p in paras]
    if len(paras) < 2:
        return None
    return {"nttId": f"news-{doc.get('id')}", "source": "news", "dept": meta.get("publisher") or "",
            "title": title, "reg": f"{date[:4]}-{date[4:6]}-{date[6:]}", "topic": meta.get("topic"),
            "original_topic": meta.get("original_topic"), "license": LICENSE, "marks": [], "pages": [paras]}


def sample(per_year: int = 5000, seed: int = SEED, zips: list[Path] | None = None, log_every: int = 200000) -> dict:
    """모든 판의 경제 기사에서 연도별 저수지 표집. 같은 기사 id가 두 판에 있으면 한 번만."""
    zips = zips or sorted(NEWS.glob("*.zip"))
    rng = random.Random(seed)
    res: dict[str, list] = defaultdict(list)   # 연도 -> 뽑힌 기사
    seen_n: Counter = Counter()                # 연도별 지금까지 본 경제 기사 수
    seen_ids = set()
    topics, n_all = Counter(), 0
    for zp in zips:
        n_zip = 0
        for _, doc in iter_docs(zp):
            n_all += 1
            n_zip += 1
            meta = doc.get("metadata") or {}
            topics[meta.get("topic")] += 1
            if n_all % log_every == 0:
                print(f"  {n_all:,}건 읽음 ({zp.name})", flush=True)
            if not is_econ(meta) or doc.get("id") in seen_ids:
                continue
            seen_ids.add(doc.get("id"))
            year = re.sub(r"\D", "", str(meta.get("date") or ""))[:4]
            if len(year) != 4:
                continue
            seen_n[year] += 1
            k = seen_n[year]
            if len(res[year]) < per_year:
                res[year].append(doc)
            else:
                j = rng.randrange(k)
                if j < per_year:
                    res[year][j] = doc
        print(f"[{zp.name}] 기사 {n_zip:,}건", flush=True)
    docs = [d for y in sorted(res) for d in (to_doc(x) for x in res[y]) if d]
    docs.sort(key=lambda d: (d["reg"], d["nttId"]))
    NEWS.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "seed": seed, "per_year": per_year,
            "zips": [z.name for z in zips], "articles_read": n_all, "topics": dict(topics.most_common()),
            "econ_by_year": dict(sorted(seen_n.items())), "sampled_by_year": dict(Counter(d["reg"][:4] for d in docs))}
    (NEWS / "econ_sample_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def sentences() -> dict:
    """뽑은 기사 -> 문장 (공공문서와 같은 분할·필터, 기사 정형 문구 제외)."""
    from .collect_public import doc_sentences
    from .sealed import T0
    rows = []
    for d in read_jsonl(SAMPLE):
        for r in doc_sentences(d):
            if NEWS_BOILER.search(r["text"]):
                continue
            r["split"] = "time" if r["release_date"] >= T0 else "pre"
            rows.append(r)
    SENTENCES.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, SENTENCES)
    return {"sentences": len(rows), "econ>0": sum(r["econ"] > 0 for r in rows),
            "by_year": dict(sorted(Counter(r["year"] for r in rows).items()))}


# ---------------------------------------------------------------- OOD-news 봉인
SEAL_FILE = ROOT / "data" / "sealed" / "sealed_news.json"
PERIODS = [("E2", 2009, 2010), ("E3", 2011, 2017), ("E4", 2018, 2024)]   # 의사록 시기 구분과 같은 경계
QUOTA = 80          # 시기마다 문장 수 -> 240
PER_DOC = 3
REVISION = "r2"   # 2026-12-08: 라벨링 전에 경제 문장 기준 강화(맨 '투자', 지명 '경기도' 제외) 후 다시 봉인


def seal(force: bool = False) -> dict:
    """OOD-news: 시기(E2·E3·E4)마다 80문장, 기사당 최대 3문장, 경제 변수가 나오는 문장만. 문서 단위 봉인."""
    from .sealed import SEAL_DIR
    if SEAL_FILE.exists() and not force:
        print(f"[news] 이미 있음: {SEAL_FILE.relative_to(ROOT)} (다시 뽑지 않음)")
        return json.loads(SEAL_FILE.read_text(encoding="utf-8"))
    from .collect_public import econ_vars
    rows = read_jsonl(SENTENCES)
    by_doc = defaultdict(list)
    for r in rows:
        r["econ"] = econ_vars(r["text"])     # 경제 문장 판정은 지금 기준으로 다시 계산
        by_doc[r["doc_id"]].append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sid"])
    rng = random.Random(SEED + 1)
    sealed_docs, items = {}, []
    for name, a, b in PERIODS:
        docs = sorted(d for d, v in by_doc.items() if a <= v[0]["year"] <= b and any(r["econ"] > 0 for r in v))
        rng.shuffle(docs)
        need = QUOTA
        for d in docs:
            if need <= 0:
                break
            econ = [r for r in by_doc[d] if r["econ"] > 0]
            take = rng.sample(econ, min(PER_DOC, len(econ), need))
            items += [(r, name) for r in take]
            need -= len(take)
            sealed_docs[d] = {"doc_id": d, "set": "OOD-news", "period": name, "release_date": by_doc[d][0]["release_date"],
                              "publisher": by_doc[d][0].get("dept")}
        if need > 0:
            print(f"[news] {name}: 후보가 모자라 {QUOTA - need}문장만")

    def ctx(r, k=2):
        v = by_doc[r["doc_id"]]
        i = v.index(r)
        return [x["text"] for x in v[max(0, i - k):i]]

    rng.shuffle(items)
    write_jsonl([{"qid": f"OOD-news-{i:04d}", "set": "OOD-news", "era": per, "source": "news", "sid": r["sid"],
                  "doc_id": r["doc_id"], "meeting_date": None, "release_date": r["release_date"],
                  "heading": None, "context": ctx(r), "text": r["text"]} for i, (r, per) in enumerate(items)],
                SEAL_DIR / "queue_OOD-news.jsonl")
    s = {"revision": REVISION, "seed": SEED + 1, "periods": PERIODS, "quota": QUOTA, "per_doc": PER_DOC,
         "created": dt.datetime.now().isoformat(timespec="seconds"),
         "sentences_sha256": hashlib.sha256(SENTENCES.read_bytes()).hexdigest(), "count": len(items),
         "docs": sorted(sealed_docs.values(), key=lambda d: d["release_date"])}
    SEAL_FILE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[news] 봉인 기사 {len(sealed_docs)}개, OOD-news {len(items)}문장")
    return s


# ---------------------------------------------------------------- OOD-news-causal 봉인 (인과 문장 집중 평가셋)
SEAL_CAUSAL = ROOT / "data" / "sealed" / "sealed_news_causal.json"
CAUSAL_QUOTA = 50      # 시기마다 -> 150
CAUSAL_PER_DOC = 1     # 기사당 1문장 (기사를 넓게)
# 인과·조건 연결 표현 (넓게). 규칙의 관계 판정(silver relations)은 쓰지 않는다 -> 규칙이 잡는 관계에만 치우치지 않게
CAUSAL_CUE = re.compile(r"(으로 인해|로 인해|으로 인한|로 인한|에 따라|에 따른|의 영향으로|영향으로|영향을|여파로|여파에|"
                        r"때문|힘입어|덕분에|탓에|탓으로|등으로|등의 요인|요인으로|에 기인|기인해|으로 이어|로 이어|"
                        r"을 끌어|를 끌어|견인|작용해|작용하|작용할|파급|전이|되면서|하면서|지면서|오르면|내리면|늘면|줄면|"
                        r"할 경우|될 경우|하면 |되면 |반영해|반영하|반영한|받아 )")


def causal_candidate(text: str) -> bool:
    """경제 변수가 둘 이상(서로 다른 변수)이고, 두 변수 사이에 인과·조건 연결 표현이 있는 문장."""
    from .silver_v3 import find_mentions
    ms = find_mentions(text)
    if len({m["var"] for m in ms}) < 2:
        return False
    a, b = min(m["e"] for m in ms), max(m["s"] for m in ms)
    return bool(CAUSAL_CUE.search(text, a, b + 1))


def seal_causal(force: bool = False) -> dict:
    """OOD-news-causal: OOD-news 봉인 기사와 겹치지 않는 경제 기사에서, 인과 연결 표현이 있는 문장을
    시기마다 50문장(기사당 1문장) 뽑아 봉인한다. 고르는 데 쓴 규칙 때문에 '인과 표현이 드러난 문장'에 치우친
    평가셋이므로, 점수는 OOD-news와 따로 '인과 문장 집중 평가'로 보고한다."""
    from .sealed import SEAL_DIR
    if SEAL_CAUSAL.exists() and not force:
        print(f"[news] 이미 있음: {SEAL_CAUSAL.relative_to(ROOT)} (다시 뽑지 않음)")
        return json.loads(SEAL_CAUSAL.read_text(encoding="utf-8"))
    taken = {d["doc_id"] for d in json.loads(SEAL_FILE.read_text(encoding="utf-8"))["docs"]} if SEAL_FILE.exists() else set()
    rows = read_jsonl(SENTENCES)
    by_doc = defaultdict(list)
    for r in rows:
        if r["doc_id"] not in taken:
            by_doc[r["doc_id"]].append(r)
    for v in by_doc.values():
        v.sort(key=lambda r: r["sid"])
    rng = random.Random(SEED + 2)
    sealed_docs, items, n_cand = {}, [], Counter()
    for name, a, b in PERIODS:
        docs = sorted(d for d, v in by_doc.items() if a <= v[0]["year"] <= b)
        rng.shuffle(docs)
        need = CAUSAL_QUOTA
        for d in docs:
            if need <= 0:
                break
            cand = [r for r in by_doc[d] if 15 <= len(r["text"]) <= 250 and causal_candidate(r["text"])]
            if not cand:
                continue
            n_cand[name] += len(cand)
            take = rng.sample(cand, min(CAUSAL_PER_DOC, len(cand), need))
            items += [(r, name) for r in take]
            need -= len(take)
            sealed_docs[d] = {"doc_id": d, "set": "OOD-news-causal", "period": name,
                              "release_date": by_doc[d][0]["release_date"], "publisher": by_doc[d][0].get("dept")}
        if need > 0:
            print(f"[news] {name}: 후보가 모자라 {CAUSAL_QUOTA - need}문장만")

    def ctx(r, k=2):
        v = by_doc[r["doc_id"]]
        i = v.index(r)
        return [x["text"] for x in v[max(0, i - k):i]]

    rng.shuffle(items)
    write_jsonl([{"qid": f"OOD-news-causal-{i:04d}", "set": "OOD-news-causal", "era": per, "source": "news",
                  "sid": r["sid"], "doc_id": r["doc_id"], "meeting_date": None, "release_date": r["release_date"],
                  "heading": None, "context": ctx(r), "text": r["text"]} for i, (r, per) in enumerate(items)],
                SEAL_DIR / "queue_OOD-news-causal.jsonl")
    s = {"revision": "r1", "seed": SEED + 2, "periods": PERIODS, "quota": CAUSAL_QUOTA, "per_doc": CAUSAL_PER_DOC,
         "selection": "서로 다른 경제 변수 2개 이상(silver_v3 언급) + 두 변수 사이 인과·조건 연결 표현(CAUSAL_CUE)",
         "bias_note": "인과 표현이 드러난 문장만 고름 -> OOD-news(무작위)와 따로 보고",
         "created": dt.datetime.now().isoformat(timespec="seconds"),
         "sentences_sha256": hashlib.sha256(SENTENCES.read_bytes()).hexdigest(), "count": len(items),
         "docs": sorted(sealed_docs.values(), key=lambda d: d["release_date"])}
    SEAL_CAUSAL.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[news] 봉인 기사 {len(sealed_docs)}개, OOD-news-causal {len(items)}문장")
    return s


def sealed_news_ids() -> set:
    """뉴스 평가에 쓰는 기사 전부 (OOD-news + OOD-news-causal). 뉴스로 학습할 때 반드시 뺀다."""
    out = set()
    for f in (SEAL_FILE, SEAL_CAUSAL):
        if f.exists():
            out |= {d["doc_id"] for d in json.loads(f.read_text(encoding="utf-8"))["docs"]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "sentences", "seal", "seal_causal"])
    ap.add_argument("--per_year", type=int, default=5000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "sample":
        print(json.dumps(sample(a.per_year), ensure_ascii=False, indent=1))
        print(json.dumps(sentences(), ensure_ascii=False, indent=1))
    elif a.cmd == "sentences":
        print(json.dumps(sentences(), ensure_ascii=False, indent=1))
    elif a.cmd == "seal_causal":
        seal_causal(a.force)
    else:
        seal(a.force)
