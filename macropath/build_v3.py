"""앱용 인과 그래프 (최종판): 규칙 v3.1이 의사록 전체를 읽고, M4가 언급마다 의미를 붙인다.

왜 이 조합인가 (자세한 근거: notebooks/19, 코드설명서 6.5절)
- 변수와 방향(L2)은 규칙 v3가 가장 정확했다 (7개 평가셋 합계 문서 F1 0.152, 신경망 0.061, 혼합 0.133).
- 의미(L3)는 규칙에 M4를 붙이면 유의하게 오른다 (0.034 -> 0.083).
- M4 모델은 저장된 것 중 G-dev 점수가 가장 높은 것을 쓴다 (m4.best_exported).

    python -m macropath.build_v3                 # artifacts/graph_v3.json, textbook_comparison_v3.json
    python -m macropath.build_v3 --limit 2000    # 빠른 확인용 (앞 2,000문장만)

출력 그래프는 build.py의 그래프와 형식이 같고(앱이 그대로 읽음), 간선마다 다음이 더 붙는다.
  sem        : 근거 문장 수 {"실현": n, "가정": n, "수준아님": n, "부정": n}
               실현/가정  = 간선 상태 (조건부인과이거나 양 끝 사실성이 전망·조건·불확실이면 가정)
               수준아님   = 양 끝 중 하나라도 측면이 수준이 아님 (변화율·추세·압력 등)
               부정       = 양 끝 중 하나라도 M4가 '부정'(일어나지 않음)으로 읽음
  evidence[] : 문장마다 status, caspect, easpect, cfact, efact
간선 자체(원인·결과·부호)는 규칙 v3.1 그대로다. M4는 간선을 지우지 않고 의미만 붙인다
(평가에서 'M4로 거름'은 L2를 올리지 못했다).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from .data import PROC, ROOT, read_jsonl
from .graph import build_graph, compare_with_textbook, novel_edges, save_graph
from .silver import node_name

ART = ROOT / "artifacts"
KEEP = ("sid", "doc_id", "meeting_date", "release_date", "year", "text")
HYPO_FACT = {"전망", "조건", "불확실"}


def _aspect_class(a):
    return "수준" if a in (None, "수준", "해당없음") else "수준아님"


def read_rules(rows, log=print):
    """규칙 v3.1로 문장마다 언급·문장 유형·관계를 붙인다."""
    from .silver_v31 import label_sentence
    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        out.append({k: r.get(k) for k in KEEP} | label_sentence(r["text"]))
        if i and i % 20000 == 0:
            log(f"  [규칙 v3.1] {i:,}/{len(rows):,} ({time.time() - t0:.0f}s)")
    return out


def attach_semantics(recs, sem, batch=4096, log=print):
    """M4로 모든 언급에 sem = {type, aspect, dir, fact}를 붙인다 (여러 문장을 한 번에 예측)."""
    from .m4 import HEADS, window
    where, items, t0 = [], [], time.time()

    def flush():
        if not items:
            return
        pr = sem.model.predict(items)
        for n, (i, j) in enumerate(where):
            recs[i]["mentions"][j]["sem"] = {h: str(pr[h][n]) for h in HEADS}
        where.clear()
        items.clear()

    done = 0
    for i, r in enumerate(recs):
        for j, m in enumerate(r["mentions"]):
            mk, mp, ep, lf, rt = window(r["text"], m["s"], m["e"])
            items.append({"marked": mk, "mpos": mp, "epos": ep, "left": lf, "right": rt,
                          "surface": r["text"][m["s"]:m["e"]], "text": r["text"], "y": {}})
            where.append((i, j))
            if len(items) >= batch:
                done += len(items)
                flush()
                log(f"  [M4] 언급 {done:,}개 ({time.time() - t0:.0f}s)")
    done += len(items)
    flush()
    log(f"  [M4] 언급 {done:,}개 완료 ({time.time() - t0:.0f}s)")
    return recs


def edge_status(rel, c, e):
    cs, es = c.get("sem") or {}, e.get("sem") or {}
    hypo = rel.get("type") == "조건부인과" or cs.get("fact") in HYPO_FACT or es.get("fact") in HYPO_FACT
    return {"status": "가정" if hypo else "실현",
            "caspect": cs.get("aspect"), "easpect": es.get("aspect"),
            "cfact": cs.get("fact"), "efact": es.get("fact")}


def edges_v3(rec):
    """silver.causal_edges와 같은 간선 + M4 의미 (graph.build_graph가 근거에 함께 저장)."""
    out, ms = [], rec["mentions"]
    for r in rec["relations"]:
        if r["label"] == "NONE":
            continue
        c, e = (ms[r["h"]], ms[r["t"]]) if r["label"] == "FWD" else (ms[r["t"]], ms[r["h"]])
        if c.get("dir") in ("UP", "DOWN") and e.get("dir") in ("UP", "DOWN"):
            out.append({"cause": node_name(c["var"], c.get("region", "국내")), "cdir": c["dir"],
                        "effect": node_name(e["var"], e.get("region", "국내")), "edir": e["dir"]}
                       | edge_status(r, c, e))
    return out


def semantic_counts(recs):
    """간선마다 근거 문장 전체에서 실현·가정·수준아님·부정을 센다 (근거 30개 제한과 무관)."""
    cnt = defaultdict(Counter)
    for r in recs:
        for x in edges_v3(r):
            k = (x["cause"], x["effect"])
            cnt[k][x["status"]] += 1
            if "수준아님" in (_aspect_class(x["caspect"]), _aspect_class(x["easpect"])):
                cnt[k]["수준아님"] += 1
            if "부정" in (x["cfact"], x["efact"]):
                cnt[k]["부정"] += 1
    return cnt


def build(limit=None, m4_path=None, log=print):
    from .m4 import Semantics
    ART.mkdir(exist_ok=True)
    rows = read_jsonl(PROC / "corpus.jsonl")
    if limit:
        rows = rows[:limit]
    log(f"[build_v3] 의사록 {len(rows):,}문장")
    recs = read_rules(rows, log)
    sem = Semantics(m4_path)
    log(f"[build_v3] M4 = {sem.meta['model']} (seed {sem.meta.get('seed')}, G-dev {sem.meta['val']['mean_f1']:.3f})")
    attach_semantics(recs, sem, log=log)

    g = build_graph(recs, edges_v3, max_minority=10)   # '다수 방향과 반대인 문장'도 앱에서 볼 수 있게
    cnt = semantic_counts(recs)
    for e in g["edges"]:
        c = cnt[(e["cause"], e["effect"])]
        e["sem"] = {k: c.get(k, 0) for k in ("실현", "가정", "수준아님", "부정")}
    g["meta"] = {"rules": "silver_v31", "m4": sem.meta["model"], "m4_seed": sem.meta.get("seed"),
                 "m4_train_sets": sem.meta.get("train_sets"), "sentences": len(rows),
                 "mentions": sum(len(r["mentions"]) for r in recs), "built": time.strftime("%Y-%m-%d %H:%M")}
    save_graph(g, ART / "graph_v3.json")
    cmp_ = compare_with_textbook(g)
    (ART / "textbook_comparison_v3.json").write_text(
        json.dumps({"v3": {"comparison": cmp_, "novel": novel_edges(g)}, "meta": g["meta"]}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    n_hypo = sum(e["sem"]["가정"] for e in g["edges"])
    n_all = sum(e["support"] for e in g["edges"])
    log(f"[build_v3] 간선 {len(g['edges'])}개, 교과서 일치 {sum(c['판정'] == '일치' for c in cmp_)}/{len(cmp_)}, "
        f"근거 중 가정 {n_hypo:,}/{n_all:,}")
    log(f"[done] -> {ART / 'graph_v3.json'}")
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="앞 N문장만 (빠른 확인용)")
    ap.add_argument("--m4", default=None, help="M4 저장 폴더 (기본: G-dev 최고)")
    a = ap.parse_args()
    build(a.limit, a.m4)
