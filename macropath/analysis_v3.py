"""v3 결과 들여다보기: 유의성 검정(짝지은 부트스트랩)과 오류 분석.

    python -m macropath.analysis_v3                       # G-test, G-time -> artifacts/analysis_v3/
    python -m macropath.analysis_v3 --queues G-test --n_boot 2000 --force

비교하는 시스템
  silver : 사전 규칙 (macropath.silver)
  v2s    : experiments_v2s  (v2 분할에서 봉인 문서만 뺀 공정한 기준선)
  v3     : experiments_v3
  같은 설정의 시드 3개(42·43·44)는 따로 예측하고, 점수는 시드 평균으로 낸다 (09 노트북 표와 같은 값).

유의성 검정
  문장(또는 문서)을 복원 추출해 두 시스템을 '같은 표본'에서 함께 채점한다 → 짝지은 부트스트랩.
  한 번 뽑을 때마다 시드 3개 점수의 평균 차이를 계산하고, 그 분포에서 95% 구간과
  p(차이 ≤ 0) = 뒤 시스템이 앞 시스템보다 낫지 않았던 비율을 낸다.
  - 문장 단위: 표본이 크지만 같은 회의록 문장끼리 비슷해서 구간이 좁게 나오는 경향
  - 문서 단위: 회의록(doc_id)을 통째로 뽑는다. 더 보수적. G-time은 문서 수가 적어 구간이 넓다
  시드 사이 차이는 시드 평균으로만 반영한다 (모델을 다시 학습하는 변동은 이 검정에 들어 있지 않다).

오류 분석 (정답 언급 하나하나가 어디로 갔나)
  M1  정확 / 방향만 틀림 / 경계 차이(같은 변수, 구간만 다름) / 변수 틀림 / 놓침, 예측 쪽은 헛짚음(정답과 겹치지 않음)
  M2  혼동행렬, 사전 규칙은 맞고 모델은 틀린 문장
  M3  혼동행렬 (정답 언급을 넣었을 때)
  파이프라인  놓친 원인 쌍이 M1(변수를 못 찾음) 탓인지 M3(관계를 못 봄) 탓인지, 헛짚은 쌍은 무엇 때문인지

라벨(G 계열)은 라벨 파일에 기록된 방식으로 만든 것이므로, 점수를 보고할 때 그 기록대로 적는다.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import ROOT
from .gold_eval import _m1_counts, _pair_counts, causal_pairs
from .gold_v3_eval import GOLD_V3, load_gold, run_dirs
from .tasks import MODALITIES, REL_LABELS, node_name, region_of

OUT = ROOT / "artifacts" / "analysis_v3"
SYSTEMS = {"v2s": "experiments_v2s", "v3": "experiments_v3", "v3r": "experiments_v3r", "v3ft": "experiments_v3ft",
           "v3r_pub": "experiments_v3r_pub", "v3r_news": "experiments_v3r_news", "v3r_all": "experiments_v3r_all",
           "v3tf": "experiments_v3tf", "v3pre": "experiments_v3pre",
           "v3r2": "experiments_v3r2", "v3r2tf": "experiments_v3r2tf", "v3r2pre": "experiments_v3r2pre"}   # 규칙 v3.1 라벨       # 17: Transformer 처음부터 / MLM 사전학습
RULES = {"silver": "macropath.silver", "silver_v3": "macropath.silver_v3", "silver_v31": "macropath.silver_v31"}   # 사전 규칙 (v1·v2 판 / v3 판)
QUEUES = ["G-test", "G-time"]
DIRS = {"UP": "상승", "DOWN": "하락", "FLAT": "유지", None: "없음"}


# =================================================================== 1. 예측 (캐시)
def _seed_runs(root: str) -> dict:
    """{seed: {"m1": dir, "m2": dir, "m3": dir}} — 시드 세 과제가 모두 있는 것만."""
    by = defaultdict(dict)
    for d in run_dirs([root]):
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        by[cfg["seed"]][cfg["task"]] = d
    return {s: v for s, v in sorted(by.items()) if {"m1", "m2", "m3"} <= set(v)}


def _predict_seed(runs: dict, texts: list[str], gold: list[dict]) -> dict:
    """한 시드: M1 언급, M2 유형, M3(정답 언급 위) 관계, 파이프라인(M1 언급 위 M3) 관계."""
    import torch
    from .gold_eval import _bare_pipeline
    from .train import load_model
    torch.set_num_threads(max(1, (torch.get_num_threads() or 1)))
    p = _bare_pipeline()
    p.m1, p.t1, p.c1 = load_model(runs["m1"])
    p.m2, p.t2, p.c2 = load_model(runs["m2"])
    p.m3, p.t3, p.c3 = load_model(runs["m3"])
    m1, m2 = [], []
    for i in range(0, len(texts), 64):
        m1 += p.mentions(texts[i:i + 64])
        m2 += p.modality(texts[i:i + 64])
    gold_rel = p._relations_batch(texts, [g["mentions"] for g in gold])
    m3 = []
    for g, rels in zip(gold, gold_rel):
        pm = {(r["h"], r["t"]): r["label"] for r in rels}
        m3.append([pm.get((r["h"], r["t"]), "NONE") for r in g["relations"]])
    pipe = p._relations_batch(texts, m1)
    return {"m1": m1, "m2": m2, "m3": m3, "pipe_rel": pipe,
            "runs": {k: v.relative_to(ROOT).as_posix() for k, v in runs.items()}}


def _signature(queue: str, systems: dict) -> str:
    lab = GOLD_V3 / f"labels_{queue}.jsonl"
    parts = [str(lab.stat().st_mtime_ns)]
    for mod in RULES.values():
        f = ROOT / (mod.replace(".", "/") + ".py")
        parts.append(f"{f.name}:{f.stat().st_mtime_ns if f.exists() else 0}")
    for root in systems.values():
        for seed, runs in _seed_runs(root).items():
            for t, d in sorted(runs.items()):
                parts.append(f"{d.name}:{(d / 'best.pt').stat().st_mtime_ns}")
    return "|".join(parts)


def predict(queue: str, systems: dict = SYSTEMS, force: bool = False) -> dict:
    """대기열 하나에 대해 사전 규칙·각 시스템·각 시드 예측. artifacts/analysis_v3/preds_{queue}.json 에 캐시."""
    import importlib
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"preds_{queue}.json"
    sig = _signature(queue, systems)
    if cache.exists() and not force:
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("_sig") == sig:
            print(f"[예측] {queue}: 캐시 사용")
            return c
    gold = load_gold(queue)
    texts = [g["text"] for g in gold]
    res = {"_sig": sig, "queue": queue, "qids": [g["qid"] for g in gold], "systems": {}}
    res["rules"] = {}
    for name, mod in RULES.items():
        fn = importlib.import_module(mod).label_sentence
        sil = [fn(t) for t in texts]
        res["rules"][name] = {"m1": [s["mentions"] for s in sil], "m2": [s["modality"] for s in sil],
                              "pipe_rel": [s["relations"] for s in sil]}
    res["silver"] = res["rules"]["silver"]
    for name, root in systems.items():
        if not _seed_runs(root):
            continue
        res["systems"][name] = {}
        for seed, runs in _seed_runs(root).items():
            print(f"[예측] {queue} {name} s{seed}", flush=True)
            res["systems"][name][f"s{seed}"] = _predict_seed(runs, texts, gold)
    cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


# =================================================================== 2. 문장별 집계 (부트스트랩용)
def _prf(c):
    """c[..., 3] = (tp, fp, fn) -> F1."""
    c = np.asarray(c, dtype=float)
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


def _counts_m1(pred, gold, key):
    return np.array([_m1_counts(p, g["mentions"])[key] for p, g in zip(pred, gold)], dtype=float)


def _counts_cls(pred_lists, gold_lists, labels):
    """문장마다 (라벨 수, 3) 크기 (tp, fp, fn). 한 문장에 여러 개(M3 쌍)여도 된다."""
    out = np.zeros((len(gold_lists), len(labels), 3))
    for i, (P, G) in enumerate(zip(pred_lists, gold_lists)):
        for p, g in zip(P, G):
            for k, lab in enumerate(labels):
                out[i, k, 0] += p == lab == g
                out[i, k, 1] += p == lab != g
                out[i, k, 2] += g == lab != p
    return out


def _macro(c, present=None):
    """c: (..., 라벨, 3). present가 있으면 정답에 나온 라벨만 평균 (gold_eval.modality_scores와 같음)."""
    f = _prf(c)
    if present is None:
        return f.mean(-1)
    present = np.asarray(present)
    return (f * present).sum(-1) / np.maximum(present.sum(-1), 1)


def _pipe_recs(m1, rels):
    return [{"mentions": m, "relations": r} for m, r in zip(m1, rels)]


def _all(P: dict) -> dict:
    """규칙(시드 없음)과 모델(시드별)을 같은 모양으로: {이름: {시드: 예측}}."""
    rules = P.get("rules") or {"silver": P["silver"]}
    return {k: {"-": v} for k, v in rules.items()} | P["systems"]


def sentence_counts(P: dict, gold: list[dict]) -> dict:
    """{지표: {시스템: [시드별 문장 집계 배열]}}."""
    out = defaultdict(dict)
    systems = _all(P)
    gm = [[g["modality"]] for g in gold]
    gr = [[r["label"] for r in g["relations"]] for g in gold]
    for name, seeds in systems.items():
        for key in ("strict", "var", "lenient"):
            out[f"m1_{key}"][name] = [_counts_m1(s["m1"], gold, key) for s in seeds.values()]
        out["m2_macro"][name] = [_counts_cls([[x] for x in s["m2"]], gm, MODALITIES) for s in seeds.values()]
        recs = [_pipe_recs(s["m1"], s["pipe_rel"]) for s in seeds.values()]
        out["pair"][name] = [np.array([_pair_counts(p, g) for p, g in zip(r, gold)], dtype=float) for r in recs]
        if name not in RULES:
            out["m3_macro"][name] = [_counts_cls(s["m3"], gr, REL_LABELS) for s in seeds.values()]
    return out


def _score(metric, arrs, w=None, gold_mod=None):
    """시드 평균 점수. w: (B, n) 복원 추출 가중치. 없으면 원래 표본 하나."""
    vals = []
    for a in arrs:
        c = a.sum(0) if w is None else np.tensordot(w, a, axes=(1, 0))
        if metric == "m2_macro":
            g = gold_mod.sum(0) if w is None else w @ gold_mod
            vals.append(_macro(c, g > 0))
        elif metric == "m3_macro":
            vals.append(_macro(c))
        else:
            vals.append(_prf(c))
    return np.mean(vals, axis=0)


# =================================================================== 3. 부트스트랩
PAIRS = [("v2s", "v3"), ("silver", "v3"), ("silver", "v2s"),                       # 13 노트북
         ("silver", "silver_v3"), ("v3", "v3r"), ("silver_v3", "v3r"),               # 14: 규칙 개선과 재학습
         ("v3r", "v3ft"), ("silver_v3", "v3ft"),                                     # 14: v3 라벨 미세조정
         ("v3r", "v3r_pub"), ("v3r", "v3r_news"), ("v3r", "v3r_all"),                # 16: 출처 추가
         ("v3tf", "v3pre"), ("v3r", "v3pre"), ("v3r", "v3tf"),
         ("silver_v3", "silver_v31"), ("v3r", "v3r2"), ("silver_v31", "v3r2"),       # 규칙 v3.1과 재학습
         ("v3tf", "v3r2tf"), ("v3pre", "v3r2pre"), ("v3r2", "v3r2pre")]                       # 17: 사전학습
METRIC_NAMES = {"m1_strict": "M1 strict F1", "m1_var": "M1 변수 F1", "m1_lenient": "M1 lenient F1",
                "m2_macro": "M2 macro F1", "m3_macro": "M3 macro F1", "pair": "파이프라인 원인쌍 F1"}


def _weights(gold, unit, n_boot, rng):
    n = len(gold)
    if unit == "sentence":
        return rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    docs = sorted({g["doc_id"] for g in gold})
    pos = {d: i for i, d in enumerate(docs)}
    dw = rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=n_boot).astype(float)
    return dw[:, [pos[g["doc_id"]] for g in gold]]


def bootstrap(P: dict, gold: list[dict], n_boot=2000, seed=20261208, units=("sentence", "doc")) -> list[dict]:
    C = sentence_counts(P, gold)
    gold_mod = np.array([[g["modality"] == m for m in MODALITIES] for g in gold], dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for unit in units:
        W = _weights(gold, unit, n_boot, rng)
        for metric, by in C.items():
            point = {s: float(_score(metric, a, gold_mod=gold_mod)) for s, a in by.items()}
            boot = {s: _score(metric, a, W, gold_mod) for s, a in by.items()}
            for a, b in PAIRS:
                if a not in by or b not in by:
                    continue
                d = boot[b] - boot[a]
                rows.append({"queue": P["queue"], "unit": unit, "metric": metric, "A": a, "B": b,
                             "A_score": point[a], "B_score": point[b], "diff": point[b] - point[a],
                             "lo": float(np.quantile(d, .025)), "hi": float(np.quantile(d, .975)),
                             "p_B_not_better": float((d <= 0).mean()),
                             "n_sent": len(gold), "n_doc": len({g["doc_id"] for g in gold})})
    return rows


# =================================================================== 4. 오류 분석
def _overlap(a, b):
    return a["s"] < b["e"] and b["s"] < a["e"]


def other_mentions(queue: str) -> dict:
    """v3 라벨 중 to_legacy에서 빠진 언급 (정책조치·위험요인·사건, v1·v2에 없는 개념). qid -> 언급 목록.
    예: '기준금리를 동결' 의 기준금리는 v3에서 정책조치라 v1·v2 형식 정답에는 없다.
    모델·사전 규칙이 이것을 변수로 잡으면 채점에서는 헛짚음이 되지만, 실제로는 스키마 차이다."""
    from .data import read_jsonl
    from .schema_v3 import to_legacy
    out = {}
    p = GOLD_V3 / f"labels_{queue}.jsonl"
    for r in read_jsonl(p):
        kept = {(m["s"], m["e"]) for m in to_legacy(r)["mentions"]}
        out[r["qid"]] = [m for m in r["mentions"] if (m["s"], m["e"]) not in kept]
    return out


def classify_m1(pred: list[dict], gold: list[dict], other: list[dict] = ()):
    """정답 언급마다 범주. 예측 언급 중 정답과 안 겹치는 것은 헛짚음인데,
    v3 라벨에서 변수가 아닌 언급(other)과 겹치면 '스키마 차이'로 따로 센다."""
    cats = []
    for g in gold:
        same = [p for p in pred if (p["s"], p["e"], p["var"]) == (g["s"], g["e"], g["var"])]
        if same:
            p = same[0]
            cats.append(("정확" if p.get("dir") == g.get("dir") else "방향만 틀림", g, p))
            continue
        ov = [p for p in pred if _overlap(p, g)]
        sv = [p for p in ov if p["var"] == g["var"]]
        if sv:
            p = sv[0]
            if p["s"] <= g["s"] and p["e"] >= g["e"]:
                c = "경계: 예측이 김"
            elif p["s"] >= g["s"] and p["e"] <= g["e"]:
                c = "경계: 예측이 짧음"
            else:
                c = "경계: 어긋남"
            cats.append((c, g, p))
        elif ov:
            cats.append(("변수 틀림", g, ov[0]))
        else:
            cats.append(("놓침", g, None))
    spurious, schema = [], []
    for p in pred:
        if any(_overlap(p, g) for g in gold):
            continue
        o = next((o for o in other if _overlap(p, o)), None)
        (schema if o else spurious).append((p, o) if o else p)
    return cats, spurious, schema


M1_CATS = ["정확", "방향만 틀림", "경계: 예측이 김", "경계: 예측이 짧음", "경계: 어긋남", "변수 틀림", "놓침"]


def m1_breakdown(P, gold, other=None):
    """시스템별 범주 비율 (시드 합), 헛짚음 수, 변수별 F1(구간 겹침 + 변수 일치)."""
    systems = _all(P)
    table, per_var, pairs, missed, spur, schema_top = {}, defaultdict(dict), {}, {}, {}, {}
    n_gold = sum(len(g["mentions"]) for g in gold)
    for name, seeds in systems.items():
        cnt, nsp, nsc = Counter(), 0, 0
        sch = Counter()
        strict, relaxed = [0, 0, 0], [0, 0, 0]   # 시드 합 strict 집계 / 스키마 차이 헛짚음을 뺀 것
        vc = defaultdict(lambda: [0, 0, 0])
        bpair, miss, sp = Counter(), Counter(), Counter()
        for s in seeds.values():
            for pred, g in zip(s["m1"], gold):
                cats, spurious, schema = classify_m1(pred, g["mentions"], (other or {}).get(g["qid"], []))
                tp, fp, fn = _m1_counts(pred, g["mentions"])["strict"]
                strict[0] += tp; strict[1] += fp; strict[2] += fn
                relaxed[0] += tp; relaxed[1] += fp - len(schema); relaxed[2] += fn
                nsc += len(schema)
                for p, o in schema:
                    sch[(o["type"], o.get("concept"), g["text"][p["s"]:p["e"]])] += 1
                for c, gm, pm in cats:
                    cnt[c] += 1
                    if c.startswith("경계"):
                        bpair[(gm["surface"], g["text"][pm["s"]:pm["e"]])] += 1
                    if c == "놓침":
                        miss[(gm["surface"], gm["var"])] += 1
                nsp += len(spurious)
                for p in spurious:
                    sp[(g["text"][p["s"]:p["e"]], p["var"])] += 1
                # 변수별: 구간이 겹치고 변수가 같으면 정답
                used = set()
                for gm in g["mentions"]:
                    j = next((j for j, p in enumerate(pred) if j not in used and p["var"] == gm["var"]
                              and _overlap(p, gm)), None)
                    if j is None:
                        vc[gm["var"]][2] += 1
                    else:
                        used.add(j); vc[gm["var"]][0] += 1
                for j, p in enumerate(pred):
                    if j not in used:
                        vc[p["var"]][1] += 1
        k = len(seeds)
        table[name] = {c: cnt[c] / max(k * n_gold, 1) for c in M1_CATS} | {
            "헛짚음(정답 1개당)": nsp / max(k * n_gold, 1),
            "스키마 차이 헛짚음(정답 1개당)": nsc / max(k * n_gold, 1),
            "strict F1": float(_prf(strict)),
            "strict F1 (스키마 차이 제외)": float(_prf(relaxed))}
        schema_top[name] = [(a, b, c, n / k) for (a, b, c), n in sch.most_common(15)]
        for v, c in vc.items():
            per_var[v][name] = float(_prf(c))
            per_var[v]["n_gold"] = sum(1 for g in gold for m in g["mentions"] if m["var"] == v)
        pairs[name] = [(a, b, n / k) for (a, b), n in bpair.most_common(15)]
        missed[name] = [(a, v, n / k) for (a, v), n in miss.most_common(15)]
        spur[name] = [(a, v, n / k) for (a, v), n in sp.most_common(15)]
    return {"n_gold_mentions": n_gold, "categories": table, "per_var": dict(per_var),
            "boundary_top": pairs, "missed_top": missed, "spurious_top": spur, "schema_top": schema_top}


def confusion(pred_lists, gold_lists, labels):
    m = np.zeros((len(labels), len(labels)), dtype=int)
    ix = {l: i for i, l in enumerate(labels)}
    for P, G in zip(pred_lists, gold_lists):
        for p, g in zip(P, G):
            m[ix[g], ix[p]] += 1
    return m.tolist()


def m2_m3_confusion(P, gold):
    systems = _all(P)
    out = {"m2_labels": MODALITIES, "m3_labels": REL_LABELS, "m2": {}, "m3": {}}
    gm = [[g["modality"]] for g in gold]
    gr = [[r["label"] for r in g["relations"]] for g in gold]
    for name, seeds in systems.items():
        out["m2"][name] = (np.sum([confusion([[x] for x in s["m2"]], gm, MODALITIES) for s in seeds.values()], 0)
                           / len(seeds)).round(1).tolist()
        if name not in RULES:
            out["m3"][name] = (np.sum([confusion(s["m3"], gr, REL_LABELS) for s in seeds.values()], 0)
                               / len(seeds)).round(1).tolist()
    return out


def pipeline_blame(P, gold):
    """놓친 원인 쌍: 두 변수를 M1이 다 찾았으면 M3 탓, 아니면 M1 탓.
    헛짚은 원인 쌍: 방향만 반대 / 두 변수는 정답에도 있는데 관계를 지어냄(M3) / 정답에 없는 변수(M1)."""
    systems = _all(P)
    out = {}
    for name, seeds in systems.items():
        c = Counter()
        for s in seeds.values():
            for m1, rel, g in zip(s["m1"], s["pipe_rel"], gold):
                pr = {"mentions": m1, "relations": rel}
                Pp, Gp = causal_pairs(pr), causal_pairs(g)
                pn = {node_name(m["var"], region_of(m)) for m in m1}
                gn = {node_name(m["var"], region_of(m)) for m in g["mentions"]}
                c["맞힘"] += len(Pp & Gp)
                for a, b in Gp - Pp:
                    c["놓침: M3 (변수는 찾음)" if a in pn and b in pn else "놓침: M1 (변수를 못 찾음)"] += 1
                for a, b in Pp - Gp:
                    if (b, a) in Gp:
                        c["헛짚음: 방향 반대"] += 1
                    elif a in gn and b in gn:
                        c["헛짚음: M3 (없는 관계)"] += 1
                    else:
                        c["헛짚음: M1 (정답에 없는 변수)"] += 1
        out[name] = {k: v / len(seeds) for k, v in sorted(c.items())}
    return out


# =================================================================== 5. 예시 파일 (CSV)
def _m(m):
    return "" if m is None else f"{m.get('surface') or ''}[{m['var']}/{DIRS.get(m.get('dir'), m.get('dir'))}]"


def write_examples(P, gold, system=None, seed=None, other=None, rule=None):
    """오류 예시를 CSV로: errors_m1_{queue}.csv, errors_m2_{queue}.csv (엑셀에서 열면 됨).
    system·rule을 안 주면 있는 것 중 가장 최근 판(모델 v3ft > v3r > v3, 규칙 silver_v3 > silver)."""
    q = P["queue"]
    rules = P.get("rules") or {"silver": P["silver"]}
    system = system or next(s for s in ("v3ft", "v3r", "v3", "v2s") if s in P["systems"])
    rule = rule or next((r for r in ("silver_v31", "silver_v3") if r in rules), "silver")
    R = rules[rule]
    seed = seed or sorted(P["systems"][system])[0]
    S = P["systems"][system][seed]
    rows = []
    for who, preds in ((f"규칙 {rule}", R["m1"]), (f"{system} {seed}", S["m1"])):
        for pred, g in zip(preds, gold):
            for p in pred:
                p.setdefault("surface", g["text"][p["s"]:p["e"]])
            cats, spurious, schema = classify_m1(pred, g["mentions"], (other or {}).get(g["qid"], []))
            for c, gm, pm in cats:
                if c != "정확":
                    rows.append([q, g["qid"], who, c, _m(gm), _m(pm), g["text"]])
            for p in spurious:
                rows.append([q, g["qid"], who, "헛짚음", "", _m(p), g["text"]])
            for p, o in schema:
                rows.append([q, g["qid"], who, "스키마 차이", f"{o['surface']}[{o['type']}/{o.get('concept')}]",
                             _m(p), g["text"]])
    p1 = OUT / f"errors_m1_{q}.csv"
    with p1.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["평가셋", "qid", "시스템", "범주", "정답 언급", "예측 언급", "문장"])
        w.writerows(rows)
    rows2 = []
    for g, sm, mm in zip(gold, R["m2"], S["m2"]):
        if sm != g["modality"] or mm != g["modality"]:
            rows2.append([q, g["qid"], g["modality"], sm, mm,
                          "규칙만 맞음" if sm == g["modality"] else "모델만 맞음" if mm == g["modality"] else "둘 다 틀림",
                          g["text"]])
    p2 = OUT / f"errors_m2_{q}.csv"
    with p2.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["평가셋", "qid", "정답", f"규칙 {rule}", f"{system} {seed}", "누가 맞았나", "문장"])
        w.writerows(rows2)
    return p1, p2


# =================================================================== 6. 묶어서 실행
def analyze(queues=QUEUES, n_boot=2000, force=False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"n_boot": n_boot, "bootstrap": [], "queues": {}}
    for q in queues:
        gold = load_gold(q)
        if not gold:
            print(f"[건너뜀] {q}: 라벨 파일 없음")
            continue
        P = predict(q, force=force)
        other = other_mentions(q)
        res["bootstrap"] += bootstrap(P, gold, n_boot)
        res["queues"][q] = {"n": len(gold), "m1": m1_breakdown(P, gold, other), "confusion": m2_m3_confusion(P, gold),
                            "pipeline": pipeline_blame(P, gold),
                            "examples": [p.name for p in write_examples(P, gold, other=other)]}
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "report.md").write_text("\n".join(report_lines(res)), encoding="utf-8")
    return res


def report_lines(res) -> list[str]:
    L = ["# v3 결과 분석", "", f"부트스트랩 {res['n_boot']}회, 시드 평균. p = 뒤 시스템이 앞 시스템보다 낫지 않았던 비율.", ""]
    L += ["## 유의성 검정", "", "| 평가셋 | 단위 | 지표 | A → B | A | B | 차이 | 95% 구간 | p |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["bootstrap"]:
        L.append(f"| {r['queue']} | {'문장' if r['unit'] == 'sentence' else '문서'} | {METRIC_NAMES[r['metric']]} | "
                 f"{r['A']} → {r['B']} | {r['A_score']:.3f} | {r['B_score']:.3f} | {r['diff']:+.3f} | "
                 f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_B_not_better']:.3f} |")
    for q, v in res["queues"].items():
        sy = list(v["m1"]["categories"])
        L += ["", f"## {q} (n={v['n']}, 정답 변수 언급 {v['m1']['n_gold_mentions']}개)", "",
              "### M1: 정답 언급이 어디로 갔나 (비율)", "", "| 범주 | " + " | ".join(sy) + " |",
              "|---|" + "---|" * len(sy)]
        for c in M1_CATS + ["헛짚음(정답 1개당)", "스키마 차이 헛짚음(정답 1개당)", "strict F1", "strict F1 (스키마 차이 제외)"]:
            L.append(f"| {c} | " + " | ".join(f"{v['m1']['categories'][s][c]:.3f}" for s in sy) + " |")
        L += ["", "### 파이프라인 원인 쌍 (시드 평균 개수)", "", "| 항목 | " + " | ".join(v["pipeline"]) + " |",
              "|---|" + "---|" * len(v["pipeline"])]
        keys = sorted({k for d in v["pipeline"].values() for k in d})
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{d.get(k, 0):.1f}" for d in v["pipeline"].values()) + " |")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queues", nargs="*", default=QUEUES)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    r = analyze(a.queues, a.n_boot, a.force)
    print("\n".join(report_lines(r)))
    print("저장:", OUT)
