"""전체 NLP 파이프라인과 최종 인과 그래프 평가: 규칙 기반 · 신경망 기반 · 혼합 방식 비교.

개별 모델 점수(M1 strict 등)가 아니라, 문장들에서 뽑은 **인과 그래프가 정답 그래프와 얼마나 같은가**를 잰다.

그래프 수준 (뒤로 갈수록 엄격)
  L1 쌍    : (원인 변수, 결과 변수)                                   — 기존 '원인쌍 F1'과 같은 정의
  L2 방향  : + 원인·결과 각각의 방향 (상승/하락/유지/없음)               "기준금리↓ → 가계부채↑"
  L3 의미  : + 각 끝의 측면(수준 / 수준 아님: 변화율·추세·압력·기대 …) + 간선 상태(실현 / 가정: 조건·전망·불확실)
             "물가 상승률↓(변화율)"과 "물가↓(수준)", "인하 기대 → …(가정)"과 "인하 → …(실현)"을 가른다.
  문장 단위와 **문서 단위**(한 문서의 간선을 합친 그래프 = 최종 인과 그래프) 둘 다 잰다. 주 지표는 문서 단위 L2·L3 F1.

정답 그래프: data/gold_v3/labels_*.jsonl (지침 라벨) -> to_legacy로 변수·방향·관계, 측면·사실성·관계 유형은 원래 라벨에서.
  간선 상태 = 관계가 조건부인과이거나 끝 언급의 사실성이 전망·조건·불확실이면 '가정', 아니면 '실현'.

비교하는 방식 (방식 고르기는 G-dev로만, G-test·G-time·OOD는 마지막 한 번)
  규칙    : 규칙 v1 / v3 / v3.1 (사전·규칙만)
  신경망  : M1+M2+M3 파이프라인 (BiLSTM v3r·v3r2, Transformer+MLM v3pre·v3r2pre), 그리고 그 위에 M4(신경망) 의미 분류
  혼합    : 규칙 언급 + 신경망 관계(M3) / 규칙·신경망 언급 합집합 + 신경망 관계 / 규칙 ∩ 신경망 간선 / 규칙 ∪ 신경망 간선 /
            신경망 출력 + 규칙 보정(부정된 변화 -> 방향 없음, 부정된 인과 -> 간선 제거, 조건절 -> 가정),
            각각 M4 의미 분류를 붙인 것
  출처 추가: 16번의 +공공기관 / +신문 / +둘다 모델 (seed 42만 있어 비교도 seed 42끼리)
  M4가 없는 방식은 측면을 모두 '수준'으로, 간선 상태는 문장 유형(M2 또는 규칙)이 조건·전망이면 '가정'으로 둔다.

    python -m macropath.pipeline_eval                    # 전부 -> artifacts/pipeline_eval/
    python -m macropath.pipeline_eval --queues G-dev     # 개발용만 (방식 고르기 확인)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold_v3"
ART = ROOT / "artifacts" / "pipeline_eval"
DEV = "G-dev"
TESTS = ["B", "G-test", "G-time", "OOD-src", "OOD-src-time", "OOD-news", "OOD-news-causal"]
RULES = {"규칙 v1": "silver", "규칙 v3": "silver_v3", "규칙 v3.1": "silver_v31"}
NEURAL = {"BiLSTM v3r": "experiments_v3r", "BiLSTM v3r2": "experiments_v3r2",
          "MLM v3pre": "experiments_v3pre", "MLM v3r2pre": "experiments_v3r2pre",
          # 16번: 출처를 더해 학습한 모델 (지금은 seed 42만 있음 -> 비교도 seed 42끼리)
          "BiLSTM v3r+공공기관": "experiments_v3r_pub", "BiLSTM v3r+신문": "experiments_v3r_news",
          "BiLSTM v3r+둘다": "experiments_v3r_all"}
SEEDS = [42, 43, 44]
M4_MODELS = ["tfidf_lr", "transformer_bpe_mlm"]
HYPO = {"전망", "조건", "불확실"}
LEVELS = ["L1", "L2", "L3"]
PATTERNS = {   # 진단에서 본 어려운 현상 (문장 단위 조각 평가)
    "지표어(률·율·폭)": r"(상승|증가|하락|감소|오름)(률|율|폭)",
    "축약 활용형": r"(올랐|늘었|줄었|내렸)",
    "부정": r"(지\s*(는|도)?\s*않|하지\s*못|되지\s*못)",
    "조건": r"(할\s*경우|될\s*경우|하면\s|된다면|한다면|라면\s)",
    "기대·전망·우려": r"(기대|전망|예상|가능성|우려)",
}


def _read(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def _rel(p):
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(p)


# ================================================================ 정답
def load_gold(queue: str) -> list[dict]:
    """지침 라벨 -> 문장마다 {qid, doc_id, text, mentions(var·dir·region + aspect·fact), relations(+type), modality}."""
    from .schema_v3 import to_legacy
    out = []
    from .m4 import label_path
    for r in _read(label_path(queue)):
        g = to_legacy(r)
        by_span = {(m["s"], m["e"]): i for i, m in enumerate(r["mentions"])}
        for m in g["mentions"]:
            v = r["mentions"][by_span[(m["s"], m["e"])]]
            m["aspect"], m["fact"] = v.get("aspect"), v.get("factuality")
        types = {}
        for rel in r.get("relations", []):
            a, b = r["mentions"][rel["cause"]], r["mentions"][rel["effect"]]
            types[((a["s"], a["e"]), (b["s"], b["e"]))] = rel["type"]
        for rel in g["relations"]:
            if rel["label"] == "NONE":
                continue
            h, t = g["mentions"][rel["h"]], g["mentions"][rel["t"]]
            c, e = (h, t) if rel["label"] == "FWD" else (t, h)
            rel["type"] = types.get(((c["s"], c["e"]), (e["s"], e["e"])), "인과")
        out.append({"qid": r["qid"], "doc_id": r["doc_id"], "text": r["text"], "modality": r.get("modality", "OTHER"),
                    "mentions": g["mentions"], "relations": g["relations"]})
    return out


# ================================================================ 간선
def _aspect_class(a):
    return "수준" if a in (None, "수준", "해당없음") else "수준아님"


def edges(rec: dict, level: str) -> set:
    from .tasks import node_name, region_of
    out = set()
    ms = rec["mentions"]
    for rel in rec["relations"]:
        if rel["label"] == "NONE":
            continue
        a, b = ms[rel["h"]], ms[rel["t"]]
        c, e = (a, b) if rel["label"] == "FWD" else (b, a)
        key = (node_name(c["var"], region_of(c)), node_name(e["var"], region_of(e)))
        if level in ("L2", "L3"):
            key += (c.get("dir"), e.get("dir"))
        if level == "L3":
            hypo = rel.get("type") == "조건부인과" or c.get("fact") in HYPO or e.get("fact") in HYPO
            key += (_aspect_class(c.get("aspect")), _aspect_class(e.get("aspect")), "가정" if hypo else "실현")
        out.add(key)
    return out


def _counts(P: set, G: set):
    return len(P & G), len(P - G), len(G - P)


def _f1(tp, fp, fn):
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def graph_counts(preds: list[dict], gold: list[dict], level: str):
    """문장 단위·문서 단위 (tp, fp, fn) — 문서 단위는 문서마다 간선 합집합."""
    sent = np.array([_counts(edges(p, level), edges(g, level)) for p, g in zip(preds, gold)]) if gold else np.zeros((0, 3))
    docs = defaultdict(lambda: [set(), set()])
    for p, g in zip(preds, gold):
        docs[g["doc_id"]][0] |= edges(p, level)
        docs[g["doc_id"]][1] |= edges(g, level)
    ids = sorted(docs)
    doc = np.array([_counts(*docs[d]) for d in ids]) if ids else np.zeros((0, 3))
    return sent, doc, ids


# ================================================================ 예측: 규칙 · 신경망 · 혼합
def _base_semantics(rec):
    """M4가 없을 때: 측면은 '수준', 사실성은 문장 유형에서 (조건 -> 조건, 전망 -> 전망)."""
    f = {"CONDITION": "조건", "FORECAST": "전망"}.get(rec.get("modality"), "실현")
    for m in rec["mentions"]:
        m.setdefault("aspect", "수준")
        m.setdefault("fact", f)
    return rec


def rule_preds(module: str, texts):
    import importlib
    fn = importlib.import_module(f"macropath.{module}").label_sentence
    return [_base_semantics({**fn(t), "text": t}) for t in texts]


class Neural:
    """한 실험 폴더·seed의 M1·M2·M3."""

    def __init__(self, root: str, seed: int):
        from .infer import Pipeline
        d = ROOT / root
        pick = lambda t: next((x for x in sorted(d.glob(f"{t}_*_s{seed}_*")) if (x / "best.pt").exists()), None)
        m1, m2, m3 = pick("m1"), pick("m2"), pick("m3")
        if not (m1 and m2 and m3):
            raise FileNotFoundError(f"{root} s{seed}: m1·m2·m3 중 없음")
        self.p = Pipeline(m1, m2, m3)

    def full(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            out += self.p.batch(texts[i:i + 64])
        return [_base_semantics(r) for r in out]

    def relate(self, texts, mss, mods):
        """주어진 언급 위에서 M3 관계만 다시 판단 (혼합 방식)."""
        rels = []
        for i in range(0, len(texts), 64):
            rels += self.p._relations_batch(texts[i:i + 64], mss[i:i + 64])
        return [_base_semantics({"text": t, "mentions": ms, "relations": r, "modality": md})
                for t, ms, r, md in zip(texts, mss, rels, mods)]


def _union_mentions(rule_ms, neural_ms):
    """규칙 언급을 우선하고, 규칙 언급과 겹치지 않는 신경망 언급을 더한다."""
    out = [dict(m) for m in rule_ms]
    for m in neural_ms:
        if not any(m["s"] < r["e"] and r["s"] < m["e"] for r in rule_ms):
            out.append(dict(m))
    return sorted(out, key=lambda m: m["s"])


def _strip(ms):
    return [{k: v for k, v in m.items() if k in ("s", "e", "surface", "var", "dir", "region", "ds", "de")} for m in ms]


# ================================================================ 신경망 출력을 규칙으로 보정 (부정 · 조건)
# 근거는 학습 라벨(pilot·train1·train2·train3)과 G-dev만 봤다:
#  - 언급 바로 뒤에 부정된 술어가 오면 정답 방향은 대부분 '없음' (55개 중 42개)
#  - "영향을 주지 않/작용하지 않/이어지지 않/때문은 아니"는 지침에서 부정된인과 -> 간선이 아니다
#  - 조건절(~할 경우, ~한다면, ~하면)의 원인은 사실성 '조건', 결과는 '전망' -> 간선 상태 '가정'
NEG_AFTER = re.compile(r"^[^,.;]{0,14}?(지\s*(는|도|가)?\s*않|지\s*못|(은|는|이|가)\s*아니|없었|없을|없는)")
NEG_LINK = re.compile(r"(영향을\s*(주|미치|받)지\s*(는|도)?\s*않|작용하지\s*(는|도)?\s*않|이어지지\s*(는|도)?\s*않|"
                      r"때문(은|이)\s*아니|영향은\s*(제한적|크지\s*않))")
COND_AFTER = re.compile(r"^[^,.;]{0,16}?((할|될|는|은|ㄹ)\s*경우|한다면|된다면|하게\s*되면|(?<=[르하되지오가리])면(?=\s|,)|할\s*시)")


def rule_fix(rec):
    rec = copy.deepcopy(rec)
    t, ms = rec["text"], rec["mentions"]
    for m in ms:
        if m.get("dir") and NEG_AFTER.search(t[m["e"]:m["e"] + 20]):
            m["dir"] = None
    keep = []
    for rel in rec["relations"]:
        if rel["label"] != "NONE":
            a, b = ms[rel["h"]], ms[rel["t"]]
            c, e = (a, b) if rel["label"] == "FWD" else (b, a)
            lo, hi = min(a["s"], b["s"]), max(a["e"], b["e"])
            if NEG_LINK.search(t[lo:hi + 25]):
                rel = {**rel, "label": "NONE"}
            elif COND_AFTER.search(t[c["e"]:c["e"] + 24]) and c["s"] < e["s"]:
                c["fact"], e["fact"] = "조건", ("전망" if e.get("fact") in (None, "실현") else e["fact"])
                rel = {**rel, "type": "조건부인과"}
        keep.append(rel)
    rec["relations"] = keep
    return rec


# ================================================================ M4 의미 붙이기
class M4Tagger:
    """M4(언급 의미 분류)를 학습해 두고, 어떤 방식의 언급이든 측면·사실성·유형을 붙인다."""

    def __init__(self, model: str, seed: int, train_sets=None, log=print):
        from . import m4
        self.m4 = m4
        tr, va, _ = m4.load_data(train_sets or m4.TRAIN_SETS, m4.VAL_SET, [])
        self.model = m4.make(model) if m4.model_specs()[model]["cls"] != "nn" else m4.make(model)
        t0 = time.time()
        if m4.model_specs()[model]["cls"] == "nn":
            self.model.fit(tr, va, seed=seed, log=lambda *a: None)
        else:
            self.model.fit(tr, va)
        log(f"  [M4 {model} s{seed}] 학습 {len(tr)}개 언급 ({time.time() - t0:.0f}s)")
        self.cache = {}

    DIR = {"상승": "UP", "하락": "DOWN", "유지": "FLAT", "없음": None}

    def tag(self, recs, drop_nonvar=False, set_dir=False):
        items, where = [], []
        for i, r in enumerate(recs):
            for j, m in enumerate(r["mentions"]):
                k = (r["text"], m["s"], m["e"])
                if k in self.cache:
                    continue
                mk, mp, ep, lf, rt = self.m4.window(r["text"], m["s"], m["e"])
                items.append({"marked": mk, "mpos": mp, "epos": ep, "left": lf, "right": rt, "surface": r["text"][m["s"]:m["e"]],
                              "text": r["text"], "y": {}})
                where.append(k)
        if items:
            pr = self.model.predict(items)
            for n, k in enumerate(where):
                self.cache[k] = {h: pr[h][n] for h in pr}
        out = []
        for r in recs:
            r = copy.deepcopy(r)
            keep = []
            for j, m in enumerate(r["mentions"]):
                p = self.cache[(r["text"], m["s"], m["e"])]
                m["aspect"], m["fact"] = p["aspect"], p["fact"]
                if set_dir:
                    m["dir"] = self.DIR.get(p["dir"])
                if r.get("modality") == "CONDITION" and m["fact"] == "실현":
                    m["fact"] = "조건"
                keep.append(p["type"] == "변수" or not drop_nonvar)
            if drop_nonvar:
                r["relations"] = [x for x in r["relations"] if keep[x["h"]] and keep[x["t"]]]
            out.append(r)
        return out


# ================================================================ 실행
def predict_all(queues, roots=None, m4_models=M4_MODELS, seeds=SEEDS, train_sets=None, log=print):
    """방식별·seed별 예측 (artifacts/pipeline_eval/preds_{queue}.json에 저장)."""
    from . import m4 as M4
    roots = {k: v for k, v in (roots or NEURAL).items() if (ROOT / v).exists()}
    golds = {q: load_gold(q) for q in queues}
    golds = {q: g for q, g in golds.items() if g}
    texts = {q: [g["text"] for g in G] for q, G in golds.items()}
    P = {q: defaultdict(dict) for q in golds}     # P[q][방식][seed] = 문장별 레코드
    # 규칙
    for name, mod in RULES.items():
        for q in golds:
            P[q][name][0] = rule_preds(mod, texts[q])
    # 신경망 + 혼합(규칙 v3.1과 짝)
    best_rule = "규칙 v3.1"
    for rname, root in roots.items():
        for sd in seeds:
            try:
                N = Neural(root, sd)
            except FileNotFoundError as e:
                log(f"  [건너뜀] {e}")
                continue
            for q in golds:
                full = N.full(texts[q])
                P[q][rname][sd] = full
                P[q][f"혼합: {rname} + 규칙 보정"][sd] = [rule_fix(r) for r in full]
                R = P[q][best_rule][0]
                mods = [x["modality"] for x in full]
                P[q][f"혼합: 규칙 언급 + {rname} 관계"][sd] = N.relate(texts[q], [_strip(r["mentions"]) for r in R], mods)
                P[q][f"혼합: 합집합 언급 + {rname} 관계"][sd] = N.relate(
                    texts[q], [_union_mentions(_strip(r["mentions"]), _strip(n["mentions"])) for r, n in zip(R, full)], mods)
                P[q][f"혼합: 규칙 ∩ {rname} 간선"][sd] = ("∩", best_rule, rname, sd)
                P[q][f"혼합: 규칙 ∪ {rname} 간선"][sd] = ("∪", best_rule, rname, sd)
            log(f"  [예측] {rname} s{sd}")
    # M4 의미 (각 방식 위에)
    base_names = {q: [n for n in P[q] if not n.startswith("혼합: 규칙 ∩") and not n.startswith("혼합: 규칙 ∪")] for q in golds}
    for mm in m4_models:
        if not M4.available(mm)[0]:
            log(f"  [건너뜀] M4 {mm}: {M4.available(mm)[1]}")
            continue
        sds = seeds if M4.model_specs()[mm]["cls"] == "nn" else [0]
        for k4, s4 in enumerate(sds):
            T = M4Tagger(mm, s4 if s4 else 42, train_sets, log=log)
            for q in golds:
                for name in base_names[q]:
                    for sd, recs in list(P[q][name].items()):
                        if mm != "tfidf_lr" and sd not in (0, s4):     # 신경망 M4는 같은 seed끼리, 규칙에는 seed마다
                            continue
                        key_sd = sd if sd else s4
                        fam = "혼합" if (name.startswith("규칙") or name.startswith("혼합")) else "신경망"
                        tag = "M4" if mm == "tfidf_lr" else "M4(MLM)"
                        label = f"{name} + {tag}" if fam == "신경망" or name.startswith("혼합") else f"혼합: {name} + {tag}"
                        fx = (lambda rs: [rule_fix(r) for r in rs]) if "규칙 보정" in name else (lambda rs: rs)
                        P[q][label][key_sd] = fx(T.tag(recs))
                        P[q][label + " · 유형거름"][key_sd] = fx(T.tag(recs, drop_nonvar=True))
                        P[q][label + " · 유형거름·방향"][key_sd] = fx(T.tag(recs, drop_nonvar=True, set_dir=True))
    return golds, P


def system_counts(golds, P, level):
    """C[q][방식] = [(seed, 문장 counts, 문서 counts, 문서 id)]."""
    C = {}
    for q, G in golds.items():
        C[q] = {}
        for name, by in P[q].items():
            rows = []
            for sd, recs in by.items():
                if isinstance(recs, tuple):     # 간선 집합 연산 (∩·∪)
                    op, a, b, s2 = recs
                    ra, rb = P[q][a][0], P[q][b][s2]
                    sent, docs_a, docs_b = [], defaultdict(set), defaultdict(set)
                    gdocs = defaultdict(set)
                    for x, y, g in zip(ra, rb, G):
                        ea, eb, eg = edges(x, level), edges(y, level), edges(g, level)
                        e = ea & eb if op == "∩" else ea | eb
                        sent.append(_counts(e, eg))
                        docs_a[g["doc_id"]] |= e
                        gdocs[g["doc_id"]] |= eg
                    ids = sorted(gdocs)
                    rows.append((sd, np.array(sent), np.array([_counts(docs_a[d], gdocs[d]) for d in ids]), ids))
                else:
                    s, d, ids = graph_counts(recs, G, level)
                    rows.append((sd, s, d, ids))
            C[q][name] = rows
    return C


def score_table(C):
    rows = []
    for q, by in C.items():
        for name, runs in by.items():
            fs = [_f1(*r[1].sum(0)) for r in runs]
            fd = [_f1(*r[2].sum(0)) for r in runs]
            rows.append({"queue": q, "system": name, "family": family(name), "seeds": len(runs),
                         "sent_f1": float(np.mean(fs)), "doc_f1": float(np.mean(fd)), "doc_f1_sd": float(np.std(fd))})
    return rows


def family(name):
    if name.startswith("혼합"):
        return "혼합"
    if name.startswith("규칙"):
        return "규칙"
    return "신경망"


def boot_doc(runs_a, runs_b, n_boot=2000, seed=0):
    """문서 단위 짝지은 부트스트랩 (seed 평균 문서 그래프 F1 차이)."""
    rng = np.random.default_rng(seed)
    ids = runs_a[0][3]
    n = len(ids)
    A = [r[2] for r in runs_a]
    B = [r[2] for r in runs_b]
    f = lambda Ms, idx: float(np.mean([_f1(*M[idx].sum(0)) for M in Ms]))
    full = np.arange(n)
    a0, b0 = f(A, full), f(B, full)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d.append(f(B, idx) - f(A, idx))
    d = np.array(d)
    return {"A_s": a0, "B_s": b0, "diff": b0 - a0, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_B_not_better": float(np.mean(d <= 0))}


# ================================================================ 오류 유형 · 현상별
def error_types(preds, gold):
    """L2 간선 기준. 놓친 정답 간선(FN)과 헛짚은 간선(FP)을 원인별로 센다 (문장 단위)."""
    c = Counter()
    for p, g in zip(preds, gold):
        E1p, E1g = edges(p, "L1"), edges(g, "L1")
        E2p, E2g = edges(p, "L2"), edges(g, "L2")
        E3p, E3g = edges(p, "L3"), edges(g, "L3")
        from .tasks import node_name, region_of
        pn = {node_name(m["var"], region_of(m)) for m in p["mentions"]}
        gn = {node_name(m["var"], region_of(m)) for m in g["mentions"]}
        for e in E2g:
            c["정답 간선"] += 1
            pair = e[:2]
            if e in E2p:
                c["L2 맞음"] += 1
                if not any(x[:4] == e for x in E3p if x[:4] == e and x in E3g):
                    c["L2는 맞고 의미(L3) 틀림"] += 1
            elif pair in E1p:
                c["놓침: 방향 틀림"] += 1
            elif (pair[1], pair[0]) in E1p:
                c["놓침: 인과 방향 반대"] += 1
            elif pair[0] in pn and pair[1] in pn:
                c["놓침: 관계 못 찾음"] += 1
            else:
                c["놓침: 변수(노드) 못 찾음"] += 1
        for e in E2p - E2g:
            if e[:2] in E1g or (e[1], e[0]) in E1g:
                continue          # 방향 틀림은 위에서 셈
            c["헛짚음 간선"] += 1
            c["헛짚음: 정답에 없는 변수" if not (e[0] in gn and e[1] in gn) else "헛짚음: 없는 관계"] += 1
    return c


def slices(preds, gold, level="L2"):
    """어려운 현상이 든 문장만 모아 (문장 수, tp, fp, fn)."""
    out = {}
    for name, pat in PATTERNS.items():
        rx = re.compile(pat)
        idx = [i for i, g in enumerate(gold) if rx.search(g["text"])]
        c = np.zeros(3)
        for i in idx:
            c += _counts(edges(preds[i], level), edges(gold[i], level))
        out[name] = (len(idx), *c)
    return out


# ================================================================ 보고
def run(queues=None, roots=None, n_boot=2000, train_sets=None, m4_models=M4_MODELS, seeds=SEEDS, log=print):
    queues = queues or [DEV] + TESTS
    ART.mkdir(parents=True, exist_ok=True)
    golds, P = predict_all(queues, roots, m4_models=m4_models, seeds=seeds, train_sets=train_sets, log=log)
    res = {"queues": {q: {"sentences": len(G), "docs": len({g["doc_id"] for g in G}),
                          "gold_edges_L2": int(sum(len(edges(g, "L2")) for g in G))} for q, G in golds.items()},
           "scores": {}, "selected": {}, "bootstrap": [], "errors": {}, "slices": {}}
    C = {lv: system_counts(golds, P, lv) for lv in LEVELS}
    for lv in LEVELS:
        res["scores"][lv] = score_table(C[lv])
    # 방식 고르기: 계열마다 G-dev 문서 단위 F1이 가장 높은 것 (L2·L3 따로)
    for lv in ("L2", "L3"):
        dev = [r for r in res["scores"][lv] if r["queue"] == DEV]
        res["selected"][lv] = {fam: max((r for r in dev if r["family"] == fam), key=lambda r: r["doc_f1"])["system"]
                               for fam in ("규칙", "신경망", "혼합") if any(r["family"] == fam for r in dev)}
    # 미리 정한 비교 (평가셋, 문서 단위)
    pairs = []
    for lv in ("L2", "L3"):
        s = res["selected"][lv]
        fams = list(s)
        pairs += [(lv, s[a], s[b]) for i, a in enumerate(fams) for b in fams[i + 1:]]
    pairs += [("L2", "규칙 v3", "규칙 v3.1"), ("L2", "BiLSTM v3r", "BiLSTM v3r2"), ("L2", "MLM v3pre", "MLM v3r2pre"),
              ("L3", "BiLSTM v3r", "BiLSTM v3r + M4(MLM)"), ("L3", "규칙 v3.1", "혼합: 규칙 v3.1 + M4(MLM)"),
              ("L2", "규칙 v3.1", "BiLSTM v3r"), ("L2", "BiLSTM v3r", "BiLSTM v3r + M4(MLM) · 유형거름·방향"),
              ("L2", "BiLSTM v3r", "혼합: BiLSTM v3r + 규칙 보정"), ("L3", "BiLSTM v3r", "혼합: BiLSTM v3r + 규칙 보정"),
              ("L2", "BiLSTM v3r", "BiLSTM v3r+공공기관"), ("L2", "BiLSTM v3r", "BiLSTM v3r+신문"),
              ("L2", "BiLSTM v3r", "BiLSTM v3r+둘다")]
    def _align(ra, rb):
        common = sorted({r[0] for r in ra} & {r[0] for r in rb})
        if common:
            ra, rb = [r for r in ra if r[0] in common], [r for r in rb if r[0] in common]
        return sorted(ra, key=lambda r: r[0]), sorted(rb, key=lambda r: r[0])

    tests = [q for q in golds if q != DEV]
    for lv, a, b in dict.fromkeys(pairs):
        pool_a, pool_b = None, None
        for q in tests:
            ra, rb = C[lv][q].get(a), C[lv][q].get(b)
            if not ra or not rb:
                pool_a = pool_b = False
                continue
            ra, rb = _align(ra, rb)
            res["bootstrap"].append({"level": lv, "queue": q, "A": a, "B": b, **boot_doc(ra, rb, n_boot)})
            if pool_a is False:
                continue
            if pool_a is None:
                pool_a = [[r[0], [r[2]], [f"{q}/{d}" for d in r[3]]] for r in ra]
                pool_b = [[r[0], [r[2]], [f"{q}/{d}" for d in r[3]]] for r in rb]
            elif len(pool_a) == len(ra) and len(pool_b) == len(rb):
                for P_, R_ in ((pool_a, ra), (pool_b, rb)):
                    for x, r in zip(P_, R_):
                        x[1].append(r[2])
                        x[2] += [f"{q}/{d}" for d in r[3]]
        if pool_a and len(tests) > 1:     # 평가셋을 모두 합친 문서 단위 (검정력 보강; 세트마다 문서 수만큼 가중)
            mk = lambda P_: [(x[0], None, np.concatenate(x[1]), x[2]) for x in P_]
            res["bootstrap"].append({"level": lv, "queue": "평가셋 합계", "A": a, "B": b, **boot_doc(mk(pool_a), mk(pool_b), n_boot)})
    # 오류 유형·현상별 (평가셋 합쳐서, 고른 방식 + 개선 전후)
    show = sorted(set(res["selected"]["L2"].values()) | set(res["selected"]["L3"].values()) |
                  {"규칙 v3", "규칙 v3.1", "BiLSTM v3r", "BiLSTM v3r2", "BiLSTM v3r + M4(MLM)", "혼합: BiLSTM v3r + 규칙 보정",
                   "BiLSTM v3r+둘다"})
    for name in show:
        tot, sl = Counter(), defaultdict(lambda: np.zeros(4))
        for q, G in golds.items():
            if q == DEV or name not in P[q]:
                continue
            runs = [r for r in P[q][name].values() if not isinstance(r, tuple)]
            for recs in runs:
                for k, v in error_types(recs, G).items():
                    tot[k] += v / len(runs)
                for k, v in slices(recs, G).items():
                    sl[k] += np.array(v) / len(runs)
        if tot:
            res["errors"][name] = {k: round(v, 1) for k, v in tot.items()}
            res["slices"][name] = {k: {"문장": int(round(v[0])), "정답 간선": round(float(v[1] + v[3]), 1),
                                       "L2 F1": round(_f1(*v[1:]), 3) if v[1:].sum() else None} for k, v in sl.items()}
    (ART / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (ART / "report.md").write_text(report_md(res), encoding="utf-8")
    log(f"[파이프라인 평가] 저장 {_rel(ART)}/results.json, report.md")
    return res


def report_md(res) -> str:
    L = ["# 파이프라인·인과 그래프 평가 (규칙 · 신경망 · 혼합)", "",
         "문서 단위 인과 그래프 F1 (seed 평균). L1 = 변수 쌍, L2 = + 방향, L3 = + 측면·간선 상태(실현/가정).",
         "방식 고르기는 G-dev로만 했다.", ""]
    for lv in ("L2", "L3"):
        L += [f"## 계열별로 고른 방식 ({lv}, G-dev 기준)", ""]
        for fam, name in res["selected"][lv].items():
            L.append(f"- {fam}: **{name}**")
        L.append("")
    qs = list(res["queues"])
    for lv in LEVELS:
        rows = [r for r in res["scores"][lv]]
        names = []
        for r in rows:
            if r["system"] not in names:
                names.append(r["system"])
        cell = {(r["system"], r["queue"]): r for r in rows}
        L += [f"## {lv} 문서 단위 F1", "", "| 계열 | 방식 | " + " | ".join(qs) + " |", "|---|---" + "|---" * len(qs) + "|"]
        for n in sorted(names, key=lambda n: (family(n), n)):
            L.append(f"| {family(n)} | {n} | " + " | ".join(f"{cell[(n, q)]['doc_f1']:.3f}" if (n, q) in cell else "" for q in qs) + " |")
        L.append("")
    if res["bootstrap"]:
        L += ["## 짝지은 부트스트랩 (문서 단위 2,000회)", "", "| 수준 | 평가셋 | A → B | A | B | 차이 | 95% 구간 | 판정 |",
              "|---|---|---|---|---|---|---|---|"]
        for b in res["bootstrap"]:
            j = "B가 나음" if b["lo"] > 0 else ("A가 나음" if b["hi"] < 0 else "차이 불확실")
            L.append(f"| {b['level']} | {b['queue']} | {b['A']} → {b['B']} | {b['A_s']:.3f} | {b['B_s']:.3f} | "
                     f"{b['diff']:+.3f} | [{b['lo']:+.3f}, {b['hi']:+.3f}] | {j} |")
        L.append("")
    if res["errors"]:
        keys = ["정답 간선", "L2 맞음", "L2는 맞고 의미(L3) 틀림", "놓침: 변수(노드) 못 찾음", "놓침: 관계 못 찾음",
                "놓침: 방향 틀림", "놓침: 인과 방향 반대", "헛짚음 간선", "헛짚음: 정답에 없는 변수", "헛짚음: 없는 관계"]
        L += ["## 오류 유형 (평가셋 합계, 문장 단위 L2, seed 평균)", "", "| 방식 | " + " | ".join(keys) + " |",
              "|---" * (len(keys) + 1) + "|"]
        for n, c in res["errors"].items():
            L.append(f"| {n} | " + " | ".join(str(c.get(k, 0)) for k in keys) + " |")
        L.append("")
        L += ["## 어려운 현상이 든 문장의 L2 F1 (평가셋 합계)", "", "| 방식 | " + " | ".join(PATTERNS) + " |",
              "|---" * (len(PATTERNS) + 1) + "|"]
        for n, s in res["slices"].items():
            L.append(f"| {n} | " + " | ".join((f"{s[k]['L2 F1']:.3f}" if s[k]['L2 F1'] is not None else "–") + f" ({s[k]['문장']}문장·{s[k]['정답 간선']}간선)" for k in PATTERNS) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queues", nargs="*", default=None)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--train_sets", nargs="*", default=None, help="M4 학습 세트 (기본 pilot train1 train2; train3 라벨이 있으면 넣는다)")
    a = ap.parse_args()
    run(a.queues, n_boot=a.n_boot, train_sets=a.train_sets)
