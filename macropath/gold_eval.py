"""학습된 모델을 사람 정답(data/gold/gold.jsonl)으로 채점한다.

python -m macropath.gold_eval            # experiments/ + 튜닝 실험 전부 -> artifacts/gold_eval.json
python -m macropath.gold_eval --force    # 캐시 무시하고 다시 계산

왜 train.py 안의 test_gold를 쓰지 않나
 - M1은 학습할 때 변수 구간(VAR_)과 방향 단서 구간(DIR_, silver의 ds/de)을 따로 태깅한다.
   사람 정답에는 방향 단서 위치(ds/de)가 없고 변수마다 방향 값만 있으므로, 토큰 BIO 점수를 그대로 내면
   모델이 맞게 찾은 방향 단서가 전부 오답(FP)으로 잡힌다.
 - 그래서 여기서는 추론 파이프라인(infer.Pipeline)이 실제로 내는 형태, 즉 '변수 언급 + 방향 값'으로 채점한다.
   사전 규칙(silver)도 똑같은 방식으로 채점하므로 두 점수를 바로 비교할 수 있다.

지표
 - M1 strict  : (시작, 끝, 변수, 방향)이 모두 같아야 정답  ← report.py silver_vs_gold 의 mention_f1 과 같은 정의
 - M1 var     : (시작, 끝, 변수)만 비교 — 방향을 뺀 변수 인식
 - M1 lenient : 같은 변수이고 구간이 겹치며 방향이 같으면 정답 — '가계대출 금리' vs '금리' 같은 경계 차이를 봐준다
 - M2         : 문장 유형 macro-F1, 정확도
 - M3         : 사람 정답의 변수 언급을 그대로 주고, 사람이 라벨한 변수 쌍마다 NONE/FWD/BWD를 맞히는지
                (macro-F1, 원인 관계 FWD+BWD micro-F1) — M1 오류와 분리한 순수 관계 분류 성능
 - 지역      : 구간·변수가 맞은 언급 중 국내/해외가 맞은 비율과 해외 F1 (유가·미국금리처럼 항상 해외인 변수는 뺌)
 - 분할      : all / test·holdout(코퍼스 분할) / gdev·gtest(gold를 문서 단위로 반씩 나눈 것, crc32(doc_id) 짝수 = gdev)
               모델 선택·튜닝은 gdev로만 하고 gtest는 최종 보고에만 쓴다
 - 전체 파이프라인: 최고 M1+M3 조합으로 문장에서 (원인 변수, 결과 변수) 쌍을 뽑아 사람 정답과 비교
                → report.py 의 silver causal_pair_f1 과 같은 정의
"""
from __future__ import annotations

import argparse
import json
import zlib
from collections import Counter
from pathlib import Path

from .data import ROOT
from .gold import load_gold
from .silver import label_sentence
from .tasks import FIXED_REGION, MODALITIES, node_name, region_of

ART = ROOT / "artifacts"
CACHE = ART / "gold_eval.json"


# ---------------------------------------------------------------- 공통 채점 함수
def _f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _m1_counts(P, G):
    """한 문장의 strict / var / lenient (tp, fp, fn)."""
    out = {}
    for key, f in (("strict", lambda m: (m["s"], m["e"], m["var"], m.get("dir"))),
                   ("var", lambda m: (m["s"], m["e"], m["var"]))):
        ps, gs = {f(m) for m in P}, {f(m) for m in G}
        out[key] = (len(ps & gs), len(ps - gs), len(gs - ps))
    # lenient: 같은 변수·같은 방향이고 구간이 겹치면 정답, 한 정답에 예측 하나만 짝짓는다
    used, tp = set(), 0
    for g in G:
        for j, p in enumerate(P):
            if j not in used and p["var"] == g["var"] and p["s"] < g["e"] and g["s"] < p["e"] \
                    and p.get("dir") == g.get("dir"):
                used.add(j); tp += 1
                break
    out["lenient"] = (tp, len(P) - tp, len(G) - tp)
    return out


def part(g) -> str:
    """gold를 문서 단위로 반씩: dev(튜닝·선택용) / test(최종 보고용)."""
    return "dev" if zlib.crc32(g["doc_id"].encode()) % 2 == 0 else "test"


def region_scores(preds, golds):
    """구간·변수가 맞은 언급에서 국내/해외 정확도와 해외 F1 (항상 해외인 변수는 제외)."""
    ok = n = tp = fp = fn = 0
    for P, G in zip(preds, golds):
        pm = {(m["s"], m["e"], m["var"]): m for m in P}
        for g in G:
            p = pm.get((g["s"], g["e"], g["var"]))
            if p is None or g["var"] in FIXED_REGION:
                continue
            gr, pr = region_of(g), region_of(p)
            n += 1; ok += gr == pr
            tp += gr == pr == "해외"; fp += pr == "해외" != gr; fn += gr == "해외" != pr
    return {"accuracy": ok / max(n, 1), "foreign_f1": _f1(tp, fp, fn), "n": n}


def mention_scores(preds, golds):
    """preds, golds: 문장별 mention 리스트. strict / var / lenient F1."""
    c = {k: [0, 0, 0] for k in ("strict", "var", "lenient")}
    for P, G in zip(preds, golds):
        for k, v in _m1_counts(P, G).items():
            for i in range(3):
                c[k][i] += v[i]
    return {f"{k}_f1": _f1(*v) for k, v in c.items()}


def modality_scores(preds, golds):
    acc = sum(p == g for p, g in zip(preds, golds)) / max(len(golds), 1)
    f1s = []
    per = {}
    for lab in MODALITIES:
        tp = sum(p == lab and g == lab for p, g in zip(preds, golds))
        fp = sum(p == lab and g != lab for p, g in zip(preds, golds))
        fn = sum(p != lab and g == lab for p, g in zip(preds, golds))
        per[lab] = _f1(tp, fp, fn)
        if tp + fn:  # 정답에 있는 유형만 평균 (CONDITION이 12개뿐이라도 포함)
            f1s.append(per[lab])
    return {"accuracy": acc, "macro_f1": sum(f1s) / len(f1s), "per_class": per}


def causal_pairs(rec):
    """(원인 변수, 결과 변수) 집합 — report.silver_vs_gold 와 같은 정의."""
    out = set()
    for r in rec["relations"]:
        if r["label"] == "NONE":
            continue
        a, b = rec["mentions"][r["h"]], rec["mentions"][r["t"]]
        c, t = (a, b) if r["label"] == "FWD" else (b, a)
        out.add((node_name(c["var"], region_of(c)), node_name(t["var"], region_of(t))))
    return out


def _pair_counts(p, g):
    P, G = causal_pairs(p), causal_pairs(g)
    return (len(P & G), len(P - G), len(G - P))


def pair_scores(pred_recs, gold_recs):
    tp = fp = fn = 0
    for p, g in zip(pred_recs, gold_recs):
        P, G = causal_pairs(p), causal_pairs(g)
        tp += len(P & G); fp += len(P - G); fn += len(G - P)
    return {"causal_pair_f1": _f1(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn}


def relation_scores(pred_labels, gold_labels):
    """같은 (문장, h, t) 쌍에 대한 NONE/FWD/BWD 비교."""
    labs = ["NONE", "FWD", "BWD"]
    per = {}
    for lab in labs:
        tp = sum(p == lab and g == lab for p, g in zip(pred_labels, gold_labels))
        fp = sum(p == lab and g != lab for p, g in zip(pred_labels, gold_labels))
        fn = sum(p != lab and g == lab for p, g in zip(pred_labels, gold_labels))
        per[lab] = _f1(tp, fp, fn)
    ctp = sum(p == g != "NONE" for p, g in zip(pred_labels, gold_labels))
    cfp = sum(p != "NONE" and p != g for p, g in zip(pred_labels, gold_labels))
    cfn = sum(g != "NONE" and p != g for p, g in zip(pred_labels, gold_labels))
    return {"macro_f1": sum(per.values()) / 3, "causal_f1": _f1(ctp, cfp, cfn), "per_class": per,
            "n_pairs": len(gold_labels), "n_causal": sum(g != "NONE" for g in gold_labels)}


def _by_split(gold, fn):
    """전체 / test / holdout 으로 나눠 같은 함수를 적용."""
    out = {"all": fn(gold)}
    for sp in ("test", "holdout"):
        sub = [g for g in gold if g.get("split") == sp]
        if sub:
            out[sp] = fn(sub)
    for sp in ("dev", "test"):
        sub = [g for g in gold if part(g) == sp]
        if sub:
            out["g" + sp] = fn(sub)
    return out


# ---------------------------------------------------------------- 사전 규칙(silver)
def eval_silver(gold):
    preds = [label_sentence(g["text"]) for g in gold]
    idx = {id(g): p for g, p in zip(gold, preds)}

    def m1(sub):
        return mention_scores([idx[id(g)]["mentions"] for g in sub], [g["mentions"] for g in sub])

    def m2(sub):
        return modality_scores([idx[id(g)]["modality"] for g in sub], [g["modality"] for g in sub])

    def pipe(sub):
        return pair_scores([idx[id(g)] for g in sub], sub)

    def reg(sub):
        return region_scores([idx[id(g)]["mentions"] for g in sub], [g["mentions"] for g in sub])

    return {"m1": _by_split(gold, m1), "m2": _by_split(gold, m2), "pipeline": _by_split(gold, pipe),
            "region": _by_split(gold, reg)}


# ---------------------------------------------------------------- 학습 모델
def _bare_pipeline():
    from .infer import Pipeline
    p = Pipeline.__new__(Pipeline)
    p.m1 = p.m2 = p.m3 = None
    return p


def eval_run(run_dir, gold):
    from .train import load_model
    cfg = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    task = cfg["task"]
    texts = [g["text"] for g in gold]
    p = _bare_pipeline()
    if task == "m1":
        p.m1, p.t1, p.c1 = load_model(run_dir)
        preds = []
        for i in range(0, len(texts), 64):
            preds += p.mentions(texts[i:i + 64])
        idx = {id(g): m for g, m in zip(gold, preds)}
        res = _by_split(gold, lambda sub: mention_scores([idx[id(g)] for g in sub], [g["mentions"] for g in sub]))
        reg = _by_split(gold, lambda sub: region_scores([idx[id(g)] for g in sub], [g["mentions"] for g in sub]))
        for k in res:
            res[k]["region_acc"] = reg[k]["accuracy"]
        return res
    if task == "m2":
        p.m2, p.t2, p.c2 = load_model(run_dir)
        preds = []
        for i in range(0, len(texts), 64):
            preds += p.modality(texts[i:i + 64])
        idx = {id(g): m for g, m in zip(gold, preds)}
        return _by_split(gold, lambda sub: modality_scores([idx[id(g)] for g in sub], [g["modality"] for g in sub]))
    # m3: 사람 정답 언급을 그대로 넣는다
    p.m3, p.t3, p.c3 = load_model(run_dir)
    out = p._relations_batch(texts, [g["mentions"] for g in gold])
    pl, gl, sp, gp = [], [], [], []
    for g, rels in zip(gold, out):
        pm = {(r["h"], r["t"]): r["label"] for r in rels}
        for r in g["relations"]:
            # 모델 입력 길이를 넘어 예측이 없는 쌍은 NONE으로 본다
            pl.append(pm.get((r["h"], r["t"]), "NONE")); gl.append(r["label"]); sp.append(g.get("split"))
            gp.append("g" + part(g))
    res = {"all": relation_scores(pl, gl)}
    for s, col in (("test", sp), ("holdout", sp), ("gdev", gp), ("gtest", gp)):
        k = [i for i, x in enumerate(col) if x == s]
        if k:
            res[s] = relation_scores([pl[i] for i in k], [gl[i] for i in k])
    return res


def eval_pipeline(m1_dir, m3_dir, gold):
    """M1이 찾은 언급 위에 M3를 돌린 전체 파이프라인의 원인 쌍 F1."""
    from .infer import Pipeline
    p = Pipeline(m1_dir, None, m3_dir)
    texts = [g["text"] for g in gold]
    recs = []
    for i in range(0, len(texts), 64):
        recs += p.batch(texts[i:i + 64])
    idx = {id(g): r for g, r in zip(gold, recs)}
    return _by_split(gold, lambda sub: pair_scores([idx[id(g)] for g in sub], sub))


# ---------------------------------------------------------------- 부트스트랩 신뢰구간
def _predict_m1(run_dir, texts):
    p = _bare_pipeline()
    from .train import load_model
    p.m1, p.t1, p.c1 = load_model(run_dir)
    out = []
    for i in range(0, len(texts), 64):
        out += p.mentions(texts[i:i + 64])
    return out


def _predict_m2(run_dir, texts):
    p = _bare_pipeline()
    from .train import load_model
    p.m2, p.t2, p.c2 = load_model(run_dir)
    out = []
    for i in range(0, len(texts), 64):
        out += p.modality(texts[i:i + 64])
    return out


def bootstrap(gold, b_m1, b_m2, pipe_runs, n_boot=1000, seed=0):
    """문장을 복원 추출해 '최고 모델 − 사전 규칙' 차이의 95% 구간을 낸다.

    같은 표본(재추출한 문장 묶음)에서 두 방법을 함께 채점하므로 짝지은(paired) 부트스트랩이다.
    p_le0 = 재추출 중 차이가 0 이하였던 비율 (모델이 사전보다 낫다는 주장에 대한 한쪽 검정 p값처럼 읽는다)."""
    import random
    from .infer import Pipeline
    texts = [g["text"] for g in gold]
    sil = [label_sentence(t) for t in texts]
    m1p = _predict_m1(ROOT / b_m1, texts)
    m2p = _predict_m2(ROOT / b_m2, texts)
    pipe = Pipeline(ROOT / pipe_runs[0], None, ROOT / pipe_runs[1])
    pp = []
    for i in range(0, len(texts), 64):
        pp += pipe.batch(texts[i:i + 64])

    c_sil = [_m1_counts(s["mentions"], g["mentions"]) for s, g in zip(sil, gold)]
    c_mod = [_m1_counts(m, g["mentions"]) for m, g in zip(m1p, gold)]
    pc_sil = [_pair_counts(s, g) for s, g in zip(sil, gold)]
    pc_mod = [_pair_counts(p, g) for p, g in zip(pp, gold)]
    gm = [g["modality"] for g in gold]
    sm = [s["modality"] for s in sil]

    def sum_f1(rows, idx, key=None):
        tp = fp = fn = 0
        for i in idx:
            a = rows[i][key] if key else rows[i]
            tp += a[0]; fp += a[1]; fn += a[2]
        return _f1(tp, fp, fn)

    metrics = {
        "m1_strict": lambda idx: (sum_f1(c_mod, idx, "strict"), sum_f1(c_sil, idx, "strict")),
        "m1_lenient": lambda idx: (sum_f1(c_mod, idx, "lenient"), sum_f1(c_sil, idx, "lenient")),
        "m1_var": lambda idx: (sum_f1(c_mod, idx, "var"), sum_f1(c_sil, idx, "var")),
        "m2_macro": lambda idx: (modality_scores([m2p[i] for i in idx], [gm[i] for i in idx])["macro_f1"],
                                 modality_scores([sm[i] for i in idx], [gm[i] for i in idx])["macro_f1"]),
        "m2_acc": lambda idx: (sum(m2p[i] == gm[i] for i in idx) / len(idx),
                               sum(sm[i] == gm[i] for i in idx) / len(idx)),
        "pair": lambda idx: (sum_f1(pc_mod, idx), sum_f1(pc_sil, idx)),
    }
    rng = random.Random(seed)
    out = {"runs": {"m1": b_m1, "m2": b_m2, "pipeline": pipe_runs}, "n_boot": n_boot}
    for sp in ("all", "test", "holdout", "gdev", "gtest"):
        base = [i for i, g in enumerate(gold) if sp == "all" or g.get("split") == sp
                or (sp[0] == "g" and "g" + part(g) == sp)]
        res = {}
        for name, fn in metrics.items():
            mod, sv = fn(base)
            diffs = []
            for _ in range(n_boot):
                idx = [base[rng.randrange(len(base))] for _ in base]
                a, b = fn(idx)
                diffs.append(a - b)
            diffs.sort()
            res[name] = {"model": mod, "silver": sv, "diff": mod - sv,
                         "lo": diffs[int(0.025 * n_boot)], "hi": diffs[int(0.975 * n_boot) - 1],
                         "p_le0": sum(d <= 0 for d in diffs) / n_boot}
        out[sp] = res
    return out


EXP_ROOTS = ("experiments", "experiments_v2", "experiments_ft")   # v1 약한 라벨 / v2 새 약한 라벨 / gold 미세조정


def all_runs():
    from .report import tuned_runs
    runs = []
    for root in EXP_ROOTS:
        runs += [d for d in sorted((ROOT / root).glob("m[123]_*")) if (d / "metrics.json").exists()
                 and "_speed" not in d.name]
    return runs + [d for d in tuned_runs() if d not in runs]


def main(force=False):
    import torch
    torch.set_num_threads(1)
    gold = load_gold()
    if not gold:
        print("data/gold/gold.jsonl 이 없습니다"); return {}
    ART.mkdir(exist_ok=True)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() and not force else {}
    sig = f"{len(gold)}:{(ROOT / 'data' / 'gold' / 'gold.jsonl').stat().st_mtime_ns}"
    if cache.get("_sig") != sig:
        cache = {"_sig": sig}
    if "silver" not in cache:
        cache["silver"] = eval_silver(gold)
    runs = cache.setdefault("runs", {})
    for d in all_runs():
        key = str(d.relative_to(ROOT)).replace("\\", "/")
        if key in runs:
            continue
        print(f"[gold] {key}", flush=True)
        runs[key] = eval_run(d, gold)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    # 전체 파이프라인: gold 점수가 가장 높은 M1, M3
    def best(task, metric):
        # gold dev 점수로 고른다 (gold test는 최종 보고용)
        cand = [(v.get("gdev", v["all"])[metric], k) for k, v in runs.items() if Path(k).name.startswith(task + "_")]
        return max(cand)[1] if cand else None
    b1, b3 = best("m1", "strict_f1"), best("m3", "macro_f1")
    if b1 and b3 and cache.get("pipeline", {}).get("runs") != [b1, b3]:
        print(f"[gold] pipeline {b1} + {b3}", flush=True)
        cache["pipeline"] = {"runs": [b1, b3], "scores": eval_pipeline(ROOT / b1, ROOT / b3, gold)}
    b2 = best("m2", "macro_f1")
    bs_key = [b1, b2] + (cache.get("pipeline", {}).get("runs") or [])
    if b1 and b2 and "pipeline" in cache and cache.get("bootstrap", {}).get("_key") != bs_key:
        print("[gold] bootstrap 1000회", flush=True)
        cache["bootstrap"] = bootstrap(gold, b1, b2, cache["pipeline"]["runs"])
        cache["bootstrap"]["_key"] = bs_key
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    c = main(ap.parse_args().force)
    s = c.get("silver")
    if s:
        print("silver  M1 strict {:.3f} var {:.3f} | M2 macro {:.3f} acc {:.3f} | pair {:.3f}".format(
            s["m1"]["all"]["strict_f1"], s["m1"]["all"]["var_f1"], s["m2"]["all"]["macro_f1"],
            s["m2"]["all"]["accuracy"], s["pipeline"]["all"]["causal_pair_f1"]))
    for k, v in c.get("runs", {}).items():
        a = v["all"]
        print(f"{k:55s} " + " ".join(f"{m}={a[m]:.3f}" for m in a if isinstance(a[m], float)))
    if "pipeline" in c:
        print("pipeline", c["pipeline"]["runs"], f"{c['pipeline']['scores']['all']['causal_pair_f1']:.3f}")
