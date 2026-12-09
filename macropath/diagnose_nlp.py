"""NLP 진단 (v3 기준, 기존 모델·규칙은 바꾸지 않는다).

1. 대조 진단셋(data/diagnostic/contrast_v1.jsonl): 뜻이 다른데 겉모양이 비슷한 문장 짝 25쌍.
   - A 상승세 둔화(변화율↓) ↔ 수준 하락,  B 하락폭 축소 ↔ 상승,  C 기대·전망 ↔ 실현,
     D 조건 ↔ 실현,  E 부정 ↔ 실현,  F 우려 ↔ 실현,  G 상승 압력 ↔ 실제 상승
   - 라벨은 docs/labeling_guide_v3.md 기준. 짝의 두 문장은 측면·사실성·유형 중 하나 이상이 다르다.
   - 확인하는 것: (1) 채점·학습에 쓰는 기존 형식(schema_v3.to_legacy)으로 옮기면 두 문장이 같은 라벨이 되는가
                 (2) 규칙 v1·v3, v3r 모델이 두 문장에 다른 출력을 내는가
2. 정답 라벨의 정보 손실: 지침대로 붙인 라벨 중 to_legacy가 버리는 정보(측면·언급별 사실성·변수 외 유형)가 얼마나 되는가.

    python -m macropath.diagnose_nlp                       # 둘 다, 모델 seed 42·43·44
    python -m macropath.diagnose_nlp --seeds 42 --label_sets pilot G-dev train1
결과: artifacts/diag/contrast_v1.json, artifacts/diag/report.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRAST = ROOT / "data" / "diagnostic" / "contrast_v1.jsonl"
OUT = ROOT / "artifacts" / "diag"


def _read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def legacy_var(concept: str, surface: str) -> str | None:
    """개념 -> 기존 변수 이름 (to_legacy와 같은 규칙, 국내 기준)."""
    if concept == "원자재가격":
        return "유가" if "유가" in surface else None
    names = {"물가", "기준금리", "시장금리", "환율", "경기", "수요", "소비", "투자", "수출", "고용", "임금", "주가",
             "주택가격", "가계부채", "자본유출입"}
    return concept if concept in names else None


def _v3_record(r: dict) -> dict:
    """대조 문장 하나 -> v3 라벨 레코드 (대상 언급 + 관계가 있으면 결과 쪽 언급)."""
    from .schema_v3 import to_legacy  # noqa: F401  (형식 확인용)
    t = r["text"]
    s = t.find(r["target"])
    ms = [{"s": s, "e": s + len(r["target"]), "surface": r["target"], "type": r["type"], "concept": r["concept"],
           "country": "국내", "aspect": r["aspect"], "direction": r["dir"], "factuality": r["fact"]}]
    rels = []
    if r.get("relation"):
        eff = "물가" if r["relation"]["effect"] == "물가" else r["relation"]["effect"]
        es = t.find(eff, s + len(r["target"]))
        ms.append({"s": es, "e": es + len(eff), "surface": eff, "type": "변수",
                   "concept": "가계부채" if eff == "가계부채" else "물가", "country": "국내",
                   "aspect": "수준", "direction": "상승", "factuality": r["fact"]})
        rels.append({"cause": 0, "effect": 1, "type": r["relation"]["type"]})
    return {"text": t, "mentions": ms, "relations": rels, "modality": r["modality"]}


def _pick(ms: list[dict], var: str, s: int, e: int):
    """출력 언급 중 대상 변수와 같은 것 (대상 구간과 겹치는 것을 먼저)."""
    cand = [m for m in ms if m.get("var") == var]
    if not cand:
        return None
    over = [m for m in cand if m["s"] < e and s < m["e"]]
    return (over or cand)[0]


def _signature(out: dict, r: dict, var: str):
    t = r["text"]
    s = t.find(r["target"])
    m = _pick(out["mentions"], var, s, s + len(r["target"])) if var else None
    sig = {"found": m is not None, "dir": m.get("dir") if m else None, "modality": out.get("modality")}
    if r.get("relation") and m is not None:
        eff = [x for x in out["mentions"] if x.get("var") == ("가계부채" if r["relation"]["effect"] == "가계부채" else "물가")]
        lab = "없음"
        if eff:
            i, j = out["mentions"].index(m), out["mentions"].index(eff[0])
            for rel in out.get("relations", []):
                if {rel["h"], rel["t"]} == {i, j}:
                    lab = rel["label"]
        sig["relation"] = lab
    return sig


def systems(seeds):
    """이름 -> 문장 목록을 받아 출력 목록을 내는 함수."""
    from . import silver, silver_v3
    sy = {"규칙 v1": lambda ts: [silver.label_sentence(t) for t in ts],
          "규칙 v3": lambda ts: [silver_v3.label_sentence(t) for t in ts]}
    from .infer import Pipeline
    for sd in seeds:
        d = ROOT / "experiments_v3r"
        dirs = [d / f"m1_bilstm_char_s{sd}_gpu_full", d / f"m2_bilstm_bpe_s{sd}_gpu_full", d / f"m3_bilstm_char_s{sd}_gpu_full"]
        if all((x / "best.pt").exists() for x in dirs):
            p = Pipeline(*dirs)
            sy[f"모델 v3r s{sd}"] = p.batch
    return sy


def contrast(seeds=(42, 43, 44)) -> dict:
    from .schema_v3 import to_legacy
    rows = _read(CONTRAST)
    texts = [r["text"] for r in rows]
    res = {"rows": [], "pairs": []}
    # 1) 기존 형식으로 옮긴 정답
    for r in rows:
        g = to_legacy(_v3_record(r))
        var = legacy_var(r["concept"], r["target"]) if r["type"] == "변수" else None
        tgt = next((m for m in g["mentions"] if m["surface"] == r["target"]), None)
        sig = {"found": tgt is not None, "dir": tgt["dir"] if tgt else None, "modality": g["modality"]}
        if r.get("relation"):
            sig["relation"] = (g["relations"][0]["label"] if g["relations"] else "없음") if tgt else "없음"
        r = dict(r, legacy_var=var or legacy_var(r["concept"], r["target"]), out={"기존 형식 정답": sig})
        res["rows"].append(r)
    # 2) 규칙·모델 출력
    for name, fn in systems(seeds).items():
        outs = fn(texts)
        for r, o in zip(res["rows"], outs):
            r["out"][name] = _signature(o, r, r["legacy_var"])
    # 3) 짝마다: 두 문장의 출력이 다른가
    by = defaultdict(list)
    for r in res["rows"]:
        by[r["pair"]].append(r)
    names = list(res["rows"][0]["out"])
    for pid, (a, b) in by.items():
        diff_fields = [k for k in ("type", "aspect", "dir", "fact", "modality") if a[k] != b[k]]
        if a.get("relation"):
            diff_fields.append("relation")
        res["pairs"].append({"pair": pid, "cat": a["cat"], "a": a["text"], "b": b["text"], "gold_diff": diff_fields,
                             "distinguished": {n: a["out"][n] != b["out"][n] for n in names},
                             "a_out": {n: a["out"][n] for n in names}, "b_out": {n: b["out"][n] for n in names}})
    summ = defaultdict(lambda: Counter())
    for p in res["pairs"]:
        for n, ok in p["distinguished"].items():
            summ[p["cat"]][n] += ok
            summ["전체"][n] += ok
    n_by = Counter(p["cat"] for p in res["pairs"])
    n_by["전체"] = len(res["pairs"])
    res["summary"] = {c: {n: f"{summ[c][n]}/{n_by[c]}" for n in names} for c in list(n_by)}
    # 문장 단위: 기존 형식 정답과 같은 출력을 냈나 (변수 찾음·방향·문장 유형, 관계가 있으면 관계까지)
    ref = "기존 형식 정답"
    res["sentence_acc"] = {n: f"{sum(r['out'][n] == r['out'][ref] for r in res['rows'])}/{len(res['rows'])}"
                           for n in names if n != ref}
    # 짝을 '제대로' 구분: 두 문장 모두 기존 형식 정답과 같고, 그 정답이 서로 다를 때
    res["pair_correct"] = {n: f"{sum(all(r['out'][n] == r['out'][ref] for r in by[p['pair']]) and p['distinguished'][ref] for p in res['pairs'])}/{len(res['pairs'])}"
                           for n in names if n != ref}
    res["systems"] = names
    return res


# ---------------------------------------------------------------- 2. 정답 라벨의 정보 손실
def label_loss(label_sets=("pilot", "G-dev", "train1")) -> dict:
    from .schema_v3 import to_legacy
    rows = []
    for s in label_sets:
        p = ROOT / "data" / "gold_v3" / f"labels_{s}.jsonl"
        if p.exists():
            rows += _read(p)
    c = Counter()
    asp_dir, fact_dir = Counter(), Counter()
    mixed = 0
    for r in rows:
        kept = {(m["s"], m["e"]) for m in to_legacy(r)["mentions"]}
        facts = set()
        for m in r["mentions"]:
            c["언급"] += 1
            c[f"유형:{m.get('type')}"] += 1
            k = (m["s"], m["e"]) in kept
            c["남음" if k else "버려짐"] += 1
            d = m.get("direction")
            if m.get("type") == "변수" and d in ("상승", "하락", "유지"):
                asp_dir[(m.get("aspect"), d)] += 1
                fact_dir[m.get("factuality")] += 1
            if d in ("상승", "하락", "유지"):
                facts.add(m.get("factuality"))
                if k:
                    c["남은 방향 언급"] += 1
                    if m.get("aspect") != "수준":
                        c["남은 방향 언급 중 수준이 아님(측면 정보 사라짐)"] += 1
                    if m.get("factuality") != "실현":
                        c["남은 방향 언급 중 실현이 아님(사실성 정보 사라짐)"] += 1
                    if r.get("modality") == "FACT" and m.get("factuality") in ("전망", "조건", "불확실", "부정"):
                        c["문장 유형 FACT인데 언급은 실현이 아님"] += 1
        if len(facts) > 1:
            mixed += 1
    return {"label_sets": list(label_sets), "sentences": len(rows), "counts": dict(c), "mixed_fact_sentences": mixed,
            "aspect_x_dir": {f"{a}·{d}": n for (a, d), n in asp_dir.most_common()},
            "factuality_of_directed_vars": dict(fact_dir)}


def report(con: dict, loss: dict) -> str:
    L = ["# NLP 진단 결과", "", "## 1. 대조 진단셋 (25쌍): 짝의 두 문장을 다르게 출력했는가", ""]
    names = con["systems"]
    L.append("| 범주 | " + " | ".join(names) + " |")
    L.append("|---" * (len(names) + 1) + "|")
    for cat, v in con["summary"].items():
        L.append(f"| {cat} | " + " | ".join(v[n] for n in names) + " |")
    L += ["", "| 지표 | " + " | ".join(n for n in names if n != "기존 형식 정답") + " |",
          "|---" * len(names) + "|",
          "| 문장 단위: 기존 형식 정답과 같은 출력 | " + " | ".join(con["sentence_acc"][n] for n in names if n != "기존 형식 정답") + " |",
          "| 짝을 제대로 구분 (두 문장 모두 정답과 같음) | " + " | ".join(con["pair_correct"][n] for n in names if n != "기존 형식 정답") + " |"]
    L += ["", "'기존 형식 정답'은 지침대로 붙인 정답을 학습·채점 형식(to_legacy)으로 옮긴 것이다. "
          "여기서 같게 나오는 짝은 모델이 아무리 잘 배워도 구분할 수 없다.", "", "### 짝별 출력", ""]
    for p in con["pairs"]:
        L.append(f"**{p['pair']} ({p['cat']})** 정답에서 다른 필드: {', '.join(p['gold_diff'])}")
        L.append(f"- a: {p['a']}")
        L.append(f"- b: {p['b']}")
        for n in names:
            fa, fb = p["a_out"][n], p["b_out"][n]
            f = lambda s: ("없음" if not s["found"] else f"{s['dir'] or '-'}") + f"/{s['modality']}" + (f"/관계 {s['relation']}" if "relation" in s else "")
            L.append(f"  - {n}: a={f(fa)} · b={f(fb)} → {'구분' if p['distinguished'][n] else '**같음**'}")
        L.append("")
    L += ["## 2. 정답 라벨의 정보 손실 (" + ", ".join(loss["label_sets"]) + f", {loss['sentences']}문장)", ""]
    for k, v in loss["counts"].items():
        L.append(f"- {k}: {v}")
    L.append(f"- 사실성이 섞인 문장: {loss['mixed_fact_sentences']}")
    L += ["", "변수 언급의 측면·방향 (방향 있는 것만):", ""]
    for k, v in loss["aspect_x_dir"].items():
        L.append(f"- {k}: {v}")
    L += ["", "방향 있는 변수 언급의 사실성: " + ", ".join(f"{k} {v}" for k, v in loss["factuality_of_directed_vars"].items())]
    return "\n".join(L) + "\n"


def main(seeds=(42, 43, 44), label_sets=("pilot", "G-dev", "train1")):
    OUT.mkdir(parents=True, exist_ok=True)
    con = contrast(seeds)
    loss = label_loss(label_sets)
    (OUT / "contrast_v1.json").write_text(json.dumps({"contrast": con, "label_loss": loss}, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    md = report(con, loss)
    (OUT / "report.md").write_text(md, encoding="utf-8")
    print(md)
    return con, loss


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44])
    ap.add_argument("--label_sets", nargs="*", default=["pilot", "G-dev", "train1"])
    a = ap.parse_args()
    main(a.seeds, a.label_sets)
