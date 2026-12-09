"""v3 평가셋(G-test·G-time·G-dev·B)으로 모델과 사전 규칙(v1·v2 판, v3 판)을 채점한다.

    python -m macropath.gold_v3_eval                    # 모든 실험 폴더 -> artifacts/gold_v3_eval.json
    python -m macropath.gold_v3_eval --roots experiments_v2s experiments_v3

- 정답: data/gold_v3/labels_{대기열}.jsonl 을 schema_v3.to_legacy 로 v1·v2 형식(변수·방향·지역·FWD/BWD)으로 바꿔 쓴다.
  그래서 v1·v2·v3 모델과 사전 규칙을 같은 기준으로 잰다. 채점 함수는 gold_eval 것을 그대로 쓴다.
- 오염 표시: 실험의 학습 데이터 폴더에 봉인 문서가 들어 있으면(v1·v2는 봉인 전에 만든 데이터) contaminated=True.
  이런 실험의 G-test·G-time·G-dev 점수는 학습 때 본 문서라 부풀려져 있으니 비교에서 따로 본다.
- 지표: M1 strict/var/lenient F1, M2 macro-F1, M3 (정답 언급 위) macro-F1·원인 F1, 전체 파이프라인 원인 쌍 F1.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from .data import ROOT, read_jsonl, resolve_dir
from .gold_eval import eval_pipeline, eval_run, mention_scores, modality_scores, pair_scores
from .schema_v3 import to_legacy

GOLD_V3 = ROOT / "data" / "gold_v3"
QUEUES = ["G-test", "G-time", "G-dev", "B", "OOD-src", "OOD-src-time", "OOD-news", "OOD-news-causal"]  # 라벨 파일이 없는 대기열은 건너뜀
ROOTS = ["experiments", "experiments_v2", "experiments_v2s", "experiments_v3", "experiments_v3r", "experiments_v3ft",
         "experiments_v3r_pub", "experiments_v3r_news", "experiments_v3r_all"]
OUT = ROOT / "artifacts" / "gold_v3_eval.json"
METRIC = {"m1": "strict_f1", "m2": "macro_f1", "m3": "macro_f1"}


def load_gold(queue: str) -> list[dict]:
    """v3 라벨 -> 채점용 레코드 (to_legacy + 문장·문서 정보)."""
    p = GOLD_V3 / f"labels_{queue}.jsonl"
    if not p.exists():
        return []
    out = []
    for r in read_jsonl(p):
        g = to_legacy(r)
        g.update({"qid": r["qid"], "doc_id": r["doc_id"], "text": r["text"], "queue": queue})
        out.append(g)
    return out


def run_dirs(roots=ROOTS) -> list[Path]:
    """metrics.json이 있는 실험 폴더. 같은 설정의 '_gpu_full'이 있으면 태그 없는 중복 실행은 뺀다(report.py와 같음)."""
    from .report import is_duplicate
    out = []
    for r in roots:
        d = ROOT / r
        if d.exists():
            out += [x for x in sorted(d.iterdir()) if (x / "metrics.json").exists() and not is_duplicate(x)]
    return out


def contaminated(run_dir: Path) -> bool:
    """학습 데이터에 봉인 문서가 있었는가. config에 data_dir가 없으면 기본 폴더(data/processed) = 봉인 전 데이터."""
    from .sealed import sealed_doc_ids
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    d = resolve_dir(cfg.get("data_dir"))
    sealed = sealed_doc_ids()
    for name in ("train", "val"):
        p = d / f"{name}.jsonl"
        if p.exists() and any(r["doc_id"] in sealed for r in read_jsonl(p)):
            return True
    return False


def eval_silver(gold: list[dict], module: str = "silver") -> dict:
    import importlib
    label_sentence = importlib.import_module(f"macropath.{module}").label_sentence
    preds = [label_sentence(g["text"]) for g in gold]
    return {"m1": mention_scores([p["mentions"] for p in preds], [g["mentions"] for g in gold]),
            "m2": modality_scores([p["modality"] for p in preds], [g["modality"] for g in gold]),
            "pipeline": pair_scores(preds, gold)}


def evaluate(roots=ROOTS, queues=QUEUES) -> dict:
    golds = {q: load_gold(q) for q in queues}
    golds = {q: g for q, g in golds.items() if g}
    res = {"queues": {q: len(g) for q, g in golds.items()}, "silver": {}, "silver_v3": {}, "silver_v31": {}, "runs": {}, "pipeline": {}}
    for q, g in golds.items():
        res["silver"][q] = eval_silver(g)
        res["silver_v3"][q] = eval_silver(g, "silver_v3")
        res["silver_v31"][q] = eval_silver(g, "silver_v31")
    dirs = run_dirs(roots)
    for d in dirs:
        key = d.relative_to(ROOT).as_posix()
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        entry = {"task": cfg["task"], "encoder": cfg["encoder"], "tokenizer": cfg["tokenizer"], "seed": cfg["seed"],
                 "data_dir": cfg.get("data_dir") or "data/processed", "contaminated": contaminated(d)}
        for q, g in golds.items():
            entry[q] = eval_run(d, g)["all"]
        res["runs"][key] = entry
        print(f"[채점] {key}" + (" (봉인 문서 학습함)" if entry["contaminated"] else ""))
    # 전체 파이프라인: 실험 폴더·시드마다 M1 + M3 짝
    by = defaultdict(dict)
    for d in dirs:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        if cfg["task"] in ("m1", "m3"):
            by[(d.parent.name, cfg["seed"])][cfg["task"]] = d
    for (root, seed), m in sorted(by.items()):
        if "m1" in m and "m3" in m:
            key = f"{root}/s{seed}"
            res["pipeline"][key] = {q: eval_pipeline(m["m1"], m["m3"], g)["all"] for q, g in golds.items()}
            print(f"[파이프라인] {key}")
    return res


def table(res: dict) -> list[str]:
    """실험 폴더 × 과제 × 평가셋 평균±표준편차 (시드 평균)."""
    lines = []
    qs = list(res["queues"])
    lines.append("과제 | 실험 폴더 | 봉인 문서 학습 | " + " | ".join(f"{q} (n={res['queues'][q]})" for q in qs))
    groups = defaultdict(list)
    for k, v in res["runs"].items():
        groups[(v["task"], k.split("/")[0], f"{v['encoder']}_{v['tokenizer']}", v["contaminated"])].append(v)
    for (task, root, cfgname, cont), vs in sorted(groups.items()):
        cells = []
        for q in qs:
            xs = [v[q][METRIC[task]] for v in vs if q in v]
            cells.append(f"{st.mean(xs):.3f}±{st.pstdev(xs):.3f}" if xs else "-")
        lines.append(f"{task} {METRIC[task]} | {root}/{cfgname} (n={len(vs)}) | {'예' if cont else '아니오'} | "
                     + " | ".join(cells))
    for key, name in (("silver", "사전 규칙 v1·v2"), ("silver_v3", "사전 규칙 v3"), ("silver_v31", "사전 규칙 v3.1")):
        s = res.get(key)
        if s:
            lines.append(f"{name} | M1 strict / M2 macro / 원인쌍 | - | " + " | ".join(
                f"{s[q]['m1']['strict_f1']:.3f} / {s[q]['m2']['macro_f1']:.3f} / {s[q]['pipeline']['causal_pair_f1']:.3f}"
                for q in qs))
    pg = defaultdict(list)
    for k, v in res["pipeline"].items():
        pg[k.split("/")[0]].append(v)
    for root, vs in sorted(pg.items()):
        lines.append(f"파이프라인 원인쌍 F1 | {root} (n={len(vs)}) | - | " + " | ".join(
            f"{st.mean([v[q]['causal_pair_f1'] for v in vs]):.3f}" for q in qs))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=ROOTS)
    ap.add_argument("--queues", nargs="*", default=QUEUES)
    a = ap.parse_args()
    res = evaluate(a.roots, a.queues)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(table(res)))
    print("저장:", OUT)


if __name__ == "__main__":
    main()
