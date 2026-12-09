"""산출물 만들기: 인과 그래프(약한 라벨 / 모델), 교과서 비교, 조건문 색인, 시나리오 예시.

python -m macropath.build                 # 약한 라벨 그래프만
python -m macropath.build --model auto    # experiments/ 에서 최고 M1·M2·M3를 골라 모델 그래프도
"""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
from pathlib import Path

from .data import PROC, ROOT, read_jsonl
from .graph import build_graph, compare_with_textbook, novel_edges, save_graph
from .scenario import CausalGraph, build_condition_index, generate
from .silver import causal_edges

ART = ROOT / "artifacts"
EXAMPLES = ["물가가 오를 것 같다", "물가가 예상보다 크게 오르면", "환율이 급등하면", "미국 금리가 계속 오르면",
            "유가가 떨어질 것 같아", "경기 침체가 오면", "집값이 오르면", "수출이 줄어들면"]


GOLD_SELECT = {"m1": "strict_f1", "m2": "macro_f1", "m3": "macro_f1"}


def best_run(task: str, metric: str) -> Path | None:
    """사람 정답 채점(artifacts/gold_eval.json)이 있으면 gold dev 점수로, 없으면 검증 점수로 고른다."""
    ge = ART / "gold_eval.json"
    if ge.exists():
        runs = json.loads(ge.read_text(encoding="utf-8")).get("runs", {})
        cand = [(v["gdev"][GOLD_SELECT[task]], k) for k, v in runs.items()
                if Path(k).name.startswith(task + "_") and "gdev" in v and (ROOT / k).exists()]
        if cand:
            return ROOT / max(cand)[1]
    best, best_v = None, -1
    for d in (ROOT / "experiments").glob(f"{task}_*"):
        mf = d / "metrics.json"
        if not mf.exists():
            continue
        m = json.loads(mf.read_text(encoding="utf-8"))
        v = m.get("val_best", -1)  # 검증 점수로 고른다 (test로 고르면 안 됨)
        if isinstance(v, (int, float)) and v > best_v:
            best, best_v = d, v
    return best


def _edges_of(rec):
    return causal_edges(rec)


def build_all(model: str | None = None, batch: int = 256):
    ART.mkdir(exist_ok=True)
    rows = read_jsonl(PROC / "corpus.jsonl")

    # 1) 약한 라벨 그래프
    g_silver = build_graph(rows, _edges_of)
    save_graph(g_silver, ART / "graph_silver.json")
    cmp_s = compare_with_textbook(g_silver)
    out = {"silver": {"comparison": cmp_s, "novel": novel_edges(g_silver)}}
    print(f"[silver] 간선 {len(g_silver['edges'])}개, 교과서 일치 "
          f"{sum(c['판정'] == '일치' for c in cmp_s)}/{len(cmp_s)}")

    # 2) 모델 그래프: 사전 없이 모델만으로 전체 의사록을 다시 읽는다
    g_model = None
    if model:
        from .infer import Pipeline
        m1 = best_run("m1", "micro_f1") if model == "auto" else Path(model)
        m2, m3 = best_run("m2", "macro_f1"), best_run("m3", "macro_f1")
        print(f"[model] M1={m1} M2={m2} M3={m3}")
        pipe = Pipeline(m1, m2, m3)
        pred_rows = []
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            for r, p in zip(chunk, pipe.batch([r["text"] for r in chunk])):
                pred_rows.append({k: r[k] for k in ("sid", "doc_id", "meeting_date", "release_date", "year", "text")}
                                 | {"mentions": p["mentions"], "modality": p["modality"], "relations": p["relations"]})
            if i % (batch * 40) == 0:
                print(f"  {i:,}/{len(rows):,}")
        g_model = build_graph(pred_rows, _edges_of)
        save_graph(g_model, ART / "graph_model.json")
        cmp_m = compare_with_textbook(g_model)
        out["model"] = {"runs": {"m1": str(m1), "m2": str(m2), "m3": str(m3)}, "comparison": cmp_m,
                        "novel": novel_edges(g_model)}
        print(f"[model] 간선 {len(g_model['edges'])}개, 교과서 일치 "
              f"{sum(c['판정'] == '일치' for c in cmp_m)}/{len(cmp_m)}")
        rows_for_cond = pred_rows
    else:
        rows_for_cond = rows
    (ART / "textbook_comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 3) 조건문 색인 (한국은행이 직접 쓴 '~할 경우' 시나리오) — 약한 라벨 기준
    cond = build_condition_index(rows)
    (ART / "conditions.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in cond.items()},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")

    # 4) 시나리오 예시
    graph = CausalGraph((g_model or g_silver)["edges"])
    examples = [generate(q, graph, cond) for q in EXAMPLES]
    (ART / "scenario_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[done] -> {ART}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="'auto' 또는 M1 실험 폴더")
    a = p.parse_args()
    build_all(a.model)
