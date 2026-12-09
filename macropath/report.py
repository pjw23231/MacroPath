"""실험 결과표 만들기 -> artifacts/report.md, artifacts/results.csv

python -m macropath.report
 - experiments/·experiments_v2/ 의 metrics.json 을 모아 약한 라벨 판별로 과제·인코더·토크나이저별로 정리 (시드가 여러 개면 평균±표준편차)
 - data/gold/gold.jsonl 이 있으면 '사전 규칙(약한 라벨) 자체'의 정확도도 사람 정답으로 잰다
   → 모델이 약한 라벨을 넘어서는지(RQ3) 비교하는 기준선
"""
from __future__ import annotations

import json
import statistics as stt
from collections import defaultdict

from .data import ROOT
from .gold import load_gold
from .silver import label_sentence
from .tasks import MODALITIES, REL_LABELS

ART = ROOT / "artifacts"
METRIC = {"m1": "micro_f1", "m2": "macro_f1", "m3": "macro_f1"}
HOLD_SHOW = ["인플레이션", "국고채 금리", "설비투자", "집값", "코스피", "취업자수", "원자재 가격"]
TASK_KO = {"m1": "M1 변수·방향 태깅", "m2": "M2 문장 유형", "m3": "M3 인과 관계"}


def _fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{stt.mean(vals):.3f}±{stt.stdev(vals):.3f}"


TUNED = "transformer (튜닝)"


def tuned_runs():
    """experiments_ablation/v35_final_summary.json 에 적힌 최종 튜닝 Transformer 실험 폴더들 (과제별 시드 3개)."""
    f = ROOT / "experiments_ablation" / "v35_final_summary.json"
    if not f.exists():
        return []
    s = json.loads(f.read_text(encoding="utf-8"))
    out = []
    for task in s:
        for r in s[task].get("runs", []):
            d = ROOT / r["path"].replace("\\", "/")
            if (d / "metrics.json").exists():
                out.append(d)
    return out


GOLD_METRIC = {"m1": "strict_f1", "m2": "macro_f1", "m3": "macro_f1"}


# (실험 폴더, 학습에 쓴 약한 라벨 판). 기존 결과는 지우지 않고 판을 나란히 보인다.
EXP_SETS = [("experiments", "silver v1"), ("experiments_v2", "silver v2")]


def is_duplicate(d):
    """태그 없는 초기 실행(예: m1_bilstm_char_s42)이 같은 seed의 _gpu_full 실행과 겹치면 중복으로 본다.

    같은 seed로 다시 돌린 결과라 점수가 같으므로 둘 다 세면 그 seed만 두 번 들어가 표준편차가 작아진다.
    폴더는 지우지 않고 표에서만 뺀다.
    """
    import re
    return bool(re.search(r"_s\d+$", d.name)) and (d.parent / f"{d.name}_gpu_full" / "metrics.json").exists()


def collect(gold_runs=None):
    gold_runs = gold_runs or {}
    groups = defaultdict(lambda: defaultdict(list))
    files = [(mf, False, ver) for root, ver in EXP_SETS for mf in sorted((ROOT / root).glob("*/metrics.json"))]
    files += [(d / "metrics.json", True, "silver v1") for d in tuned_runs()]
    for mf, tuned, ver in files:
        m = json.loads(mf.read_text(encoding="utf-8"))
        if "_speed" in mf.parent.name or is_duplicate(mf.parent):
            continue
        key = (m["task"], ver, TUNED if tuned else m["encoder"], m["tokenizer"])
        k = METRIC[m["task"]]
        g = groups[key]
        g["val"].append(m.get("val_best"))
        g["test"].append(m["test_silver"].get(k))
        g["holdout"].append(m.get("test_holdout", {}).get("micro_f1"))
        gk = str(mf.parent.relative_to(ROOT)).replace("\\", "/")
        gr = gold_runs.get(gk, {})
        g["gdev"].append(gr.get("gdev", {}).get(GOLD_METRIC[m["task"]]))
        g["gtest"].append(gr.get("gtest", {}).get(GOLD_METRIC[m["task"]]))
        g["params"].append(m["params"])
        g["sec"].append(m["train_sec"])
        g["n"].append(m["train_items"])
        if m["task"] == "m3":
            g["causal"].append(m["test_silver"].get("causal_f1"))
    return groups


def silver_vs_gold():
    """사전 규칙 라벨러를 사람 정답으로 채점."""
    gold = load_gold()
    if not gold:
        return None
    tp = fp = fn = 0
    mod_ok = 0
    rel = defaultdict(lambda: [0, 0, 0])
    for g in gold:
        p = label_sentence(g["text"])
        P = {(m["s"], m["e"], m["var"], m.get("dir")) for m in p["mentions"]}
        G = {(m["s"], m["e"], m["var"], m.get("dir")) for m in g["mentions"]}
        tp += len(P & G); fp += len(P - G); fn += len(G - P)
        mod_ok += p["modality"] == g["modality"]
        # 관계는 (원인 변수, 결과 변수) 쌍 단위
        def pairs(rec):
            out = set()
            for r in rec["relations"]:
                if r["label"] == "NONE":
                    continue
                a, b = rec["mentions"][r["h"]], rec["mentions"][r["t"]]
                c, t = (a, b) if r["label"] == "FWD" else (b, a)
                out.add((c["var"], t["var"]))
            return out
        Pp, Gp = pairs(p), pairs(g)
        rel["c"][0] += len(Pp & Gp); rel["c"][1] += len(Pp - Gp); rel["c"][2] += len(Gp - Pp)
    f1 = lambda a, b, c: 2 * a / max(2 * a + b + c, 1)  # noqa: E731
    return {"n": len(gold), "mention_f1": f1(tp, fp, fn), "modality_acc": mod_ok / len(gold),
            "causal_pair_f1": f1(*rel["c"])}


def holdout_surface_recall(run_dir, limit=None):
    """RQ3의 핵심 지표: 학습 사전에서 뺀 표현('인플레이션', '집값', '코스피' …)을 모델이 올바른 변수로 잡은 비율.

    홀드아웃 문장은 학습에 전혀 쓰지 않았으므로, 모델은 이 표현을 문맥과 글자 조각만으로 추론해야 한다.
    """
    import torch
    from collections import Counter
    from .data import HOLDOUT_SURFACES, PROC, read_jsonl
    from .infer import Pipeline
    torch.set_num_threads(1)
    rows = read_jsonl(PROC / "holdout.jsonl", limit)
    pipe = Pipeline(run_dir)
    hit, tot = Counter(), Counter()
    for i in range(0, len(rows), 256):
        chunk = rows[i:i + 256]
        for r, pm in zip(chunk, pipe.mentions([x["text"] for x in chunk])):
            for m in r["mentions"]:
                surf = next((h for h in HOLDOUT_SURFACES if h in m["surface"] or m["surface"] in h), None)
                if not surf:
                    continue
                tot[surf] += 1
                hit[surf] += any(p["var"] == m["var"] and p["s"] < m["e"] and m["s"] < p["e"] for p in pm)
    return {k: (hit[k], tot[k]) for k in tot}, sum(hit.values()) / max(sum(tot.values()), 1)


def gold_section(ge):
    """사전 규칙 vs 모델 — 사람 정답 기준 비교표."""
    if not ge or "silver" not in ge:
        return []
    sv, runs = ge["silver"], ge.get("runs", {})

    def best(task, metric):
        # gold dev로 고르고, gold test는 보고만 한다
        c = [(v.get("gdev", v["all"])[metric], k) for k, v in runs.items() if k.split("/")[-1].startswith(task + "_")]
        return max(c) if c else (None, None)

    def cell(d, sp, m):
        v = d.get(sp, {}).get(m)
        return f"{v:.3f}" if isinstance(v, float) else "–"

    out = ["", "### 사람 정답 기준: 사전 규칙 vs 최고 모델", "",
           "| 과제 | 지표 | 모델 실험 (gold dev로 선택) | gold dev (사전/모델) | **gold test (사전/모델)** | holdout (사전/모델) |",
           "|---|---|---|---|---|---|"]
    for task, metric, name, sdict in (("m1", "strict_f1", "변수·방향 F1 (완전 일치)", sv["m1"]),
                                      ("m1", "var_f1", "변수 F1 (방향 제외)", sv["m1"]),
                                      ("m1", "lenient_f1", "변수·방향 F1 (구간 겹침 허용)", sv["m1"]),
                                      ("m2", "macro_f1", "문장 유형 macro-F1", sv["m2"]),
                                      ("m2", "accuracy", "문장 유형 정확도", sv["m2"])):
        v, k = best(task, metric)
        if k is None:
            continue
        r = runs[k]
        out.append(f"| {TASK_KO[task]} | {name} | {k} | {cell(sdict, 'gdev', metric)} / {cell(r, 'gdev', metric)} | "
                   f"**{cell(sdict, 'gtest', metric)} / {cell(r, 'gtest', metric)}** | "
                   f"{cell(sdict, 'holdout', metric)} / {cell(r, 'holdout', metric)} |")
    v, k = best("m3", "macro_f1")
    if k:
        r = runs[k]
        g = r.get("gtest", r["all"])
        out.append(f"| {TASK_KO['m3']} | 정답 언급 위 관계 macro-F1 / 원인 F1 | {k} | – / {cell(r, 'gdev', 'macro_f1')} | "
                   f"**– / {g['macro_f1']:.3f} (원인 {g['causal_f1']:.3f})** | 쌍 {g['n_pairs']}개 중 원인 {g['n_causal']}개 |")
    if "pipeline" in ge:
        pp = ge["pipeline"]
        out.append(f"| 전체 파이프라인 | 원인 쌍 F1 (M1→M3) | {' + '.join(pp['runs'])} | "
                   f"{cell(sv['pipeline'], 'gdev', 'causal_pair_f1')} / {cell(pp['scores'], 'gdev', 'causal_pair_f1')} | "
                   f"**{cell(sv['pipeline'], 'gtest', 'causal_pair_f1')} / {cell(pp['scores'], 'gtest', 'causal_pair_f1')}** | "
                   f"{cell(sv['pipeline'], 'holdout', 'causal_pair_f1')} / {cell(pp['scores'], 'holdout', 'causal_pair_f1')} |")
    if "region" in sv:
        rg = sv["region"]
        out.append(f"| 국내/해외 (규칙) | 정확도 / 해외 F1 | 사전 규칙 | {rg['gdev']['accuracy']:.3f} / {rg['gdev']['foreign_f1']:.3f} | "
                   f"**{rg['gtest']['accuracy']:.3f} / {rg['gtest']['foreign_f1']:.3f}** | |")
    out += ["- gold는 문서 단위로 반씩 나눴다 (gold dev / gold test). 모델 선택은 gold dev로만 하고, gold test 점수는 최종 보고용이다.",
            "- 원인 쌍은 국내/해외를 구분한 노드 기준이다 (예: 해외 경기 → 수출).",
            "- 모델은 사전 규칙이 만든 약한 라벨로만 학습했다. 모델 점수가 사전 규칙보다 높으면 약한 라벨의 잡음을 넘어선 것이고, "
            "낮거나 비슷하면 약한 라벨을 흉내 낸 수준이라는 뜻이다.",
            "- 사전 규칙은 holdout 표현('인플레이션', '집값' 등)을 사전에 갖고 있으므로 holdout 열에서는 사전 규칙이 유리하다."]
    return out


BS_NAME = {"m1_strict": "M1 변수·방향 F1 (완전 일치)", "m1_lenient": "M1 변수·방향 F1 (구간 겹침 허용)",
           "m1_var": "M1 변수 F1 (방향 제외)", "m2_macro": "M2 문장 유형 macro-F1", "m2_acc": "M2 문장 유형 정확도",
           "pair": "원인 쌍 F1 (M1→M3)"}


def bootstrap_section(ge):
    bs = (ge or {}).get("bootstrap")
    if not bs:
        return []
    out = ["", f"### 최고 모델 − 사전 규칙 차이의 95% 신뢰구간 (문장 단위 짝지은 부트스트랩 {bs['n_boot']}회)", "",
           "| 지표 | 범위 | 모델 | 사전 | 차이 | 95% 구간 | 차이≤0 비율 | 판정 |", "|---|---|---|---|---|---|---|---|"]
    label = {"all": "gold 전체", "test": "코퍼스 test", "holdout": "holdout", "gdev": "gold dev", "gtest": "gold test"}
    for name in BS_NAME:
        for sp in ("gtest", "gdev", "holdout"):
            x = bs.get(sp, {}).get(name)
            if not x:
                continue
            verdict = "모델 우위" if x["lo"] > 0 else "사전 우위" if x["hi"] < 0 else "차이 불확실"
            out.append(f"| {BS_NAME[name]} | {label[sp]} | {x['model']:.3f} | {x['silver']:.3f} | {x['diff']:+.3f} | "
                       f"[{x['lo']:+.3f}, {x['hi']:+.3f}] | {x['p_le0']:.3f} | {verdict} |")
    out.append("- 주의: '최고 모델'은 실험 여러 개 중 gold 점수가 가장 높은 것을 고른 것이라 모델 쪽에 약간 유리하다. "
               "그래도 구간이 0을 포함하면 모델이 낫다고 말할 수 없다.")
    out.append("- 구간이 0을 포함하지 않을 때만 '우위'로 판정한다. 같은 문장 묶음에서 두 방법을 함께 채점하므로 문장 난이도 차이는 상쇄된다.")
    out.append("- 비교 모델: " + ", ".join(f"{k}={v if isinstance(v, str) else ' + '.join(v)}".replace("experiments_ablation/", "")
                                         .replace("experiments/", "") for k, v in bs["runs"].items()))
    return out


def main():
    from . import gold_eval
    ART.mkdir(exist_ok=True)
    ge = gold_eval.main()  # 사람 정답 채점 (artifacts/gold_eval.json 캐시)
    groups = collect(ge.get("runs"))
    gold = load_gold()
    from .gold_eval import part
    n_dev = sum(part(g) == "dev" for g in gold)
    lines = ["## 실험 결과", "",
             "| 과제 | 약한 라벨 | 인코더 | 토크나이저 | val | test(자기 약한 라벨) | holdout(사전 밖) | gold dev | **gold test** | 파라미터 | 학습 샘플 | 시간(초) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["task,silver,encoder,tokenizer,val,test,holdout,gold_dev,gold_test,params,train_items,sec"]
    for (t, ver, e, k), g in sorted(groups.items()):
        lines.append(f"| {TASK_KO[t]} | {ver} | {e} | {k} | {_fmt(g['val'])} | {_fmt(g['test'])} | {_fmt(g['holdout'])} | "
                     f"{_fmt(g['gdev'])} | **{_fmt(g['gtest'])}** | {g['params'][0]:,} | {g['n'][0]:,} | {stt.mean(g['sec']):.0f} |")
        csv.append(",".join(map(str, [t, ver, e, k, _fmt(g['val']), _fmt(g['test']), _fmt(g['holdout']), _fmt(g['gdev']),
                                      _fmt(g['gtest']), g['params'][0], g['n'][0], round(stt.mean(g['sec']))])))
    lines += ["", "- M1: 개체 micro-F1 (변수 구간 + 방향 단서), M2·M3: macro-F1",
              "- 약한 라벨: 모델이 학습한 사전 규칙의 판. silver v1 실험(experiments)과 silver v2 실험(experiments_v2)을 모두 보존해 나란히 보인다.",
              "- test(자기 약한 라벨)·holdout은 각 실험이 학습한 판의 약한 라벨로 채점한 값이라 판끼리 직접 비교하지 않는다. 판 사이 비교는 gold 열로 한다.",
              "- transformer (튜닝): 임베딩 초기화 + 학습률·epoch를 seed 42의 **검증 점수**로 고른 설정 (experiments_ablation). "
              "BiLSTM은 기본 설정 그대로라 튜닝 예산이 다르다는 점을 함께 밝힌다.",
              "- 같은 seed로 다시 돌린 태그 없는 초기 실행(예: m1_bilstm_char_s42)은 _gpu_full 실행과 점수가 같아 표에서 뺐다(폴더는 보존).",
              "- holdout: 학습 사전에서 뺀 표현('인플레이션', '집값', '코스피' 등)이 든 문장 — 사전 밖 일반화(RQ3)",
              f"- gold: 사람이 검수한 정답 {len(gold)}문장을 문서 단위로 나눈 gold dev {n_dev}문장 / gold test {len(gold) - n_dev}문장 (apps/annotate.py). "
              "M1은 (구간, 변수, 방향) 완전 일치 F1, M2는 문장 유형 macro-F1, M3는 사람 정답 언급을 그대로 주고 쌍마다 NONE/FWD/BWD macro-F1 (macropath/gold_eval.py)",
              "- silver v2 규칙은 gold dev를 보며 고쳤으므로, silver v2 실험의 gold dev 점수는 낙관적일 수 있다. 판 사이 비교는 gold test를 기준으로 한다."]
    # RQ3: 사전 밖 표현 재현율
    lines += ["", "### RQ3 · 사전에서 뺀 표현을 모델이 알아보는가 (홀드아웃 표현 재현율)", "",
              "| M1 실험 | 전체 | " + " | ".join(HOLD_SHOW) + " |", "|---|---|" + "---|" * len(HOLD_SHOW)]
    m1_dirs = [d for root, _ in EXP_SETS for d in sorted((ROOT / root).glob("m1_*"))]
    for d in m1_dirs + [d for d in tuned_runs() if d.name.startswith("m1_")]:
        if not (d / "metrics.json").exists() or "_speed" in d.name or is_duplicate(d):
            continue
        per, overall = holdout_surface_recall(d)
        cells = [f"{per[h][0] / per[h][1]:.2f}" if h in per and per[h][1] else "–" for h in HOLD_SHOW]
        lines.append(f"| {d.parent.name}/{d.name} | **{overall:.3f}** | " + " | ".join(cells) + " |")
    lines.append("- 약한 라벨러(사전)는 이 표현들을 사전에 갖고 있지만, 모델은 학습 중 이 표현이 든 문장을 한 번도 보지 못했다.")
    lines.append("- 주의: 띄어쓰기만 다른 형태('원자재가격', '국고채금리')는 학습 문장에 있다. 문자 단위 모델이 이를 띄어쓴 형태로 옮겨 "
                 "알아본 것은 '띄어쓰기 변이에 강하다'는 뜻이고, 완전히 새로운 단어('인플레이션', '집값', '코스피')는 어느 모델도 거의 못 잡는다.")
    lines += gold_section(ge)
    lines += bootstrap_section(ge)
    sg = silver_vs_gold()
    if sg:
        lines += ["", f"### 사전 규칙(약한 라벨) 자체의 정확도 — 사람 정답 {sg['n']}문장 기준",
                  f"- 변수·방향 F1 {sg['mention_f1']:.3f} · 문장 유형 정확도 {sg['modality_acc']:.3f} · 인과 쌍 F1 {sg['causal_pair_f1']:.3f}",
                  "- 모델의 gold 점수가 이 값을 넘으면, 모델이 약한 라벨의 잡음을 넘어 일반화했다는 뜻이다."]
    (ART / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (ART / "results.csv").write_text("\n".join(csv), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
