"""사전 규칙(silver)을 사람 정답(gold)으로 채점한다 — 규칙 개선용.

python -m macropath.silver_eval

gold를 문서(doc_id) 단위로 dev / test 두 부분으로 나눈다 (crc32(doc_id) 짝수 = dev).
규칙은 dev 오류만 보고 고치고, test 점수는 고친 규칙이 dev에만 맞춰진 것이 아닌지 확인하는 데만 쓴다.

지표
 - M1 strict / var / lenient : gold_eval 과 같은 정의, dir = 구간·변수가 맞은 언급 중 방향 정답 비율
 - M2 : 문장 유형 macro-F1, 정확도
 - pair : 문장에서 뽑은 (원인 변수, 결과 변수) 쌍 F1
 - M3 rel / causal : 사람 정답의 변수 언급을 그대로 주고 규칙이 쌍마다 NONE/FWD/BWD를 맞히는지 (macro-F1, 원인 관계 F1)
 - region : 구간·변수가 맞은 언급의 국내/해외 정확도, 해외 F1 (유가·미국금리 제외)
"""
from __future__ import annotations

from .gold import load_gold
from .gold_eval import mention_scores, modality_scores, pair_scores, part, region_scores, relation_scores
from .silver import attach_direction, label_sentence, relations


def _m3(sub):
    P, Gl = [], []
    for g in sub:
        ms = [dict(m, inv=False) for m in g["mentions"]]
        tmp = [dict(m) for m in ms]
        attach_direction(g["text"], tmp)          # 주제어의 술어 단서(gov)만 가져오고 방향은 정답 그대로
        for m, t in zip(ms, tmp):
            m["gov"] = t.get("gov")
        pr = {(r["h"], r["t"]): r["label"] for r in relations(g["text"], ms)}
        for r in g["relations"]:
            Gl.append(r["label"])
            P.append(pr.get((r["h"], r["t"]), "NONE"))
    return relation_scores(P, Gl)


def _dir_acc(preds, sub):
    ok = n = 0
    for P, g in zip(preds, sub):
        pm = {(m["s"], m["e"], m["var"]): m.get("dir") for m in P}
        for m in g["mentions"]:
            k = (m["s"], m["e"], m["var"])
            if k in pm:
                n += 1
                ok += pm[k] == m.get("dir")
    return ok / max(n, 1)


def evaluate(gold=None):
    gold = gold if gold is not None else load_gold()
    out = {}
    for sp in ("dev", "test"):
        sub = [g for g in gold if part(g) == sp]
        preds = [label_sentence(g["text"]) for g in sub]
        m1 = mention_scores([p["mentions"] for p in preds], [g["mentions"] for g in sub])
        m2 = modality_scores([p["modality"] for p in preds], [g["modality"] for g in sub])
        r3 = _m3(sub)
        rg = region_scores([p["mentions"] for p in preds], [g["mentions"] for g in sub])
        out[sp] = {"n": len(sub), "m1_strict": m1["strict_f1"], "m1_var": m1["var_f1"], "m1_lenient": m1["lenient_f1"],
                   "m1_dir_acc": _dir_acc([p["mentions"] for p in preds], sub),
                   "m2_macro": m2.get("macro_f1"), "m2_acc": m2.get("accuracy"),
                   "pair_f1": pair_scores(preds, sub)["causal_pair_f1"],
                   "m3_macro": r3["macro_f1"], "m3_causal": r3["causal_f1"],
                   "region_acc": rg["accuracy"], "region_f1": rg["foreign_f1"]}
    return out


if __name__ == "__main__":
    res = evaluate()
    for sp, v in res.items():
        print(sp, " ".join(f"{k}={v[k]:.3f}" if isinstance(v[k], float) else f"{k}={v[k]}" for k in v))
