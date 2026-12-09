"""v3 도구 테스트: 사전 규칙 v3, v3 학습 라벨, 결과 분석, 미세조정 옵션.

    python -m pytest tests/test_v3_tools.py -q
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macropath import silver, silver_v3  # noqa: E402
from macropath import analysis_v3 as A  # noqa: E402
from macropath import v3_train  # noqa: E402
from macropath.data import read_jsonl, write_jsonl  # noqa: E402
from macropath.gold_eval import mention_scores, modality_scores, pair_scores  # noqa: E402


# ---------------------------------------------------------------- 사전 규칙 v3
def _spans_ok(text, rec):
    ms = rec["mentions"]
    for m in ms:
        assert text[m["s"]:m["e"]] == m["surface"]
        assert "inv" not in m and "gov" not in m
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            assert not (a["s"] < b["e"] and b["s"] < a["e"]), (a, b)
    for r in rec["relations"]:
        assert 0 <= r["h"] < r["t"] < len(ms) and r["label"] in ("NONE", "FWD", "BWD")


def test_widen_to_whole_word():
    t = "실물경기 측면에서 보면 건설투자의 활황이 나타나고 있음."
    r = silver_v3.label_sentence(t)
    assert "실물경기" in [m["surface"] for m in r["mentions"]]
    _spans_ok(t, r)


def test_widen_strips_josa_and_state_words():
    t = "고용률이 상승하였으며 경기부진이 이어졌음."
    surf = [m["surface"] for m in silver_v3.label_sentence(t)["mentions"]]
    assert "고용률" in surf                  # 조사는 빼고
    assert "경기부진" not in surf and "경기" in surf   # 상태어는 넣지 않음


def test_extra_lexicon_with_self_direction():
    t = "금융거래는 외국인 자금의 순유입으로 전환되었음."
    ms = silver_v3.label_sentence(t)["mentions"]
    m = next(m for m in ms if m["surface"] == "순유입")
    assert m["var"] == "자본유출입" and m["dir"] == "UP"


def test_longer_extra_replaces_contained_old_mention():
    t = "은행 대출 연체율은 상승하였음."
    surf = [m["surface"] for m in silver_v3.label_sentence(t)["mentions"]]
    assert "대출 연체율" in surf and "연체율" not in surf


def test_heading_word_dropped():
    t = "나. 주가 코스피는 상승세를 이어갔음."
    surf = [m["surface"] for m in silver_v3.label_sentence(t)["mentions"]]
    assert "주가" not in surf and "코스피" in surf


def test_same_format_as_v1_rules():
    t = "유가 상승으로 소비자물가 상승률이 높아졌음."
    a, b = silver.label_sentence(t), silver_v3.label_sentence(t)
    assert set(a) == set(b) == {"mentions", "modality", "relations"}
    assert a["modality"] == b["modality"]
    _spans_ok(t, b)


def test_relabel_keeps_sentences(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    rows = [{"sid": f"x-{i}", "doc_id": "x", "text": t, "mentions": [], "modality": "OTHER", "relations": []}
            for i, t in enumerate(["물가가 상승하였음.", "순유입 규모가 확대되었음.", "회의를 열었음."])]
    write_jsonl(rows, src / "train.jsonl")
    (src / "tokenizers").mkdir()
    (src / "tokenizers" / "char.json").write_text("{}", encoding="utf-8")
    st = silver_v3.relabel(str(src), str(dst))
    out = read_jsonl(dst / "train.jsonl")
    assert [r["text"] for r in out] == [r["text"] for r in rows]
    assert out[0]["mentions"] and out[0]["mentions"][0]["var"] == "물가"
    assert (dst / "tokenizers" / "char.json").exists() and st["train"]["sentences"] == 3


# ---------------------------------------------------------------- v3 학습 라벨
def test_find_nth():
    assert v3_train._find("수출입과 수출", "수출", 1) == 5
    assert v3_train._find("수출", "수출", 1) is None


V3_REC = {"qid": "T9-0000", "doc_id": "d1", "sid": "d1-0001",
          "text": "유가 상승으로 소비자물가가 크게 올랐음.",
          "mentions": [{"s": 0, "e": 2, "surface": "유가", "type": "변수", "concept": "원자재가격", "country": "세계",
                        "aspect": "수준", "direction": "상승", "factuality": "실현"},
                       {"s": 8, "e": 13, "surface": "소비자물가", "type": "변수", "concept": "물가", "country": "국내",
                        "aspect": "수준", "direction": "상승", "factuality": "실현"}],
          "relations": [{"cause": 0, "effect": 1, "type": "인과"}], "modality": "FACT"}


def test_to_train_adds_cue_spans():
    r = v3_train.to_train(json.loads(json.dumps(V3_REC)))
    a, b = r["mentions"]
    assert a["var"] == "유가" and b["var"] == "물가" and a["dir"] == b["dir"] == "UP"
    assert r["text"][a["ds"]:a["de"]] == "상승"          # 규칙이 찾은 단서
    assert b["ds"] is not None and r["text"][b["ds"]:b["de"]] in ("올라", "오르", "올랐")
    assert r["relations"] == [{"h": 0, "t": 1, "label": "FWD"}]


def test_cue_not_overlapping_mentions():
    r = v3_train.to_train(json.loads(json.dumps(V3_REC)))
    for m in r["mentions"]:
        if m["ds"] is not None:
            assert not any(x["s"] < m["de"] and m["ds"] < x["e"] for x in r["mentions"])


# ---------------------------------------------------------------- 결과 분석
def test_classify_m1_categories():
    G = [{"s": 0, "e": 4, "var": "경기", "dir": "UP"}, {"s": 10, "e": 12, "var": "물가", "dir": "UP"},
         {"s": 20, "e": 22, "var": "환율", "dir": None}, {"s": 30, "e": 32, "var": "고용", "dir": None}]
    P = [{"s": 2, "e": 4, "var": "경기", "dir": "UP"}, {"s": 10, "e": 12, "var": "물가", "dir": "DOWN"},
         {"s": 20, "e": 22, "var": "환율", "dir": None}, {"s": 40, "e": 42, "var": "주가", "dir": None},
         {"s": 50, "e": 52, "var": "기준금리", "dir": None}]
    other = [{"s": 50, "e": 54, "type": "정책조치", "concept": "기준금리"}]
    cats, spur, schema = A.classify_m1(P, G, other)
    assert [c for c, _, _ in cats] == ["경계: 예측이 짧음", "방향만 틀림", "정확", "놓침"]
    assert [p["var"] for p in spur] == ["주가"] and len(schema) == 1


def _fake_P(gold, seed=0):
    rng = random.Random(seed)
    sil = [silver.label_sentence(g["text"]) for g in gold]
    P = {"queue": "t", "rules": {"silver": {"m1": [s["mentions"] for s in sil], "m2": [s["modality"] for s in sil],
                                            "pipe_rel": [s["relations"] for s in sil]}}, "systems": {"v3": {}}}
    P["silver"] = P["rules"]["silver"]
    for sd in (42, 43):
        m1 = [[dict(m) for m in g["mentions"] if rng.random() > .3] for g in gold]
        P["systems"]["v3"][f"s{sd}"] = {"m1": m1, "m2": [g["modality"] for g in gold],
                                         "m3": [[r["label"] for r in g["relations"]] for g in gold],
                                         "pipe_rel": [[] for _ in gold]}
    return P


GOLD = [{"qid": f"q{i}", "doc_id": f"d{i % 3}", "text": t, "modality": mod,
         "mentions": silver.label_sentence(t)["mentions"], "relations": silver.label_sentence(t)["relations"]}
        for i, (t, mod) in enumerate([("유가 상승으로 물가가 올랐음.", "FACT"), ("환율이 하락할 것으로 보임.", "FORECAST"),
                                      ("금리가 오르면 투자가 줄어들 것임.", "CONDITION"), ("회의를 열었음.", "OTHER"),
                                      ("수출이 늘면서 경기가 회복되었음.", "FACT"), ("주가는 하락하였음.", "FACT")])]


def test_point_scores_match_gold_eval():
    P = _fake_P(GOLD)
    C = A.sentence_counts(P, GOLD)
    gm = np.array([[g["modality"] == m for m in A.MODALITIES] for g in GOLD], dtype=float)
    s = P["rules"]["silver"]
    assert np.isclose(A._score("m1_strict", C["m1_strict"]["silver"]),
                      mention_scores(s["m1"], [g["mentions"] for g in GOLD])["strict_f1"])
    assert np.isclose(A._score("m2_macro", C["m2_macro"]["silver"], gold_mod=gm),
                      modality_scores(s["m2"], [g["modality"] for g in GOLD])["macro_f1"])
    recs = [{"mentions": m, "relations": r} for m, r in zip(s["m1"], s["pipe_rel"])]
    assert np.isclose(A._score("pair", C["pair"]["silver"]), pair_scores(recs, GOLD)["causal_pair_f1"])


def test_bootstrap_rows():
    rows = A.bootstrap(_fake_P(GOLD), GOLD, n_boot=50)
    r = next(x for x in rows if x["A"] == "silver" and x["B"] == "v3" and x["metric"] == "m1_strict" and x["unit"] == "doc")
    assert r["lo"] <= r["diff"] + 1e-9 or r["lo"] <= r["hi"]
    assert 0 <= r["p_B_not_better"] <= 1 and r["n_doc"] == 3


# ---------------------------------------------------------------- 미세조정 옵션 (아주 작은 모델, CPU 몇 초)
def test_finetune_starts_from_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from macropath import train
    from macropath.tokenizers import CharTokenizer
    texts = [g["text"] for g in GOLD] * 3
    d = tmp_path / "data"
    rows = [{"sid": f"t-{i}", "doc_id": f"tdoc{i}", "text": t, **silver_v3.label_sentence(t)} for i, t in enumerate(texts)]
    for name in ("train", "val", "test", "holdout"):
        write_jsonl(rows, d / f"{name}.jsonl")
    (d / "tokenizers").mkdir(parents=True)
    CharTokenizer.train(texts).save(d / "tokenizers" / "char.json")
    base = train.run("m1", "bilstm", "char", 42, epochs=1, min_epochs=1, hidden=16, verbose=False,
                     exp_root=str(tmp_path / "exp"), data_dir=str(d), tag="t")
    src = tmp_path / "exp" / "m1_bilstm_char_s42_t"
    ft_file = tmp_path / "ft.jsonl"
    write_jsonl([v3_train.to_train(json.loads(json.dumps(V3_REC)))], ft_file)
    train.run(seed=42, epochs=1, min_epochs=1, verbose=False, exp_root=str(tmp_path / "ft"), init_from=str(src),
              train_file=str(ft_file), val_file=str(ft_file), repeat=3, mix_silver=2, tag="ft")
    cfg = json.loads((tmp_path / "ft" / "m1_bilstm_char_s42_ft" / "config.json").read_text(encoding="utf-8"))
    assert cfg["finetune"]["repeat"] == 3 and cfg["model_kw"]["hidden"] == 16
    hist = json.loads((tmp_path / "ft" / "m1_bilstm_char_s42_ft" / "history.json").read_text(encoding="utf-8"))
    assert hist[0]["epoch"] == 0                      # 시작 모델 점수를 기준으로 기록
    assert "val_best" in base
