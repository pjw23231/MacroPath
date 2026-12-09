"""파이프라인·인과 그래프 평가의 간선 정의와 집계 검사 (모델 없이)."""
import numpy as np

from macropath import pipeline_eval as P


def _rec(doc, ms, rels, text="가"):
    return {"doc_id": doc, "text": text, "mentions": ms, "relations": rels}


def _m(var, d=None, aspect="수준", fact="실현"):
    return {"s": 0, "e": 1, "var": var, "dir": d, "region": "국내", "aspect": aspect, "fact": fact}


def test_edge_levels():
    r = _rec("d", [_m("기준금리", "DOWN"), _m("가계부채", "UP", aspect="변화율·속도", fact="전망")],
             [{"h": 0, "t": 1, "label": "FWD", "type": "인과"}])
    (e1,), (e2,), (e3,) = P.edges(r, "L1"), P.edges(r, "L2"), P.edges(r, "L3")
    assert len(e1) == 2 and e2[2:] == ("DOWN", "UP")
    assert e3[4:] == ("수준", "수준아님", "가정")
    # BWD는 원인·결과를 뒤집는다, NONE은 간선이 아니다
    r["relations"] = [{"h": 1, "t": 0, "label": "BWD"}, {"h": 0, "t": 1, "label": "NONE"}]
    assert P.edges(r, "L1") == {e1}


def test_doc_union_and_errors():
    g = [_rec("d", [_m("유가", "UP"), _m("물가", "UP")], [{"h": 0, "t": 1, "label": "FWD"}]),
         _rec("d", [_m("유가", "UP"), _m("물가", "UP")], [{"h": 0, "t": 1, "label": "FWD"}])]
    p = [_rec("d", [_m("유가", "UP"), _m("물가", "DOWN")], [{"h": 0, "t": 1, "label": "FWD"}]),
         _rec("d", [_m("유가"), _m("물가")], [])]
    sent, doc, ids = P.graph_counts(p, g, "L2")
    assert sent.sum(0).tolist() == [0, 1, 2] and doc.tolist() == [[0, 1, 1]] and ids == ["d"]
    assert P.graph_counts(p, g, "L1")[1].tolist() == [[1, 0, 0]]
    c = P.error_types(p, g)
    assert c["놓침: 방향 틀림"] == 1 and c["놓침: 관계 못 찾음"] == 1 and c["헛짚음 간선"] == 0


def test_boot_identical_is_zero():
    runs = [(42, None, np.array([[1, 0, 1], [2, 1, 0]]), ["a", "b"])]
    b = P.boot_doc(runs, runs, n_boot=50)
    assert b["diff"] == 0 and b["lo"] == 0 and b["hi"] == 0


def test_rule_fix():
    t = "금리가 인하될 경우 가계부채가 늘어날 것이며 환율은 오르지 않았음."
    ms = [{"s": 0, "e": 2, "var": "기준금리", "dir": "DOWN", "region": "국내", "fact": "실현"},
          {"s": 11, "e": 15, "var": "가계부채", "dir": "UP", "region": "국내", "fact": "실현"},
          {"s": 25, "e": 27, "var": "환율", "dir": "UP", "region": "국내", "fact": "실현"}]
    r = P.rule_fix({"text": t, "mentions": ms, "relations": [{"h": 0, "t": 1, "label": "FWD"}]})
    assert r["mentions"][2]["dir"] is None                      # 부정된 변화 -> 방향 없음
    assert r["mentions"][0]["fact"] == "조건" and r["mentions"][1]["fact"] == "전망"
    assert list(P.edges(r, "L3"))[0][-1] == "가정"
    t2 = "유가 상승이 물가에 영향을 주지 않았음."
    ms2 = [{"s": 0, "e": 2, "var": "유가", "dir": "UP", "region": "해외"}, {"s": 7, "e": 9, "var": "물가", "dir": None, "region": "국내"}]
    assert P.edges(P.rule_fix({"text": t2, "mentions": ms2, "relations": [{"h": 0, "t": 1, "label": "FWD"}]}), "L1") == set()
