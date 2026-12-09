"""앱용 그래프(build_v3): 규칙 v3.1 간선에 M4 의미가 붙고, 앱이 읽는 형식을 지키는지."""
import json


def _fake_m4(tmp_path, monkeypatch, fact="조건", aspect="변화율"):
    from macropath import m4
    monkeypatch.setattr(m4, "EXPORT", tmp_path / "exp")
    tr = [{"marked": "x", "mpos": 0, "epos": 1, "left": "", "right": "", "surface": "x", "text": "x",
           "y": {"type": "변수", "aspect": aspect, "dir": "상승", "fact": fact}}] * 3
    monkeypatch.setattr(m4, "load_data", lambda *a, **k: (tr, tr, {}))
    return m4.export("majority", 0, ["pilot"], log=lambda *a: None)


def test_build_v3_graph(tmp_path, monkeypatch):
    from macropath import build_v3
    out = _fake_m4(tmp_path, monkeypatch)
    proc = tmp_path / "proc"
    proc.mkdir()
    rows = [{"sid": f"d-{i}", "doc_id": "d", "meeting_date": "2024-01-01", "release_date": "2024-02-01", "year": 2024,
             "text": "유가 상승으로 물가가 상승하였다."} for i in range(3)]
    (proc / "corpus.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    monkeypatch.setattr(build_v3, "PROC", proc)
    monkeypatch.setattr(build_v3, "ART", tmp_path / "art")
    g = build_v3.build(m4_path=out, log=lambda *a: None)
    assert g["edges"], "규칙 v3.1이 간선을 찾아야 함"
    e = g["edges"][0]
    assert {"cause", "effect", "sign", "support", "agreement", "pos", "neg", "by_year", "evidence"} <= set(e)
    assert e["sem"]["가정"] == e["support"]          # M4가 '조건'이라 했으므로 모두 가정
    assert e["sem"]["수준아님"] == e["support"]
    ev = e["evidence"][0]
    assert ev["status"] == "가정" and ev["caspect"] == "변화율"
    assert (tmp_path / "art" / "graph_v3.json").exists()
    assert json.loads((tmp_path / "art" / "textbook_comparison_v3.json").read_text(encoding="utf-8"))["v3"]["comparison"]


def test_edge_status_rules():
    from macropath.build_v3 import edge_status
    real = {"sem": {"fact": "실현", "aspect": "수준"}}
    hypo = {"sem": {"fact": "전망", "aspect": "수준"}}
    assert edge_status({"label": "FWD"}, real, real)["status"] == "실현"
    assert edge_status({"label": "FWD"}, real, hypo)["status"] == "가정"
    assert edge_status({"label": "FWD", "type": "조건부인과"}, real, real)["status"] == "가정"
    assert edge_status({"label": "FWD"}, {}, {})["status"] == "실현"   # M4가 없으면 실현으로 둔다


def test_graph_without_semantics_unchanged():
    """v1 그래프(build.py)는 M4 칸 없이 예전과 같은 근거를 만든다."""
    from macropath.graph import build_graph
    rec = {"sid": "a", "text": "t", "year": 2020}
    g = build_graph([rec], lambda r: [{"cause": "유가", "cdir": "UP", "effect": "물가", "edir": "UP"}])
    assert "status" not in g["edges"][0]["evidence"][0]


def test_minority_evidence_kept_only_when_asked():
    """앱의 '반대인 문장' 보기: build_v3는 반대 방향 근거도 저장하고, v1(build.py)은 예전처럼 다수 방향만."""
    from macropath.graph import build_graph
    recs = [{"sid": str(i), "text": f"t{i}", "year": 2020} for i in range(3)]
    fn = lambda r: [{"cause": "유가", "cdir": "UP", "effect": "물가", "edir": "UP" if r["sid"] != "2" else "DOWN"}]
    assert {x["sign"] for x in build_graph(recs, fn)["edges"][0]["evidence"]} == {1}
    assert {x["sign"] for x in build_graph(recs, fn, max_minority=5)["edges"][0]["evidence"]} == {1, -1}


def test_evidence_prefers_recent_meetings():
    """근거는 최근 회의부터: 앞쪽(옛) 기록만 모으다 끊기면 안 된다."""
    from macropath.graph import build_graph
    recs = [{"sid": str(i), "text": "t", "year": 2000 + i % 27, "meeting_date": f"{2000 + i % 27}-01-01"} for i in range(300)]
    fn = lambda r: [{"cause": "유가", "cdir": "UP", "effect": "물가", "edir": "UP"}]
    ev = build_graph(recs, fn)["edges"][0]["evidence"]
    assert ev[0]["meeting_date"] == "2026-01-01"
