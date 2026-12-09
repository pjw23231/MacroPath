"""OOD-news-causal 봉인 테스트 (가짜 문장).  python -m pytest tests/test_news_causal.py -q"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macropath import collect_news as N  # noqa: E402
from macropath.data import read_jsonl, write_jsonl  # noqa: E402


def test_causal_candidate():
    assert N.causal_candidate("국제유가 상승으로 인해 소비자물가가 크게 올랐다.")
    assert N.causal_candidate("금리가 오르면 주택가격이 하락할 것이다.")
    assert not N.causal_candidate("소비자물가가 올랐다.")                      # 변수 하나
    assert not N.causal_candidate("물가와 환율이 함께 올랐다.")                # 연결 표현 없음


def test_seal_causal(tmp_path, monkeypatch):
    rows = []
    for y in (2009, 2012, 2020):
        for d in range(60):
            doc = f"news-{y}-{d}"
            rows.append({"sid": f"{doc}-0001", "doc_id": doc, "year": y, "release_date": f"{y}-01-01", "dept": "x",
                         "text": "국제유가 상승으로 인해 소비자물가가 크게 올랐다."})
            rows.append({"sid": f"{doc}-0002", "doc_id": doc, "year": y, "release_date": f"{y}-01-01", "dept": "x",
                         "text": "회의가 열렸다."})
    sent = tmp_path / "sentences.jsonl"
    write_jsonl(rows, sent)
    sealed = tmp_path / "sealed_news.json"
    sealed.write_text(json.dumps({"docs": [{"doc_id": "news-2009-0"}]}), encoding="utf-8")
    monkeypatch.setattr(N, "SENTENCES", sent)
    monkeypatch.setattr(N, "SEAL_FILE", sealed)
    monkeypatch.setattr(N, "SEAL_CAUSAL", tmp_path / "sealed_news_causal.json")
    import macropath.sealed as S
    monkeypatch.setattr(S, "SEAL_DIR", tmp_path)
    s = N.seal_causal()
    q = read_jsonl(tmp_path / "queue_OOD-news-causal.jsonl")
    assert s["count"] == len(q) == 150
    assert "news-2009-0" not in {r["doc_id"] for r in q}                # OOD-news 기사와 겹치지 않음
    assert len({r["doc_id"] for r in q}) == 150                        # 기사당 1문장
    assert all("인해" in r["text"] for r in q)
    assert N.sealed_news_ids() >= {"news-2009-0"} | {r["doc_id"] for r in q}
