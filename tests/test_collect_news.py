"""collect_news: 압축 안 JSON 흐름 읽기, 경제 기사 연도별 표집, 문장 나누기, 봉인."""
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from macropath import collect_news as cn  # noqa: E402


def _zip(path, docs):
    body = json.dumps({"id": "NWRW2400000001", "metadata": {"title": "x"}, "document": docs}, ensure_ascii=False)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("NIKL/NWRW2400000001.json", body)
        z.writestr("NIKL/guide.pdf", b"%PDF")


def _doc(i, year, topic="경제"):
    return {"id": f"N.{i}", "metadata": {"title": f"제목 {i}", "publisher": "가나일보", "date": f"{year}0315",
                                         "topic": topic, "original_topic": "경제"},
            "paragraph": [{"id": "1", "form": f"<p>제목 {i}</p>"},
                          {"id": "2", "form": "<p>한국은행이 기준금리를 인상하면서 시장금리가 크게 상승했다.</p>"},
                          {"id": "3", "form": "<p>환율 상승으로 수입물가가 오르면서 소비자물가 상승률이 확대됐다</p>"},
                          {"id": "4", "form": "<p>홍길동 기자 hong@gana.com</p>"}]}


def test_sample_sentences_seal(tmp_path, monkeypatch):
    news = tmp_path / "raw_news"
    news.mkdir()
    docs = [_doc(i, 2010 + (i % 3) * 5) for i in range(30)] + [_doc(100 + i, 2015, "스포츠") for i in range(5)]
    _zip(news / "a.zip", docs)
    _zip(news / "b.zip", docs[:5])                       # 같은 기사 id가 다른 판에 또 있음
    monkeypatch.setattr(cn, "NEWS", news)
    monkeypatch.setattr(cn, "SAMPLE", news / "econ_sample.jsonl")
    monkeypatch.setattr(cn, "SENTENCES", tmp_path / "processed_news" / "sentences.jsonl")
    monkeypatch.setattr(cn, "SEAL_FILE", tmp_path / "sealed_news.json")
    import macropath.sealed as sealed
    monkeypatch.setattr(sealed, "SEAL_DIR", tmp_path)
    meta = cn.sample(per_year=4)
    assert meta["econ_by_year"] == {"2010": 10, "2015": 10, "2020": 10}   # 스포츠·중복 제외
    assert meta["sampled_by_year"] == {"2010": 4, "2015": 4, "2020": 4}
    d = json.loads((news / "econ_sample.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert d["pages"][0] == ["한국은행이 기준금리를 인상하면서 시장금리가 크게 상승했다.",
                             "환율 상승으로 수입물가가 오르면서 소비자물가 상승률이 확대됐다."]   # 제목·기자 줄 제외
    s = cn.sentences()
    assert s["sentences"] == 24 and s["econ>0"] == 24
    out = cn.seal(force=True)
    assert out["count"] == 24      # 시기마다 4기사 × 기사당 2문장(경제 문장이 2개뿐)
    q = [json.loads(l) for l in (tmp_path / "queue_OOD-news.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["era"] for r in q} == {"E2", "E3", "E4"} and all(r["set"] == "OOD-news" for r in q)
