"""출처 추가 학습 데이터 테스트 (가짜 문장).  python -m pytest tests/test_sources_v3.py -q"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macropath import sources_v3 as S  # noqa: E402
from macropath.data import read_jsonl, write_jsonl  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    base = tmp_path / "processed_v3r"
    write_jsonl([{"sid": f"m-{i}", "doc_id": "m", "text": "물가가 올랐음.", "mentions": [], "modality": "FACT",
                  "relations": []} for i in range(10)], base / "train.jsonl")
    for s in ("val", "test", "holdout"):
        write_jsonl([{"sid": s, "doc_id": "m", "text": "x"}], base / f"{s}.jsonl")
    (base / "tokenizers").mkdir()
    (base / "tokenizers" / "char.json").write_text("{}", encoding="utf-8")
    news = []
    for d in range(30):
        for k in range(3):
            news.append({"sid": f"n{d}-{k}", "doc_id": f"news-{d}", "release_date": "2015-01-01", "year": 2015,
                         "text": "국제유가 상승으로 소비자물가가 올랐다." if k else "회의가 열렸다."})
    news.append({"sid": "late", "doc_id": "news-late", "release_date": "2026-01-01", "year": 2026, "text": "환율이 올랐다."})
    news.append({"sid": "ho", "doc_id": "news-ho", "release_date": "2015-01-01", "year": 2015, "text": "집값이 올랐다."})
    write_jsonl(news, tmp_path / "news.jsonl")
    write_jsonl([{"sid": "p1", "doc_id": "pub-1", "release_date": "2015-01-01", "year": 2015,
                  "text": "수출이 증가하였음."}], tmp_path / "pub.jsonl")
    monkeypatch.setattr(S, "SOURCES", {"public": tmp_path / "pub.jsonl", "news": tmp_path / "news.jsonl"})
    monkeypatch.setattr(S, "_sealed", lambda src: {"news-0"} if src == "news" else set())
    monkeypatch.setattr(S, "check_no_sealed", lambda rows: None)
    monkeypatch.setattr(S, "resolve_dir", lambda d: tmp_path / Path(d).name)
    return tmp_path


def test_build_news(env):
    st = S.build("news", cap=20, base=str(env / "processed_v3r"))
    rows = read_jsonl(env / "processed_v3r_news" / "train.jsonl")
    news = [r for r in rows if r["src"] == "news"]
    assert st["minutes_train"] == 10 and len(news) == st["added"]["news"]["added_sentences"]
    assert 20 <= len(news) <= 24                                  # cap 근처 (문서 단위라 조금 넘을 수 있음)
    assert not any(r["doc_id"] in ("news-0", "news-late", "news-ho") for r in news)   # 봉인·T0 이후·홀드아웃 제외
    assert all(r["mentions"] for r in news if "유가" in r["text"])
    assert (env / "processed_v3r_news" / "tokenizers" / "char.json").exists()
    assert (env / "processed_v3r_news" / "val.jsonl").exists()


def test_pick_and_rows_agree(env):
    docs, info = S.pick_docs("news", cap=10)
    rows = S.rows_for("news", docs)
    assert len(rows) == info["chosen_sentences_est"]
