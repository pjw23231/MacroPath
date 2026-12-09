import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_contrast_set_is_paired_and_grounded():
    rows = [json.loads(l) for l in (ROOT / "data/diagnostic/contrast_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 50
    assert set(Counter(r["pair"] for r in rows).values()) == {2}
    for r in rows:
        assert r["target"] in r["text"]
    by = {}
    for r in rows:
        by.setdefault(r["pair"], []).append(r)
    for a, b in by.values():   # 짝의 두 문장은 정답이 무언가 달라야 한다
        assert any(a[k] != b[k] for k in ("type", "aspect", "dir", "fact", "modality", "relation") if k in a or k in b)


def test_legacy_projection_merges_rate_and_level():
    from macropath.diagnose_nlp import _v3_record, _read, CONTRAST
    from macropath.schema_v3 import to_legacy
    rows = {r["id"]: r for r in _read(CONTRAST)}
    a, b = to_legacy(_v3_record(rows["A02a"])), to_legacy(_v3_record(rows["A02b"]))
    assert [(m["var"], m["dir"]) for m in a["mentions"]] == [(m["var"], m["dir"]) for m in b["mentions"]] == [("물가", "DOWN")]
