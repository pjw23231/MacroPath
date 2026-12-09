"""M4·임베딩·MLM 사전학습의 작은 확인 (CPU 몇 초)."""
import numpy as np


def test_window_and_markers():
    from macropath.m4 import window
    t = "기준금리 인하 기대가 커졌다."
    mk, mp, ep, lf, rt = window(t, 0, 7)
    assert mk[mp] == "⟪" and mk[ep] == "⟫" and mk[mp + 1:ep] == "기준금리 인하"
    assert rt.startswith(" 기대")


def test_encode_items_positions():
    from macropath.m4 import TOK_DIR, encode_items, window
    from macropath.tokenizers import load_tokenizer
    t = "물가 상승세가 둔화되었다."
    mk, mp, ep, lf, rt = window(t, 0, 2)
    item = {"marked": mk, "mpos": mp, "epos": ep}
    for kind in ("char", "bpe"):
        tok = load_tokenizer(TOK_DIR / f"{kind}.json")
        (ids, a, b), = encode_items([item], tok)
        assert a < b < len(ids)


def test_contrast_items_and_pair_scoring():
    from macropath.m4 import HEADS, contrast_pairs, load_set, score
    items = load_set("contrast")
    assert len(items) == 50
    gold = {h: [x["y"][h] for x in items] for h in HEADS}
    assert score(items, gold)["joint_acc"] == 1.0
    cp = contrast_pairs(items, gold)
    assert cp["pairs_ok"] == cp["pairs"] == 24      # E03은 관계만 달라서 M4 대상이 아니다


def test_bootstrap_identical_is_zero():
    from macropath.m4 import HEADS, bootstrap, load_set
    items = load_set("contrast")
    p = {h: [x["y"][h] for x in items] for h in HEADS}
    b = bootstrap(items, [p], [p], n_boot=20)
    assert b["diff"] == 0 and b["lo"] == 0 and b["hi"] == 0


def test_mask_tokens_ratio():
    import torch
    from macropath.pretrain import mask_tokens
    x = torch.randint(10, 900, (64, 100))
    special = torch.zeros_like(x, dtype=torch.bool)
    special[:, 0] = True
    inp, y = mask_tokens(x, special, 982, torch.Generator().manual_seed(0))
    frac = (y != -100).float().mean().item()
    assert 0.12 < frac < 0.18
    assert (y[:, 0] == -100).all()
    assert ((inp == 1) & (y != -100)).float().sum() / (y != -100).float().sum() > 0.7


def test_fasttext_ngrams():
    from macropath.embeddings import _ngrams
    g = _ngrams("▁상승률")
    assert "상승" in g and "<상" in g and "률>" in g


def test_export_roundtrip(tmp_path, monkeypatch):
    """저장한 모델을 불러와도 같은 예측을 내야 앱에서 쓸 수 있다."""
    from macropath import m4
    monkeypatch.setattr(m4, "EXPORT", tmp_path)
    tr = [{"marked": "물가⟪상승률⟫", "mpos": 2, "epos": 6, "left": "물가", "right": "", "surface": "상승률", "text": "x",
           "y": {"type": "변수", "aspect": "변화율", "dir": "하락", "fact": "실현"}}] * 3
    monkeypatch.setattr(m4, "load_data", lambda *a, **k: (tr, tr, {}))
    out = m4.export("majority", 0, ["pilot"], log=lambda *a: None)
    sem = m4.Semantics(out)
    assert sem("물가 상승률이 둔화", [{"s": 0, "e": 2}]) == [{"type": "변수", "aspect": "변화율", "dir": "하락", "fact": "실현"}]
