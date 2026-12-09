from macropath import silver_v3, silver_v31


def _dirs(fn, t):
    return [(m["surface"], m["dir"]) for m in fn(t)["mentions"]]


def test_indicator_word_not_read_as_direction():
    assert _dirs(silver_v3.label_sentence, "임금 상승률이 낮아졌다.") == [("임금", "UP")]          # v3의 오류
    assert _dirs(silver_v31.label_sentence, "임금 상승률이 낮아졌다.") == [("임금 상승률", "DOWN")]


def test_down_indicator_stays_down():
    assert _dirs(silver_v31.label_sentence, "물가 하락폭이 축소되었다.") == [("물가 하락폭", "DOWN")]


def test_contracted_forms():
    assert _dirs(silver_v31.label_sentence, "물가가 크게 올랐다.") == [("물가", "UP")]
    assert _dirs(silver_v31.label_sentence, "가계대출이 줄었다.")[0][1] == "DOWN"


def test_trend_words_unchanged():
    t = "물가 상승세가 둔화되었다."
    assert _dirs(silver_v31.label_sentence, t) == _dirs(silver_v3.label_sentence, t)
