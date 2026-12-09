"""시나리오 → 업종 가설: 방향 계산과 검증 결과 붙이기."""
from macropath import sector_view as sv


def test_rate_hike_banks_up_software_down():
    rows = sv.outlook("기준금리", "UP", {}, None)
    d = {r["sector"]: r for r in rows}
    assert d["금융-은행"]["dir"] == "UP" and d["IT 소프트웨어"]["dir"] == "DOWN"
    assert d["금융-은행"]["check"]["kind"] == "none"          # 검증 파일이 없으면 '검증 결과 파일이 없습니다'


def test_propagated_scores_used_and_small_dropped():
    prop = {"환율": {"score": 0.6}, "경기": {"score": 0.01}}
    ms = sv.macro_scores("물가", "UP", prop)
    assert ms == {"환율": 0.6, "물가": 1.0}                  # 0.05 미만 경로는 버림


def test_verdict_labels():
    ver = {"금융-은행": {"시장금리": {"b": 0.49, "q": 0.9, "판정": "불확실", "방법": "월 회귀"}},
           "부동산": {"시장금리": {"b": 5.1, "q": 0.34, "판정": "불확실", "방법": "월 회귀"}}}
    assert sv.verdict("금융-은행", "시장금리", +2, ver)["label"] == "방향 일치 · 유의하지 않음"
    assert sv.verdict("부동산", "시장금리", -2, ver)["label"] == "방향 반대 · 유의하지 않음"
    assert sv.verdict("부동산", "경기", +1, ver)["label"] == "검증 안 함"
