"""v4 업종 정의 테스트.  python -m pytest tests/test_sectors.py -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macropath import sectors as S  # noqa: E402


def test_tables_consistent():
    S.check()
    assert len(S.KRICS_SECTORS) == 9


def test_unit_of_finance_split():
    assert S.unit_of("60-10", "KB금융") == "금융-은행"
    assert S.unit_of("60-10", "카카오뱅크") == "금융-은행"
    assert S.unit_of("60-10", "삼성생명") == "금융-보험"
    assert S.unit_of("60-10", "메리츠금융지주") == "금융-보험"
    assert S.unit_of("60-10", "스틱인베스트먼트") == "금융-증권"
    assert S.unit_of("60-10", "에이플러스에셋") == "금융-기타"
    assert S.unit_of("60-10", "미래에셋증권") == "금융-증권"
    assert S.unit_of("60-10", "상상인저축은행") == "금융-기타"
    assert S.unit_of("50-30", "삼성전자") == "반도체 및 디스플레이"


def test_find_sectors_basic():
    got = [n for n, _, _ in S.find_sectors("반도체 수출 호조로 자동차와 조선 업종이 강세")]
    assert got == ["반도체 및 디스플레이", "자동차 및 부품", "자본재"]


def test_find_sectors_skips_macro_words():
    assert S.find_sectors("고용보험 가입자가 늘고 건설투자가 증가하였으며 은행 가계대출도 늘었음.") == []
    assert [n for n, _, _ in S.find_sectors("한국은행 기준금리 인상으로 은행권 수익성 개선")] == ["금융-은행"]
    assert [n for n, _, _ in S.find_sectors("국고채 유통수익률 하락, 유통업 매출 증가")] == ["자유소비재"]


def test_hypotheses_order_and_sign():
    top = S.hypotheses("기준금리", 2)
    assert ("금융-은행", 2) in top and ("부동산", -2) in top
    assert all(abs(v) == 2 for _, v in top)
    assert S.SENSITIVITY["에너지"]["환율"] is None
