"""시장 자료 수집 테스트 (네트워크 없이 가짜 응답).  python -m pytest tests/test_collect_market.py -q"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from macropath import collect_market as M  # noqa: E402

ITEM = {"basDt": "20261204", "srtnCd": "005930", "isinCd": "KR7005930003", "itmsNm": "삼성전자", "mrktCtg": "KOSPI",
        "clpr": "100000", "vs": "-500", "fltRt": "-.5", "mkp": "100500", "hipr": "101000", "lopr": "99000",
        "trqu": "1000", "trPrc": "100000000", "lstgStCnt": "5969782550", "mrktTotAmt": "596978255000000"}


def body(items, total):
    return json.dumps({"response": {"header": {"resultCode": "00", "resultMsg": "NORMAL SERVICE."},
                                    "body": {"numOfRows": 1000, "pageNo": 1, "totalCount": total,
                                             "items": {"item": items}}}})


def test_parse_numbers():
    rows, total = M.parse(body([ITEM], 1))
    r = rows[0]
    assert total == 1 and r["code"] == "005930" and r["close"] == 100000 and r["chg_pct"] == -0.5
    assert r["mktcap"] == 596978255000000


def test_parse_holiday_and_errors():
    assert M.parse(json.dumps({"response": {"header": {"resultCode": "00"}, "body": {"totalCount": 0, "items": ""}}})) == ([], 0)
    with pytest.raises(M.ApiError, match="SERVICE_KEY"):
        M.parse("<OpenAPI_ServiceResponse><cmmMsgHeader><returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR"
                "</returnAuthMsg><returnReasonCode>30</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>")


class FakeSession:
    def __init__(self, n):
        self.n, self.calls = n, []

    def get(self, url, params, timeout):
        self.calls.append(params["pageNo"])
        p, size = params["pageNo"], params["numOfRows"]
        items = [dict(ITEM, srtnCd=f"{i:06d}") for i in range((p - 1) * size, min(p * size, self.n))]

        class R:
            text = body(items, self.n)

            def raise_for_status(self):
                pass
        return R()


def test_fetch_pages_and_save(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    s = FakeSession(2500)
    rows = M.fetch_day("20261204", key="k", page_size=1000, sleep=0, session=s)
    assert len(rows) == 2500 and s.calls == [1, 2, 3]
    monkeypatch.setattr(M, "OUT", tmp_path)
    M.save_day("20261204", rows)
    assert len(M.load_day("20261204")) == 2500


def test_weekdays():
    assert list(M.weekdays("20261204", "20261208")) == ["20261204", "20261207", "20261208"]
