"""collect_public 해석·추출 검사. 목록·화면 HTML은 정책브리핑 실제 마크업(2026-12-08 확인)을 줄여 만든 것."""
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from macropath import collect_public as cp  # noqa: E402

LIST_HTML = """<html><body><div class="container"><div class="article_body"><div class="list_type"><ul>
<li><a href="/briefing/pressReleaseView.do?newsId=156789113&amp;pageIndex=1">
<span class="text"><strong>[보도참고] 2026년 11월 <span class="highlight">최근</span> 경제동향</strong>
<span class="lead">최근 경제동향 2026년 11월호입니다.</span>
<span class="source"><span>2026-11-13</span><span>재정경제부</span></span></span></a></li>
<li><a href="/briefing/pressReleaseView.do?newsId=156791203&amp;pageIndex=1">
<span class="text"><strong>시장상황점검회의 개최</strong><span class="lead">금융·외환시장 동향 점검</span>
<span class="source"><span>2026-11-27</span><span>재정경제부</span></span></span></a></li>
</ul></div><p>총 532건</p></div>
<div class="side"><ul><li><a href="/briefing/pressReleaseView.do?newsId=156792717">인기 기사</a></li></ul></div>
</div></body></html>"""

VIEW_HTML = """<html><body><div class="article_head">
<input type="hidden" id="titleText" name="titleText" value="[보도참고] 2026년 11월 최근 경제동향">
<div class="variety"><div class="info"><span>2026.11.13</span><span><a class="gotosite">재정경제부</a></span></div></div>
<div class="filedown"><dl><dt>첨부파일</dt><dd>
<p><span><a href="/common/download.do?fileId=198589473&amp;tblKey=GMN"><img alt="PDF파일">2026년 11월 최근경제동향.pdf</a></span>
<span><a class="view" href="/common/docViewer.do?fileId=198589473&amp;tblKey=GMN">바로보기</a>
<a class="down" href="/common/download.do?fileId=198589473&amp;tblKey=GMN">내려받기</a></span></p>
<p><span><a href="/common/download.do?fileId=198589474&amp;tblKey=GMN">2026년 11월 주요경제지표.pdf</a></span></p>
</dd></dl></div></div>
<div class="kogl_wrap"><div class="kogl"><div class="guide"><div class="type">
<a><img src="/images/v5/common/open_type_01.png" alt="공공누리 1유형"></a>
<a><img src="/images/v5/common/open_type_ai.png" alt="공공누리 AI"></a>
</div></div></div></div></body></html>"""

OLD_VIEW = VIEW_HTML.replace('<img src="/images/v5/common/open_type_01.png" alt="공공누리 1유형">', "").replace(
    '<img src="/images/v5/common/open_type_ai.png" alt="공공누리 AI">', "")


def test_parse_list_main_only():
    items = cp.parse_list(LIST_HTML)
    assert [x["news_id"] for x in items] == ["156789113", "156791203"]
    assert items[0]["title"] == "[보도참고] 2026년 11월 최근 경제동향"
    assert items[0]["date"] == "2026-11-13" and items[0]["dept"] == "재정경제부"
    assert cp.total_count(LIST_HTML) == 532


def test_parse_view_and_license():
    v = cp.parse_view(VIEW_HTML)
    assert v["title"] == "[보도참고] 2026년 11월 최근 경제동향" and v["date"] == "2026-11-13"
    assert v["marks"] == ["KOGL-1", "KOGL-AI"]
    assert cp.license_of(v["marks"]) == "KOGL-1+KOGL-AI"
    assert [f["file_id"] for f in v["files"]] == ["198589473", "198589474"]
    assert cp.pick_file(v["files"], cp.GREEN_FILE)["file_id"] == "198589473"   # 주요경제지표는 제외
    assert cp.license_of(cp.parse_view(OLD_VIEW)["marks"]) == cp.NO_MARK


def test_pick_file_order():
    fs = [{"file_id": "1", "name": "a.pdf", "ext": "pdf"}, {"file_id": "2", "name": "a.hwpx", "ext": "hwpx"},
          {"file_id": "3", "name": "a.hwp", "ext": "hwp"}, {"file_id": "4", "name": "b.zip", "ext": "zip"}]
    assert cp.pick_file(fs)["file_id"] == "2"


class FakeClient:
    def __init__(self, sizes):
        self.sizes = sizes

    def size(self, fid):
        return self.sizes[fid]


def test_pick_greenbook_unnamed_by_size():
    fs = [{"file_id": "a", "name": "20120604114441652.hwp", "ext": "hwp"},
          {"file_id": "b", "name": "20120604114451682.hwp", "ext": "hwp"}]
    assert cp.pick_greenbook(FakeClient({"a": 343552, "b": 22016}), fs)["file_id"] == "a"
    assert cp.pick_greenbook(FakeClient({"a": 32768, "b": 22016}), fs) is None   # 한 장짜리 보도참고


def _hwpx(paras):
    body = "".join(f'<hp:p id="{i}"><hp:run><hp:t>{p}</hp:t></hp:run></hp:p>' for i, p in enumerate(paras))
    xml = f'<?xml version="1.0"?><hs:sec xmlns:hp="x" xmlns:hs="y">{body}</hs:sec>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/hwp+zip")
        z.writestr("Contents/section0.xml", xml)
    return buf.getvalue()


def test_hwpx_bullets_and_headings():
    raw = _hwpx(["Ⅰ. 최근 경제동향", "□ 최근 우리 경제는 내수 개선과 수출 호조로 회복 흐름을 이어가고 있음",
                 "ㅇ 10월 광공업생산은 반도체 등이 늘어 전월대비 1.2% 증가", "123 456 7.8",
                 "&lt;참고&gt; 소비자물가 상승률은 2.4%로 전월과 같은 수준"])
    out = cp.extract_paras(raw, "hwpx")
    assert out == ["최근 우리 경제는 내수 개선과 수출 호조로 회복 흐름을 이어가고 있음.",
                   "10월 광공업생산은 반도체 등이 늘어 전월대비 1.2% 증가.",
                   "소비자물가 상승률은 2.4%로 전월과 같은 수준."]


def test_pdf_wrapped_lines():
    lines = ["Ⅱ. 부문별 동향", "□ 최근 우리 경제는 내수 개선과 수출 호조로 경기 회복 흐름이",
             "이어지고 있으나 고용 애로와 불확실성이 상존", "○ 10월 광공업생산은 반도체 등이 늘어 전월대비 1.2% 증가",
             "123  456  789  1.2  3.4", "- 서비스업생산은 숙박·음식점 등이 줄어 0.3% 감소"]
    assert cp.bulletize(lines, wrapped=True) == [
        "최근 우리 경제는 내수 개선과 수출 호조로 경기 회복 흐름이 이어지고 있으나 고용 애로와 불확실성이 상존.",
        "10월 광공업생산은 반도체 등이 늘어 전월대비 1.2% 증가.",
        "서비스업생산은 숙박·음식점 등이 줄어 0.3% 감소."]


def test_looks_greenbook():
    words = ["광공업생산 증가", "소비자물가 상승", "취업자 증가", "수출 증가", "설비투자 감소"]
    assert cp.looks_greenbook([w + " 문장입니다" for w in words] * 6)
    assert not cp.looks_greenbook(["회의를 개최하였다"] * 40)


def test_month_ranges():
    r = list(cp.month_ranges("2024-01-15", "2024-03-10"))
    assert r == [("2024-01", "2024-01-15", "2024-01-31"), ("2024-02", "2024-02-01", "2024-02-29"),
                 ("2024-03", "2024-03-01", "2024-03-10")]


def test_doc_sentences_report_style():
    paras = cp.bulletize(["Ⅰ. 총평", "□ 최근 우리 경제는 내수 개선과 수출 호조로 경기 회복 흐름을 이어가고 있음",
                          "◇ 생산", "○ 10월 광공업생산은 반도체 등이 늘어 전월대비 1.2% 증가하였다. 다만 서비스업생산은 0.3% 감소",
                          "○ 소비자물가는 석유류 가격 하락으로 전년동월대비 2.1% 상승",
                          "※ 자세한 내용은 홈페이지 참고", "고용률 : 62.1%"], wrapped=False)
    doc = {"nttId": "kr1-2", "title": "[보도참고] 2026년 11월 최근 경제동향", "reg": "2026-11-13", "pages": [paras],
           "source": "greenbook", "dept": "재정경제부", "license": "KOGL-1"}
    rows = cp.doc_sentences(doc)
    assert [r["text"] for r in rows] == [
        "최근 우리 경제는 내수 개선과 수출 호조로 경기 회복 흐름을 이어가고 있음.",
        "10월 광공업생산은 반도체 등이 늘어 전월대비 1.2% 증가하였다.",
        "다만 서비스업생산은 0.3% 감소.",
        "소비자물가는 석유류 가격 하락으로 전년동월대비 2.1% 상승."]
    assert rows[1]["heading"] == "생산" and rows[0]["license"] == "KOGL-1" and rows[0]["year"] == 2026


class MockClient:
    """목록 1쪽 + 화면 1개 + hwpx 첨부로 그린북 흐름 전체를 돌린다."""

    def __init__(self):
        lines = ["□ 최근 우리 경제는 회복 흐름", *[f"○ {w} 항목 {i}번 문장은 전월대비 증가" for i in range(8)
                                               for w in cp.GREEN_WORDS[:5]]]
        self.raw = _hwpx(lines)

    def html(self, path, use_cache=True):
        if "pressReleaseList" in path:
            return LIST_HTML if "pageIndex=1&" in path else "<html></html>"
        return VIEW_HTML.replace("2026년 11월 최근경제동향.pdf", "2026년 11월 최근경제동향.hwpx")

    def file(self, fid):
        return self.raw

    def size(self, fid):
        return len(self.raw)


def test_collect_greenbook_flow():
    docs = cp.collect_greenbook(MockClient(), "2026-01-01", "2026-12-08")
    assert len(docs) == 1
    d = docs[0]
    assert d["nttId"] == "kr156789113-198589473" and d["reg"] == "2026-11-13" and d["license"] == "KOGL-1+KOGL-AI"
    assert len(cp.doc_sentences(d)) == 41   # 첫 줄 "…회복 흐름"도 보고서식 종결


def test_fix_surrogates():
    pair = "😀"          # 짝이 맞는 서로게이트 (😀)
    assert cp.fix_surrogates("가" + pair + "나\udc80다") == "가😀나다"
    assert cp.bulletize(["□ 소비자물가는 전월대비\udc80 0.2% 상승하였다"], wrapped=False) == ["소비자물가는 전월대비 0.2% 상승하였다."]


def test_inline_pua_bullets_and_sources():
    lines = ["자료 : 한국석�공사 \U000f02b5 12월 국제원자재는 비철금속 가격상승에 따라 전월에 비해 상승 ▪ 전기동과 아연은 하락한 반면 니켈은 상승",
             "* 자료: 통계청(고용동향)", "주:3｣ M2(광의통화)＝M1＋기간물 예적금"]
    out = cp.bulletize(lines, wrapped=True)
    assert out == ["12월 국제원자재는 비철금속 가격상승에 따라 전월에 비해 상승.", "전기동과 아연은 하락한 반면 니켈은 상승."]


def test_trailing_paren_end_and_scrambled():
    doc = {"nttId": "x-1", "title": "t", "reg": "2018-11-09", "source": "greenbook", "license": "KOGL-1",
           "pages": [["취업자수는 증가(ʼ17.9월: 9.2 → ʼ18.9월: 8.8%).",
                      "수출이 개월 연속 증가세를 지속하고 아세안 수출이 호조를 보였으나 수출은5 , EU對中 對 對美 對․ 소폭 감소."]]}
    rows = cp.doc_sentences(doc)
    assert [r["text"] for r in rows] == ["취업자수는 증가(ʼ17.9월: 9.2 → ʼ18.9월: 8.8%)."]
    assert rows[0]["econ"] >= 1


def test_inline_bullets_in_saved_paragraphs():
    doc = {"nttId": "x-2", "title": "t", "reg": "2023-06-16", "source": "greenbook", "license": "KOGL-1",
           "pages": [["￾ ʼ23.5월 소비자물가는 상승폭 축소, 농산물･석유류 제외지수는 4.3% 상승 ￾ ʼ23.5월 중 금융시장은 주가 상승.",
                      "문화행사 추진 ‣체육쿠폰 재개와 연계하여 생활체육 활성화 캠페인 추진."]]}
    texts = [r["text"] for r in cp.doc_sentences(doc)]
    assert "ʼ23.5월 소비자물가는 상승폭 축소, 농산물･석유류 제외지수는 4.3% 상승" in texts
    assert "ʼ23.5월 중 금융시장은 주가 상승." in texts
    assert "체육쿠폰 재개와 연계하여 생활체육 활성화 캠페인 추진." in texts


def test_econ_vars_excludes_weak():
    assert cp.econ_vars("투자자들이 몰리며 투자 협약을 맺었다.") == 0
    assert cp.econ_vars("경기도는 지역 일자리 사업을 추진했다.") == 0
    assert cp.econ_vars("설비투자가 늘고 경기 회복세가 이어졌다.") == 2
    assert cp.econ_vars("경기 둔화 우려로 주가가 하락했다.") == 2
