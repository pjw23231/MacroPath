"""MacroPath Research Platform — 거시경제 지식 분석 화면.

실행:  streamlit run apps/macropath_platform.py
준비:  pip install plotly            (그래프 그리기)
       python -m macropath.build --model auto   (artifacts/ 생성, 이미 했다면 생략)

기존 화면(apps/dashboard.py, apps/dashboard_original.py)은 그대로 두고, 같은 결과 파일을 다른 방식으로 보여 준다.
화면의 순서는 하나의 질문 흐름을 따른다.
  무슨 일이 일어날까 → 모델은 어떻게 읽었나 → 무엇이 움직이나 → 왜 그런가 → 근거는 무엇인가 → 얼마나 믿을 수 있나
"""
from __future__ import annotations

import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from macropath.build import EXAMPLES, best_run  # noqa: E402
from macropath.scenario import KO_DIR, CausalGraph, generate  # noqa: E402
from macropath.silver import label_sentence  # noqa: E402
from macropath.silver_v31 import label_sentence as label_v31  # noqa: E402
from macropath.sector_view import outlook as sector_outlook  # noqa: E402

ART = ROOT / "artifacts"
BOK_VIEW = "https://www.bok.or.kr/portal/bbs/B0000245/view.do?nttId={}&menuNo=200789"
CORPUS = {"docs": 569, "sentences": 66201, "span": "1999–2026"}   # README 1절 데이터 규모

st.set_page_config(page_title="MacroPath · Research Platform", page_icon="◆", layout="wide",
                   initial_sidebar_state="expanded")

# =====================================================================================
# 디자인 토큰
# =====================================================================================
THEMES = {
    "dark": dict(bg="#0B1120", panel="#151E2E", raised="#1B2638", line="#243047", line2="#334155",
                 text="#E5EAF2", text2="#CBD5E1", muted="#94A3B8", faint="#64748B",
                 primary="#2563EB", sky="#38BDF8", up="#F87171", down="#60A5FA", amber="#F59E0B",
                 hl="rgba(245,158,11,.22)", node="#1B2638"),
    "light": dict(bg="#F4F6FA", panel="#FFFFFF", raised="#F1F4F9", line="#E2E8F0", line2="#CBD5E1",
                  text="#0F172A", text2="#334155", muted="#64748B", faint="#94A3B8",
                  primary="#2563EB", sky="#0284C7", up="#DC2626", down="#2563EB", amber="#D97706",
                  hl="rgba(217,119,6,.16)", node="#FFFFFF"),
}
DIR_KO = {"UP": "상승", "DOWN": "하락", "FLAT": "변화 작음", "MIXED": "방향 엇갈림", None: "방향 없음"}
ARROW = {"UP": "▲", "DOWN": "▼", "FLAT": "–", "MIXED": "⇅", None: "·"}
MOD_KO = {"FACT": "사실", "FORECAST": "전망", "CONDITION": "조건", "OTHER": "기타"}
MOD_DESC = {"FACT": "이미 일어난 일을 전한다", "FORECAST": "앞으로의 움직임을 예상한다",
            "CONDITION": "'~할 경우'처럼 조건을 건다", "OTHER": "평가·의견 등 그 밖의 문장"}
VERDICT = {"긍정": "UP", "부정": "DOWN", "중립": "FLAT", "엇갈림 (경로에 따라 반대)": "MIXED"}
VERDICT_SHORT = {"긍정": "긍정", "부정": "부정", "중립": "중립", "엇갈림 (경로에 따라 반대)": "엇갈림"}
CONF_N = {"높음": 3, "중간": 2, "낮음": 1}
# README '교과서 비교'에서 원문을 다시 읽고 정리한 부호 불일치의 원인
MISMATCH_NOTE = {
    ("시장금리", "소비"): "\"금리상승으로 … 소비 개선세를 약화\"처럼 방향이 두 번 뒤집히는 표현에서 '개선'·'회복'만 읽어 "
                       "상승으로 처리한 문장이 많다. 실제로 반대 경로(이자소득 감소 → 소비 감소)를 말한 문장은 일부다.",
    ("시장금리", "가계부채"): "\"대출금리는 … 가계대출과 기업대출 모두 상승\"에서 '가계대출 금리'의 '가계대출'을 가계부채로 "
                         "따로 읽었다. 정답 검수 때 여러 번 고친 유형과 같다.",
}
FLOW = [  # (번호, 단계, 질문, 답하는 화면)
    ("1", "경제 상황 입력", "무슨 일이 일어날까", "scenario"),
    ("2", "자연어처리 분석", "모델은 문장을 어떻게 읽었나", "analyzer"),
    ("3", "경제 충격 전달", "어떤 변수가 움직이나", "scenario"),
    ("4", "인과 그래프 탐색", "왜 그런 결과가 나오나", "graph"),
    ("5", "의사록 원문 확인", "실제 근거는 무엇인가", "graph"),
    ("6", "신뢰성 확인", "얼마나 믿을 수 있나", "theory"),
]
PAGES = {
    "overview": ("Overview", "MacroPath가 무엇을 하는지", []),
    "scenario": ("시나리오 분석", "무슨 일이 일어나고 무엇이 움직이나", ["1", "2", "3", "4", "5", "6"]),
    "graph": ("인과 그래프", "왜 그런가, 근거는 무엇인가", ["4", "5"]),
    "theory": ("이론 비교", "경제학과 얼마나 맞나", ["6"]),
    "lab": ("실험 결과", "모델을 얼마나 믿을 수 있나", ["6"]),
    "analyzer": ("문장 분석기", "모델은 문장을 어떻게 읽나", ["2"]),
}

# ---------- 상태 ----------
for k, v in {"page": "overview", "theme": "dark", "q": EXAMPLES[3], "sent": "기준금리 상승으로 소비와 투자가 감소할 것으로 전망된다",
             "g_focus": "시장금리", "g_edge": None}.items():
    st.session_state.setdefault(k, v)
T = THEMES[st.session_state.theme]


def go_page(page, **kw):
    st.session_state.page = page
    for k, v in kw.items():
        st.session_state[k] = v


def H(s: str):
    """HTML 조각을 그린다. 빈 줄이 있으면 마크다운으로 바뀌므로 줄바꿈을 모두 지운다."""
    st.markdown(re.sub(r"\n\s*", "", s), unsafe_allow_html=True)


def esc(s) -> str:
    return html.escape(str(s))


def dcol(d) -> str:
    return {"UP": T["up"], "DOWN": T["down"], "MIXED": T["amber"]}.get(d, T["muted"])


# =====================================================================================
# 스타일
# =====================================================================================
H(f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css">
<style>
:root{{--bg:{T['bg']};--panel:{T['panel']};--raised:{T['raised']};--line:{T['line']};--line2:{T['line2']};
--text:{T['text']};--text2:{T['text2']};--muted:{T['muted']};--faint:{T['faint']};--primary:{T['primary']};
--sky:{T['sky']};--up:{T['up']};--down:{T['down']};--amber:{T['amber']};--hl:{T['hl']};
--sans:"Inter","Pretendard Variable",Pretendard,-apple-system,"Malgun Gothic",sans-serif;
--mono:"IBM Plex Mono",ui-monospace,"Pretendard Variable",monospace}}
html,body,.stApp,.stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]){{font-family:var(--sans)}}
.stApp .mono,.stApp .kpi .v,.stApp .sb-set{{font-family:var(--mono)!important}}
.stApp{{background:var(--bg);color:var(--text);word-break:keep-all}}
.stApp [data-testid="stHeader"]{{background:transparent}}
.stApp [data-testid="stToolbar"]{{color:var(--muted)}}
.block-container{{padding-top:2rem;padding-bottom:4rem;max-width:1320px}}
.stApp p,.stApp li,.stApp label,.stApp [data-testid="stWidgetLabel"] p,.stApp [data-testid="stMarkdownContainer"]{{color:var(--text)}}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p{{color:var(--muted)}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{{color:var(--text);letter-spacing:-.01em}}
.stApp a{{color:var(--sky)}}
.stApp code{{background:var(--raised);color:var(--text2)}}
section[data-testid="stSidebar"]{{background:var(--panel);border-right:1px solid var(--line)}}
section[data-testid="stSidebar"] .block-container,section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{{padding-top:1.2rem}}
/* 입력 위젯 */
.stApp [data-testid="stTextInputRootElement"],.stApp [data-testid="stTextAreaRootElement"],.stApp [data-baseweb="input"],.stApp [data-baseweb="base-input"],.stApp [data-baseweb="textarea"],.stApp [data-baseweb="select"]>div{{
  background:var(--raised)!important;border-color:var(--line2)!important;border-radius:10px!important}}
.stApp input,.stApp textarea{{color:var(--text)!important;-webkit-text-fill-color:var(--text)!important;background:transparent!important}}
.stApp input::placeholder,.stApp textarea::placeholder{{color:var(--faint)!important;-webkit-text-fill-color:var(--faint)!important}}
.stApp [data-baseweb="select"] *{{color:var(--text)}}
.stApp [data-baseweb="select"] svg{{fill:var(--muted)}}
[data-baseweb="popover"] ul,[data-baseweb="popover"] li,[data-baseweb="menu"]{{background:var(--panel)!important;color:var(--text)!important}}
[data-baseweb="popover"] li:hover{{background:var(--raised)!important}}
/* 버튼 */
.stApp button[kind="secondary"],.stApp button[data-testid="stBaseButton-secondary"]{{background:var(--raised);color:var(--text2);border:1px solid var(--line2);border-radius:10px}}
.stApp button[kind="secondary"]:hover,.stApp button[data-testid="stBaseButton-secondary"]:hover{{border-color:var(--sky);color:var(--text)}}
.stApp button[kind="primary"],.stApp button[data-testid="stBaseButton-primary"],
.stApp button[kind="primaryFormSubmit"],.stApp button[data-testid="stBaseButton-primaryFormSubmit"]{{background:var(--primary);border:1px solid var(--primary);color:#fff;border-radius:10px;font-weight:600}}
.stApp button p{{color:inherit}}
/* 사이드바 내비게이션 */
section[data-testid="stSidebar"] .stButton button{{justify-content:flex-start;text-align:left;border-radius:8px;padding:.45rem .8rem;min-height:2.3rem}}
section[data-testid="stSidebar"] .stButton button>div{{justify-content:flex-start}}
section[data-testid="stSidebar"] .stButton button[kind="secondary"],section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]{{background:transparent;border-color:transparent;color:var(--text2)}}
section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]:hover{{background:var(--raised);border-color:transparent}}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{{gap:.35rem}}
/* 알약·구간 선택 */
.stApp [data-testid="stButtonGroup"] button{{background:var(--raised);color:var(--text2);border:1px solid var(--line2)}}
.stApp [data-testid="stButtonGroup"] button[kind$="Active"],.stApp [data-testid="stButtonGroup"] button[data-testid$="Active"]{{background:var(--primary);border-color:var(--primary);color:#fff}}
/* 펼침·탭 */
.stApp [data-testid="stExpander"] details{{background:var(--panel);border:1px solid var(--line);border-radius:12px}}
.stApp [data-testid="stExpander"] summary,.stApp [data-testid="stExpander"] summary *{{color:var(--text2)}}
.stApp [data-testid="stExpander"] summary:hover *{{color:var(--text)}}
.stApp .stTabs [data-baseweb="tab-list"]{{gap:.3rem;border-bottom:1px solid var(--line)}}
.stApp .stTabs [data-baseweb="tab"]{{background:transparent}}
.stApp .stTabs [data-baseweb="tab"] p{{color:var(--muted)}}
.stApp .stTabs [aria-selected="true"] p{{color:var(--text);font-weight:600}}
.stApp .stTabs [data-baseweb="tab-highlight"]{{background:var(--sky)}}
.stApp .stTabs [data-baseweb="tab-border"]{{background:var(--line)}}
.stApp [data-testid="stSlider"] [data-testid="stTickBarMin"],.stApp [data-testid="stSlider"] [data-testid="stTickBarMax"]{{color:var(--faint)}}
.stApp [data-testid="stForm"]{{border:none;padding:0}}
.stApp hr{{border-color:var(--line)}}
/* ---------- 구성 요소 ---------- */
.brand{{font-size:1.25rem;font-weight:700;color:var(--text);letter-spacing:-.02em}}
.brand{{margin:0 .2rem 1rem}}
.brand small{{display:block;font-size:.74rem;font-weight:500;color:var(--muted);letter-spacing:0;margin-top:.15rem}}
.navq{{font-size:.78rem;color:var(--muted);line-height:1.5;margin:.2rem .2rem .4rem;padding:.55rem .7rem;border-left:2px solid var(--sky);background:var(--raised);border-radius:0 8px 8px 0}}
.navq b{{display:block;color:var(--text);font-size:.86rem;font-weight:600}}
.sb-h{{font-size:.78rem;color:var(--muted);margin:1.1rem .2rem .5rem;font-weight:600;padding-top:.9rem;border-top:1px solid var(--line)}}
.sb-set{{font-family:var(--mono);font-size:.74rem;color:var(--muted);margin:.1rem .2rem .3rem;line-height:1.6}}
.ph{{margin:0 0 1.1rem}}
.ph h1{{font-size:1.85rem;font-weight:700;margin:0 0 .3rem;letter-spacing:-.025em;color:var(--text);padding:0}}
.ph p{{color:var(--muted);font-size:.98rem;margin:0;max-width:70ch;line-height:1.6}}
.rail{{display:flex;gap:0;margin:0 0 1.4rem;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--panel)}}
.rail div{{flex:1;padding:.55rem .75rem;font-size:.78rem;color:var(--faint);border-right:1px solid var(--line);line-height:1.35}}
.rail div:last-child{{border-right:none}}
.rail div b{{display:block;font-weight:600;font-size:.82rem;color:var(--muted)}}
.rail div.on{{background:var(--raised);color:var(--text2);box-shadow:inset 0 -2px 0 var(--sky)}}
.rail div.on b{{color:var(--text)}}
.rail i{{font-style:normal;font-family:var(--mono);margin-right:.35rem;color:var(--faint)}}
.rail div.on i{{color:var(--sky)}}
.stApp [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .ch),
.stApp [data-testid="stVerticalBlock"][class*="border"]:has(.ch){{background:var(--panel);border:1px solid var(--line)!important;border-radius:12px}}
.ch{{padding:.25rem .2rem 0}}
.ch h3{{font-size:1.02rem;font-weight:600;margin:0 0 .15rem;padding:0;color:var(--text)}}
.ch .sub{{font-size:.84rem;color:var(--muted);margin:0;line-height:1.55}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:1.05rem 1.2rem;margin:0 0 .9rem}}
.panel h3{{font-size:1.02rem;font-weight:600;margin:0 0 .15rem;padding:0;color:var(--text)}}
.panel .sub{{font-size:.84rem;color:var(--muted);margin:0 0 .7rem;line-height:1.55}}
.step{{display:flex;align-items:baseline;gap:.6rem;margin:1.5rem 0 .6rem}}
.step .n{{font-family:var(--mono);font-size:.8rem;color:var(--sky);border:1px solid var(--line2);border-radius:6px;padding:.05rem .4rem}}
.step .t{{font-size:1.18rem;font-weight:650;color:var(--text);letter-spacing:-.015em}}
.step .q{{font-size:.88rem;color:var(--muted)}}
.kpis{{display:grid;grid-template-columns:repeat(var(--cols,4),minmax(0,1fr));gap:.7rem;margin:0 0 1rem}}
@media (max-width:900px){{.kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
.kpi{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:.85rem 1rem}}
.kpi .l{{font-size:.8rem;color:var(--muted)}}
.kpi .v{{font-family:var(--mono);font-size:1.9rem;font-weight:600;color:var(--sky);line-height:1.15;margin-top:.15rem;letter-spacing:-.02em}}
.kpi .v small{{font-family:var(--sans);font-size:.95rem;font-weight:500;color:var(--text2);margin-left:.2rem}}
.kpi .s{{font-size:.76rem;color:var(--faint);margin-top:.15rem}}
.kpi .v.t{{font-family:var(--sans);font-size:1.45rem;font-weight:700}}
.mono{{font-family:var(--mono)}}
.up{{color:var(--up)}} .down{{color:var(--down)}} .mixed{{color:var(--amber)}} .flat{{color:var(--muted)}}
.tag{{display:inline-block;font-size:.74rem;padding:.08rem .45rem;border-radius:6px;border:1px solid var(--line2);color:var(--text2);margin-right:.3rem;white-space:nowrap}}
.tag.up{{border-color:var(--up);color:var(--up)}} .tag.down{{border-color:var(--down);color:var(--down)}}
.tag.amber{{border-color:var(--amber);color:var(--amber)}} .tag.sky{{border-color:var(--sky);color:var(--sky)}}
.ribbon{{display:flex;flex-wrap:wrap;align-items:center;row-gap:.45rem;margin:.3rem 0}}
.node{{display:inline-flex;align-items:center;gap:.35rem;padding:.32rem .7rem;border-radius:8px;border:1.5px solid currentColor;background:var(--raised);font-weight:600;font-size:.95rem}}
.node.sm{{font-size:.84rem;padding:.2rem .55rem;border-width:1px}}
.arr{{color:var(--faint);margin:0 .4rem;font-size:.9rem}}
.ev{{border-left:2px solid var(--line2);padding:.35rem .9rem;margin:.55rem 0;font-size:.93rem;line-height:1.65;color:var(--text)}}
.ev .m{{font-size:.76rem;color:var(--muted);margin-bottom:.1rem}}
.ev .m a{{margin-left:.4rem}}
.ev.neg{{border-left-color:var(--amber)}}
.edge-h{{display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;margin:0 0 .3rem}}
.edge-h .e{{font-weight:650;font-size:1rem;color:var(--text)}}
.meter{{height:6px;background:var(--raised);border-radius:4px;overflow:hidden;margin:.25rem 0 .1rem}}
.meter span{{display:block;height:100%;border-radius:4px}}
.callout{{border:1px solid var(--amber);background:var(--hl);border-radius:12px;padding:.8rem 1rem;margin:.6rem 0}}
.callout b{{color:var(--text)}}
.callout p{{margin:.2rem 0 0;color:var(--text2);font-size:.9rem;line-height:1.55}}
.note{{font-size:.8rem;color:var(--faint);line-height:1.55;margin:.3rem 0 .2rem}}
.sent{{font-size:1.12rem;line-height:2.1;color:var(--text);padding:.2rem 0 .4rem}}
.sent .v{{background:var(--hl);border-radius:4px;padding:.05rem .15rem;box-shadow:inset 0 -2px 0 var(--amber)}}
.sent .d.up{{color:var(--up);font-weight:600}} .sent .d.down{{color:var(--down);font-weight:600}}
.sent sub{{font-family:var(--mono);font-size:.68rem;margin-left:.15rem;color:var(--muted)}}
.mod{{display:flex;gap:.5rem;flex-wrap:wrap}}
.mod div{{flex:1;min-width:120px;border:1px solid var(--line);border-radius:10px;padding:.5rem .7rem;color:var(--faint);font-size:.78rem}}
.mod div b{{display:block;font-size:.95rem;color:var(--muted);font-weight:600}}
.mod div.on{{border-color:var(--sky);background:var(--raised);color:var(--text2)}}
.mod div.on b{{color:var(--sky)}}
.lb{{margin:.1rem 0 .85rem}}
.lb .r{{display:flex;justify-content:space-between;align-items:baseline;font-size:.92rem;color:var(--text2);margin-bottom:.3rem}}
.lb .r i{{font-style:normal;font-family:var(--mono);color:var(--faint);margin-right:.7rem;font-size:.8rem}}
.lb .r b{{font-family:var(--mono);font-weight:600;color:var(--text)}}
.lb .r b small{{color:var(--faint);font-weight:400;margin-left:.3rem}}
.lb .bar{{height:10px;background:var(--raised);border-radius:5px;overflow:hidden}}
.lb .bar span{{display:block;height:100%;background:var(--line2);border-radius:5px}}
.lb.top .bar span{{background:var(--sky)}}
table.t{{width:100%;border-collapse:collapse;font-size:.88rem;border:none!important}}
table.t th,table.t td{{border-left:none!important;border-right:none!important;border-top:none!important}}
table.t td:first-child,table.t td:nth-child(6){{white-space:nowrap}}
table.t th{{text-align:left;font-weight:500;color:var(--muted);font-size:.78rem;padding:.45rem .6rem;border-bottom:1px solid var(--line)}}
table.t td{{padding:.5rem .6rem;border-bottom:1px solid var(--line);color:var(--text2);vertical-align:middle}}
table.t td.n{{font-family:var(--mono);text-align:right}}
table.t tr.bad td{{background:var(--hl)}}
.flow{{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.55rem;margin:.2rem 0 .6rem}}
@media (max-width:1000px){{.flow{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
.flow div{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:.8rem .85rem;position:relative}}
.flow div i{{font-style:normal;font-family:var(--mono);font-size:.78rem;color:var(--sky)}}
.flow div b{{display:block;font-size:.95rem;color:var(--text);margin:.2rem 0 .15rem;font-weight:600}}
.flow div span{{font-size:.8rem;color:var(--muted);line-height:1.45}}
.hero{{display:grid;grid-template-columns:1.25fr 1fr;gap:1.6rem;align-items:center;margin:.2rem 0 1.4rem}}
@media (max-width:1000px){{.hero{{grid-template-columns:1fr}}}}
.hero h1{{font-size:2.15rem;line-height:1.25;font-weight:700;letter-spacing:-.03em;margin:0 0 .6rem;padding:0;color:var(--text)}}
.hero p{{font-size:1rem;color:var(--text2);line-height:1.7;margin:0;max-width:58ch}}
.hero .by{{font-size:.82rem;color:var(--faint);margin-top:.8rem}}
.find{{border-top:1px solid var(--line);padding:.8rem 0 .2rem}}
.find b{{display:block;color:var(--text);font-size:.98rem;margin-bottom:.2rem;font-weight:600}}
.find span{{color:var(--muted);font-size:.88rem;line-height:1.6}}
.legend{{display:flex;flex-wrap:wrap;gap:1rem;font-size:.8rem;color:var(--muted);margin:.1rem 0 .4rem}}
.legend span::before{{content:"";display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:.4rem;vertical-align:middle;background:var(--c)}}
</style>""")


# =====================================================================================
# 데이터
# =====================================================================================
@st.cache_data
def load_json(name):
    p = ART / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def load_pipeline():
    try:
        from macropath.infer import Pipeline
        m1, m2, m3 = best_run("m1", "micro_f1"), best_run("m2", "macro_f1"), best_run("m3", "macro_f1")
        return Pipeline(m1, m2, m3) if m1 else None
    except Exception:  # noqa: BLE001
        return None


def read_v3(text):
    """최종 읽기: 규칙 v3.1로 변수·방향·관계를 찾고, M4가 있으면 언급마다 의미(sem)를 붙인다."""
    rec = label_v31(text) | {"reader": "v3"}
    sem = load_semantics()
    if sem is not None:
        for m, p in zip(rec["mentions"], sem(text, rec["mentions"])):
            m["sem"] = p
    return rec


@st.cache_resource
def load_semantics(name=None):
    """M4(언급 의미): 저장된 모델이 있으면 쓴다 (experiments_m4_export/).
    name이 없으면 G-dev 점수가 가장 높은 모델(앱 기본), 있으면 그 폴더의 모델."""
    try:
        from macropath.m4 import EXPORT, Semantics
        return Semantics(EXPORT / name if name else None)
    except Exception:  # noqa: BLE001
        return None


M4_LABEL = {"tfidf_lr": "TF-IDF · 통계", "transformer_bpe_mlm": "Transformer+MLM · 신경망"}


def m4_choices():
    """저장된 M4 모델 목록 [(폴더 이름, 화면 이름, G-dev 점수)]. 신경망은 PyTorch가 있을 때만."""
    try:
        from macropath.m4 import EXPORT
    except Exception:  # noqa: BLE001
        return []
    out = []
    for mp in sorted(EXPORT.glob("*/meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("cls") == "nn":
            try:
                import torch  # noqa: F401
            except Exception:  # noqa: BLE001
                continue
        out.append((mp.parent.name, M4_LABEL.get(meta["model"], meta["model"]), meta["val"]["mean_f1"]))
    return out


ASPECT_READ = {"변화율": "오르내리는 속도·폭", "추세": "오르내림의 흐름", "압력·부담": "압력·부담", "기대·전망치": "기대·전망 자체",
               "격차": "차이·격차", "변동성": "출렁임", "수준": "수준(값 자체)", "해당없음": "정책·사건"}
FACT_READ = {"실현": "실제로 일어남", "전망": "앞으로의 전망", "조건": "가정(~할 경우)",
             "불확실": "기대·가능성 단계(아직 일어나지 않음)", "부정": "일어나지 않음"}


def _ga(w):
    """받침에 맞춰 '이/가'를 붙인다 (괄호·기호는 건너뛰고 마지막 한글로 판단)."""
    for ch in reversed(w):
        if "가" <= ch <= "힣":
            return w + ("이" if (ord(ch) - 0xAC00) % 28 else "가")
    return w + "이"


def _sem_reading(m, p):
    """언급 하나의 의미를 한 줄로 풀어 쓴다."""
    a, d, f = p["aspect"], p["dir"], p["fact"]
    if a == "해당없음":
        act = {"상승": "올리는 조치", "하락": "내리는 조치", "유지": "그대로 두는 조치"}.get(d, "정책·사건")
        what = f"정책·사건 — {act}"
    elif a in ("변화율", "추세") and d == "하락":
        what = f"{_ga(ASPECT_READ[a])} 줄었다 — 값 자체가 내려간 것은 아니다"
    elif a in ("변화율", "추세") and d == "상승":
        what = f"{_ga(ASPECT_READ[a])} 커졌다"
    elif d in ("상승", "하락"):
        what = f"{_ga(ASPECT_READ.get(a, a))} {'올랐다' if d == '상승' else '내렸다'}"
    elif d == "유지":
        what = f"{_ga(ASPECT_READ.get(a, a))} 그대로다"
    else:
        what = f"{ASPECT_READ.get(a, a)} — 방향은 말하지 않음"
    return what if f == "실현" else f"{what} · 단, {FACT_READ.get(f, f)}"


def sem_panel(text, rec, name=None):
    """M4 · 언급 의미: 같은 '하락'이라도 수준인지 속도인지, 실제인지 기대인지 가른다."""
    sem = load_semantics(name)
    if sem is None:
        H('<div class="panel"><h3>M4 · 언급 의미</h3><div class="note">저장된 M4 모델이 없습니다. '
          '<code>python -m macropath.m4 --export transformer_bpe_mlm</code>를 실행하면 이 단계가 켜집니다.</div></div>')
        return
    ps = sem(text, rec["mentions"])
    rows = "".join(
        f'<div style="margin:.35rem 0"><span class="v">{esc(text[m["s"]:m["e"]])}</span> '
        f'<span class="tag">{esc(p["aspect"])}</span><span class="tag {DIR_CLS.get(p["dir"], "")}">{esc(p["dir"])}</span>'
        f'<span class="tag">{esc(p["fact"])}</span><span class="note" style="margin-left:.3rem">{esc(_sem_reading(m, p))}</span></div>'
        for m, p in zip(rec["mentions"], ps)) or '<div class="note">찾은 변수 없음</div>'
    H(f'<div class="panel"><h3>M4 · 언급 의미</h3><div class="sub">찾은 변수마다 측면(수준·속도·추세·압력·기대)과 사실성(실제·전망·가정)을 고른다. '
      f'"상승세 둔화"와 "하락", "인하 기대"와 "인하"를 여기서 구분한다. (모델: {esc(sem.meta["model"])})</div>{rows}</div>')


def sem_caution(text, rec, parsed):
    """시나리오 입력의 시작 변수를 M4가 '수준이 아님'이나 '일어나지 않음'으로 읽으면, 그래프 경로를 그대로 믿지 말라고 알린다.
    인과 그래프는 수준의 오르내림을 다루므로 '상승세 둔화'를 '하락'처럼 퍼뜨리면 과장된다."""
    from macropath.silver import node_name
    for m in rec["mentions"]:
        p = m.get("sem")
        if not p or node_name(m["var"], m.get("region", "국내")) != parsed["start"]:
            continue
        end = m["de"] if m.get("de") and m["de"] > m["e"] else m["e"]
        surf = text[m["s"]:end]
        if p["fact"] == "부정":
            st.session_state["_sem_warn"] = True
            H(f'<div class="callout"><b>M4: "{esc(surf)}"는 일어나지 않은 일로 읽힙니다</b>'
              f'<p>아래 경로는 {esc(_ga(parsed["start"]))} 실제로 {esc(KO_DIR[parsed["dir"]])}한 경우를 가정한 것입니다.</p></div>')
        elif p["aspect"] not in ("수준", "해당없음"):
            st.session_state["_sem_warn"] = True
            H(f'<div class="callout"><b>M4: "{esc(surf)}"는 {esc(parsed["start"])} 수준이 아니라 {esc(ASPECT_READ.get(p["aspect"], p["aspect"]))}에 대한 말입니다</b>'
              f'<p>{esc(_sem_reading(m, p))}. 인과 그래프는 수준의 오르내림으로 배운 관계라, 아래 경로는 '
              f'{esc(parsed["start"])} 수준이 {esc(KO_DIR[parsed["dir"]])}할 때의 영향입니다. 실제 영향은 이보다 약하거나 방향이 다를 수 있습니다.</p></div>')
        elif p["fact"] in ("전망", "조건", "불확실"):
            H(f'<div class="note">M4: "{esc(surf)}"는 {esc(FACT_READ[p["fact"]])} 단계로 읽었습니다. 아래 경로는 그 일이 실제로 일어날 때의 영향입니다.</div>')
        return


@st.cache_data
def experiment_count():
    n = 0
    for d in ("experiments", "experiments_ablation"):
        n += sum(1 for p in (ROOT / d).glob("*/metrics.json") if "_speed" not in p.parent.name)
    return n


@st.cache_data
def gold_count():
    p = ROOT / "data" / "gold" / "gold.jsonl"
    return sum(1 for ln in p.open(encoding="utf-8") if ln.strip()) if p.exists() else 380


@st.cache_data
def results_table():
    p = ART / "results.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype=str)
    if "gold" not in df.columns and "gold_test" in df.columns:   # report.py가 gold를 dev/test로 나눈 뒤의 형식
        df["gold"] = df["gold_test"]

    def split(v):
        if not isinstance(v, str) or "±" not in v:
            return (None, None)
        a, b = v.split("±")
        return float(a), float(b)
    for c in ("val", "test", "holdout", "gold"):
        df[c + "_m"] = df[c].map(lambda v: split(v)[0])
        df[c + "_s"] = df[c].map(lambda v: split(v)[1])
    return df


@st.cache_data
def holdout_matrix():
    """report.md의 RQ3 표(실험 × 사전에서 뺀 표현)를 설정별 시드 평균으로 묶는다."""
    p = ART / "report.md"
    if not p.exists():
        return None
    lines = p.read_text(encoding="utf-8").splitlines()
    try:
        i = next(k for k, ln in enumerate(lines) if ln.startswith("| M1 실험"))
    except StopIteration:
        return None
    cols = [c.strip() for c in lines[i].strip("|").split("|")][1:]
    rows = []
    for ln in lines[i + 2:]:
        if not ln.startswith("| m1_"):
            break
        cells = [c.strip().strip("*") for c in ln.strip("|").split("|")]
        name = cells[0]
        if "_v3" in name:
            cfg = "Transformer 튜닝 · Char"
        else:
            enc, tok = name.split("_")[1:3]
            cfg = f"{'BiLSTM' if enc == 'bilstm' else 'Transformer'} · {tok.upper() if tok == 'bpe' else 'Char'}"
        rows.append([cfg] + [float(c) for c in cells[1:]])
    df = pd.DataFrame(rows, columns=["설정"] + cols).groupby("설정", sort=False).mean()
    return df


g_model, g_silver = load_json("graph_model.json"), load_json("graph_silver.json")
g_v3 = load_json("graph_v3.json")   # 최종: 규칙 v3.1 + M4 (python -m macropath.build_v3)
if not (g_v3 or g_model or g_silver):
    st.error("결과 파일(artifacts/)이 없습니다. 터미널에서 `scripts\\build_app_graph.bat` 을 먼저 실행하세요.")
    st.stop()
cmpj = {**(load_json("textbook_comparison.json") or {}), **(load_json("textbook_comparison_v3.json") or {})}
gold = load_json("gold_eval.json") or {}
cond = {tuple(k.split("|")): v for k, v in (load_json("conditions.json") or {}).items()}

# =====================================================================================
# 사이드바: 내비게이션 + 분석 설정
# =====================================================================================
with st.sidebar:
    H('<div class="brand">MacroPath<small>Macroeconomic Intelligence Platform</small></div>')
    for key, (name, _q, _s) in PAGES.items():
        st.button(name, key=f"nav_{key}", use_container_width=True, on_click=go_page, args=(key,),
                  type="primary" if st.session_state.page == key else "secondary")
    cur = PAGES[st.session_state.page]
    H(f'<div class="navq">지금 답하는 질문<b>{esc(cur[1])}</b></div>')

    H('<div class="sb-h">분석 설정</div>')
    SRC = {"최종: 규칙 v3.1 + M4": g_v3, "v1 모델이 읽은 그래프": g_model, "v1 사전 규칙 그래프": g_silver}
    labels = [k for k, v in SRC.items() if v]
    src = st.radio("그래프 출처", labels, index=0, key="src",
                   help="최종: 평가에서 가장 정확했던 규칙 v3.1이 의사록을 읽고, M4가 각 근거가 실제 일인지 가정인지, "
                        "수준인지 속도인지를 붙인 그래프\n\nv1 모델: 처음 학습한 M1·M2·M3가 다시 읽은 그래프\n\n"
                        "v1 사전 규칙: 처음 만든 경제 용어 사전과 문법 규칙의 그래프")
    G = SRC[src]
    gkey = "v3" if G is g_v3 else "model" if G is g_model else "silver"
    with st.expander("필터 및 모델"):
        min_sup = st.slider("최소 근거 문장 수", 1, 50, 5, help="이보다 적은 문장에서만 나온 관계는 쓰지 않습니다.")
        min_agr = st.slider("최소 방향 일치도", 0.5, 1.0, 0.55, 0.05,
                            help="같은 관계를 말한 문장 중 다수 방향의 비율. 교과서와 반대 방향인 관계는 0.65 이상일 때만 씁니다.")
        use_tb = st.checkbox("교과서 관계도 함께 쓰기", value=True)
        use_model_parse = (gkey == "v3") or st.checkbox("입력 문장을 v1 모델로 읽기", value=bool(g_model))
    reader_name = "규칙 v3.1 + M4" if gkey == "v3" else ("v1 모델" if use_model_parse else "v1 사전")
    H(f'<div class="sb-set">근거 ≥ {min_sup}문장 · 일치도 ≥ {min_agr:.2f}<br>'
      f'{"교과서 관계 포함" if use_tb else "의사록 관계만"} · {reader_name}로 문장 읽기</div>')
    st.write("")
    light = st.toggle("라이트 모드", value=st.session_state.theme == "light")
    if light != (st.session_state.theme == "light"):
        st.session_state.theme = "light" if light else "dark"
        st.rerun()
    H('<div class="note">예측이 아니라 의사록과 학습자료에 나타난 인과 경로를 정리한 결과입니다. 투자 권유가 아닙니다.</div>')

graph = CausalGraph(G["edges"], min_support=min_sup, min_agreement=min_agr, use_textbook=use_tb)
pipe = read_v3 if gkey == "v3" else (load_pipeline() if use_model_parse else None)
CMP = {(r["원인"], r["결과"]): r for r in cmpj.get(gkey, {}).get("comparison", [])}
EDGES = {(e["cause"], e["effect"]): e for e in G["edges"]}
BS = (gold.get("bootstrap") or {}).get("all", {})


# =====================================================================================
# 공통 그리기
# =====================================================================================
def page_head(title, desc):
    on = set(PAGES[st.session_state.page][2])
    cells = "".join(f'<div class="{"on" if n in on else ""}"><b><i>{n}</i>{esc(step)}</b>{esc(q)}</div>'
                    for n, step, q, _ in FLOW)
    H(f'<div class="ph"><h1>{esc(title)}</h1><p>{desc}</p></div><div class="rail">{cells}</div>')


def step(n, title, q=""):
    H(f'<div class="step"><span class="n">{n}</span><span class="t">{esc(title)}</span>'
      f'<span class="q">{esc(q)}</span></div>')


def kpis(items, cols=4):
    cells = "".join(f'<div class="kpi"><div class="l">{esc(l)}</div><div class="v {cls}">{v}</div>'
                    f'<div class="s">{esc(s)}</div></div>' for l, v, s, cls in items)
    H(f'<div class="kpis" style="--cols:{cols}">{cells}</div>')


def meter(x, color=None):
    color = color or (T["sky"] if x >= 0.65 else T["amber"])
    return f'<div class="meter"><span style="width:{max(0, min(1, x)) * 100:.0f}%;background:{color}"></span></div>'


def base_fig(fig, h, **kw):
    fig.update_layout(height=h, margin=kw.pop("margin", dict(l=8, r=8, t=8, b=8)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Pretendard Variable, sans-serif", color=T["text2"], size=12),
                      hoverlabel=dict(bgcolor=T["panel"], bordercolor=T["line2"], font=dict(color=T["text"])),
                      dragmode=False, **({"showlegend": False} | kw))
    return fig


PCFG = {"displayModeBar": False}


def evidence_html(sents, k=4, edge_sign=None, empty_note=None):
    out, seen = [], set()
    for s in sents:
        if s.get("sid") in seen:
            continue
        seen.add(s.get("sid"))
        url = BOK_VIEW.format(s["doc_id"]) if s.get("doc_id") else None
        mod = MOD_KO.get(s.get("modality"), "")
        dirs = ""
        if s.get("cdir") or s.get("edir"):
            dirs = (f' · 원인 <span class="{(s.get("cdir") or "").lower()}">{ARROW.get(s.get("cdir"))}</span>'
                    f' 결과 <span class="{(s.get("edir") or "").lower()}">{ARROW.get(s.get("edir"))}</span>')
        neg = edge_sign is not None and s.get("sign") is not None and s["sign"] != edge_sign
        link = f'<a href="{url}" target="_blank">원문 보기</a>' if url else ""
        sem = ""
        if s.get("status"):   # 최종 그래프: M4가 붙인 의미
            asp = [a for a in (s.get("caspect"), s.get("easpect")) if a not in (None, "수준", "해당없음")]
            sem = (f' · <span class="tag {"amber" if s["status"] == "가정" else "sky"}" style="margin:0 .1rem">'
                   f'{"가정·전망" if s["status"] == "가정" else "실제"}</span>'
                   + (f'<span class="tag amber" style="margin:0 .1rem">{esc("·".join(asp))}</span>' if asp else ""))
        out.append(f'<div class="ev {"neg" if neg else ""}"><div class="m">{esc(s.get("meeting_date") or "")} 금융통화위원회 의사록'
                   f'{" · " + mod if mod else ""}{dirs}{sem}{link}</div>{esc(s["text"])}</div>')
        if len(out) >= k:
            break
    if out:
        return "".join(out)
    return ('<div class="note">이 관계에 붙은 의사록 문장이 없습니다 (교과서에서 온 관계).</div>' if empty_note is None else
            f'<div class="note">{esc(empty_note)}</div>')


def sem_summary(e):
    """최종 그래프 간선: 근거 문장 중 실제 일 / 가정·전망 / 수준이 아닌 측면의 비율 (M4)."""
    c = e.get("sem")
    if not c:
        return ""
    n = max(1, e["support"])
    real, hypo, nonlev = c.get("실현", 0), c.get("가정", 0), c.get("수준아님", 0)
    return (f'<div style="margin-top:.7rem"><div class="note" style="margin:0">M4가 읽은 근거 문장의 성격</div>'
            f'<div class="meter" style="height:8px;display:flex"><span style="width:{real / n * 100:.0f}%;background:{T["sky"]};border-radius:4px 0 0 4px"></span>'
            f'<span style="width:{hypo / n * 100:.0f}%;background:{T["amber"]};opacity:.7;border-radius:0 4px 4px 0"></span></div>'
            f'<div class="note" style="margin:0">실제 일 {real}문장 · 가정·전망 {hypo}문장'
            f'{f" · 수준이 아닌 측면(속도·추세 등) {nonlev}문장" if nonlev else ""}</div></div>')


def path_dirs(nodes, start_dir):
    d = 1 if start_dir == "UP" else -1
    out = [(nodes[0], d)]
    for a, b in zip(nodes, nodes[1:]):
        d *= graph.adj.get(a, {}).get(b, {}).get("sign", 1)
        out.append((b, d))
    return out


def ribbon(path_str, start_dir, small=False):
    nodes = [n.strip() for n in path_str.split("→")] if path_str else []
    if not nodes:
        return ""
    parts = []
    for i, (n, d) in enumerate(path_dirs(nodes, start_dir)):
        if i:
            parts.append('<span class="arr">→</span>')
        parts.append(f'<span class="node {"sm" if small else ""} {"up" if d > 0 else "down"}">{esc(n)} '
                     f'{"▲" if d > 0 else "▼"}</span>')
    return f'<div class="ribbon">{"".join(parts)}</div>'


def sentence_html(text, rec):
    """M1 결과: 변수 구간은 형광 밑줄, 방향 단서는 색. 모델 결과에는 방향 단서 구간이 없어 변수 아래에 방향을 단다."""
    marks = []
    for m in rec["mentions"]:
        marks.append((m["s"], m["e"], "v", m))
        if m.get("ds") is not None and m.get("de") is not None and m["ds"] >= m["e"]:
            marks.append((m["ds"], m["de"], "d", m))
    marks.sort(key=lambda x: x[0])
    out, pos = [], 0
    for s, e, kind, m in marks:
        if s < pos:
            continue
        out.append(esc(text[pos:s]))
        if kind == "v":
            lab = m["var"] if m["var"] != text[s:e].replace(" ", "") else ""
            arr = ARROW[m["dir"]] if m.get("ds") is None and m.get("dir") in ("UP", "DOWN", "MIXED") else ""
            sub = (f'<sub>{esc(lab)}</sub>' if lab else "") + \
                (f'<b class="d {m["dir"].lower()}" style="font-size:.8em;margin-left:.15rem">{arr}</b>' if arr else "")
            out.append(f'<span class="v">{esc(text[s:e])}</span>{sub}')
        else:
            out.append(f'<span class="d {(m.get("dir") or "").lower()}">{esc(text[s:e])}</span>')
        pos = e
    out.append(esc(text[pos:]))
    return f'<div class="sent">{"".join(out)}</div>'


def nlp_cards(text, rec, title=None, compact=False, m4=None):
    """M1 → M2 → M3 세 단계를 차례로 보여 준다."""
    if title:
        H(f'<div class="note" style="margin:0 0 .4rem;font-size:.86rem;color:var(--text2)"><b>{esc(title)}</b></div>')
    chips = "".join(f'<span class="tag {(m.get("dir") or "").lower()}">{esc(m["var"])} {ARROW.get(m.get("dir"))} '
                    f'{DIR_KO.get(m.get("dir"), "")}</span>' for m in rec["mentions"]) or '<span class="note">찾은 변수 없음</span>'
    v3 = rec.get("reader") == "v3"
    m1_how = ("규칙 v3.1: 경제 용어 사전과 문법 규칙으로 변수 구간과 방향 단서를 찾는다. 평가에서 신경망 M1보다 정확해 최종 방식으로 골랐다."
              if v3 else "BIO 태깅으로 경제 변수 구간과 방향 단서를 찾고, 위치로 짝짓는다.")
    H(f'<div class="panel"><h3>M1 · 변수와 방향 찾기</h3><div class="sub">{m1_how}</div>'
      f'{sentence_html(text, rec)}<div>{chips}</div></div>')
    md = rec.get("modality")
    mods = "".join(f'<div class="{"on" if k == md else ""}"><b>{k.title() if not compact else MOD_KO[k]}'
                   f'{"" if compact else " · " + MOD_KO[k]}</b>{"" if compact else esc(MOD_DESC[k])}</div>' for k in MOD_KO)
    H(f'<div class="panel"><h3>M2 · 문장 유형</h3><div class="sub">사실·전망·조건·기타 중 하나로 분류한다. 시나리오는 조건문을 따로 모아 쓴다.</div>'
      f'<div class="mod">{mods}</div></div>')
    rels = []
    for r in rec["relations"]:
        if r["label"] == "NONE":
            continue
        a, b = rec["mentions"][r["h"]], rec["mentions"][r["t"]]
        c, t = (a, b) if r["label"] == "FWD" else (b, a)
        rels.append(f'<div class="ribbon"><span class="node sm {(c.get("dir") or "flat").lower()}">{esc(c["var"])} '
                    f'{ARROW.get(c.get("dir")) if c.get("dir") else ""}</span><span class="arr">→ 원인이 되어 →</span>'
                    f'<span class="node sm {(t.get("dir") or "flat").lower()}">{esc(t["var"])} {ARROW.get(t.get("dir")) if t.get("dir") else ""}</span></div>')
    pairs = len(rec["mentions"]) * (len(rec["mentions"]) - 1) // 2
    H(f'<div class="panel"><h3>M3 · 인과 관계</h3><div class="sub">변수 쌍 {pairs}개마다 관계 없음 / 앞→뒤 / 뒤→앞을 고른다{" (규칙 v3.1: 인과 연결 표현과 위치로 판단)" if v3 else ""}.</div>'
      f'{"".join(rels) or "<div class=note>찾은 인과 관계 없음</div>"}</div>')
    if m4 == "both":
        ch = m4_choices()
        cols = st.columns(len(ch))
        for col, (nm, lab, _) in zip(cols, ch):
            with col:
                sem_panel(text, rec, nm)
    else:
        sem_panel(text, rec, m4)


# =====================================================================================
# 시나리오 네트워크 (위→아래로 퍼지는 충격 전달도)
# =====================================================================================
def shock_network(start, sdir, impacts, focus):
    paths = [[n.strip() for n in r["path"].split("→")] for r in impacts if r.get("path") and r["dir"] != "FLAT"]
    if not paths:
        return None
    imp = {r["target"]: r for r in impacts}
    depth, edges = {start: 0}, []
    for p in paths:
        for i, n in enumerate(p):
            depth[n] = max(depth.get(n, 0), i) if n != start else 0
        edges += list(zip(p, p[1:]))
    edges = list(dict.fromkeys(edges))
    focus_path = next((p for p in paths if p[-1] == focus), [])
    focus_edges = set(zip(focus_path, focus_path[1:]))
    layers = defaultdict(list)
    for n, d in depth.items():
        layers[d].append(n)
    GAP = 1.5
    pos = {start: (0.5, 0.0)}
    for d in sorted(layers)[1:]:
        parents = defaultdict(list)
        for a, b in edges:
            if b in layers[d] and a in pos:
                parents[b].append(pos[a][0])
        order = sorted(layers[d], key=lambda n: (sum(parents[n]) / len(parents[n])) if parents[n] else 0.5)
        k = len(order)
        for i, n in enumerate(order):   # 한 줄에 상자가 많으면 지그재그로 엇갈려 겹치지 않게 한다
            pos[n] = ((i + 0.5) / k, -d * GAP - (0.42 if k > 5 and i % 2 else 0.0))
    maxd = max(depth.values())
    fig = go.Figure()
    hh = 0.2
    for a, b in edges:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        on = (a, b) in focus_edges
        col = T["sky"] if on else T["line2"]
        fig.add_annotation(x=x1, y=y1 + hh, ax=x0, ay=y0 - hh, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2.6 if on else 1.3, arrowcolor=col)
    xs, ys, cd, hov = [], [], [], []
    small = max(len(v) for v in layers.values()) > 7
    for n, (x, y) in pos.items():
        if n == start:
            d, sub = sdir, "초기 충격"
        elif n in imp:
            d, sub = imp[n]["dir"], f'{imp[n]["score"]:+.3f}'
        else:
            pth = next(p for p in paths if n in p)
            dd = path_dirs(pth[: pth.index(n) + 1], sdir)[-1][1]
            d, sub = ("UP" if dd > 0 else "DOWN"), "경유"
        col = dcol(d)
        on = n == focus or n in focus_path
        fig.add_annotation(x=x, y=y, text=f'<b>{n} {ARROW.get(d, "")}</b><br><span style="font-size:11px">{sub}</span>',
                           showarrow=False, font=dict(color=col, size=11 if small else 13),
                           bgcolor=T["node"], bordercolor=T["sky"] if n == focus else col,
                           borderwidth=2.4 if n == focus else (1.6 if on else 1), borderpad=7 if small else 9, opacity=1 if on or not focus else 0.85)
        xs.append(x)
        ys.append(y)
        cd.append(n)
        hov.append(imp[n]["path"] if n in imp else n)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=58, color="rgba(0,0,0,0)"),
                             customdata=cd, hovertext=hov, hoverinfo="text"))
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    fig.update_xaxes(visible=False, range=[-0.02, 1.02])
    lo = min(y for _, y in pos.values())
    fig.update_yaxes(visible=False, range=[lo - 0.4, 0.4])
    return base_fig(fig, int(120 + 125 * (0.8 - lo)))


def impact_bars(impacts, focus):
    rows = sorted([r for r in impacts], key=lambda r: r["score"])
    cols = [dcol(r["dir"]) if r["dir"] != "FLAT" else T["faint"] for r in rows]
    fig = go.Figure(go.Bar(
        x=[r["score"] for r in rows], y=[r["target"] for r in rows], orientation="h", marker_color=cols,
        marker_line=dict(color=[T["text"] if r["target"] == focus else "rgba(0,0,0,0)" for r in rows], width=2),
        text=[f'{r["score"]:+.3f}' for r in rows], textposition="outside", cliponaxis=False,
        textfont=dict(family="IBM Plex Mono, monospace", size=11, color=T["text2"]), customdata=[r["target"] for r in rows],
        hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    m = max([abs(r["score"]) for r in rows] + [0.1]) * 1.35
    fig.update_xaxes(range=[-m, m], zeroline=True, zerolinecolor=T["line2"], zerolinewidth=1, showgrid=False,
                     showticklabels=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color=T["text2"]))
    return base_fig(fig, 34 * len(rows) + 30, bargap=0.38, margin=dict(l=4, r=10, t=6, b=6))


def _pick_from_chart(chart_key, state_key):
    ev = st.session_state.get(chart_key)
    try:
        pts = ev["selection"]["points"]
    except (KeyError, TypeError):
        return
    if pts:
        v = pts[0].get("customdata")
        v = v[0] if isinstance(v, list) else v
        if v:
            st.session_state[state_key] = v


# =====================================================================================
# 페이지: Overview
# =====================================================================================
def page_overview():
    cmp = cmpj.get(gkey, {}).get("comparison", [])
    n_ok = sum(r["판정"] == "일치" for r in cmp)
    V3 = gkey == "v3"
    sem_all = [e.get("sem") or {} for e in G["edges"]]
    n_sup = sum(e["support"] for e in G["edges"]) or 1
    hypo_pct = sum(c.get("가정", 0) for c in sem_all) / n_sup
    BYLINE = ("외부 사전학습 가중치나 생성형 API 없이 동작합니다. 변수·방향·관계는 평가에서 가장 정확했던 규칙 v3.1이 찾고, "
              "수준인지 속도인지, 실제인지 가정인지는 직접 학습한 M4가 가립니다." if V3 else
              "사전 학습 모델이나 생성형 API 없이, 직접 만든 BiLSTM·Transformer 모델 세 개(M1·M2·M3)로 동작합니다.")
    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        H(f'''<div class="hero" style="display:block;margin:.4rem 0 0">
<h1>경제 문서를 읽고,<br>변수 사이의 관계와 근거를 보여 줍니다</h1>
<p>MacroPath는 한국은행 금융통화위원회 의사록 {CORPUS["docs"]}건({CORPUS["span"]})을 {"규칙과 직접 학습한 의미 모델(M4)" if V3 else "직접 학습한 모델"}로 읽어, 경제 변수가 서로 어떤 방향으로 움직이는지 인과 그래프로 정리합니다. 경제 상황을 한 문장으로 쓰면 그 충격이 어떤 경로로
번지는지, 경로의 화살표마다 의사록의 어떤 문장이 근거인지 함께 보여 줍니다.</p>
<div class="by">{BYLINE}</div></div>''')
    with c2:
        H('<div class="panel" style="margin:.6rem 0 .4rem"><h3>바로 분석해 보기</h3>'
          '<div class="sub">경제 상황을 한 문장으로 쓰면 시나리오 분석 화면으로 이동합니다.</div></div>')
        with st.form("ov_ask", border=False):
            q = st.text_input("시나리오", value=st.session_state.q, label_visibility="collapsed",
                              placeholder="예: 미국 금리가 계속 오르면")
            if st.form_submit_button("시나리오 분석", type="primary", use_container_width=True):
                go_page("scenario", q=q)
                st.rerun()
        def _ov():
            if st.session_state.get("ov_ex"):
                go_page("scenario", q=st.session_state.ov_ex)
                st.session_state.ov_ex = None
        st.pills("예시", EXAMPLES[:6], key="ov_ex", on_change=_ov, label_visibility="collapsed")
    st.write("")
    n_exp = experiment_count()
    if V3:
        kpis([("분석 문서", f'{CORPUS["docs"]}<small>건</small>', "금통위 의사록 PDF·HWP", ""),
              ("경제 문장", f'{CORPUS["sentences"]:,}<small>개</small>', "문장 단위로 나눈 본문", ""),
              ("인과 관계", f'{len(G["edges"])}<small>개</small>', "규칙 v3.1 + M4", ""),
              ("정답 라벨", '2,264<small>문장</small>', "평가 1,464 · 검증 100 · M4 학습 700 (직접 라벨링)", ""),
              ("근거 중 가정·전망", f'{hypo_pct:.0%}', "M4가 실제 일이 아니라고 읽은 근거 문장 비율", ""),
              ("이론 부호 일치", f'{n_ok}/{len(cmp)}' if cmp else "–", f"{n_ok / len(cmp):.1%}" if cmp else "", "")], cols=3)
    else:
        kpis([("분석 문서", f'{CORPUS["docs"]}<small>건</small>', "금통위 의사록 PDF·HWP", ""),
          ("경제 문장", f'{CORPUS["sentences"]:,}<small>개</small>', "문장 단위로 나눈 본문", ""),
          ("인과 관계", f'{len(G["edges"])}<small>개</small>', src, ""),
          ("모델 실험", f'{n_exp or "–"}<small>{"회" if n_exp else ""}</small>', "3과제 × 2인코더 × 2토크나이저 × 시드 3 + 튜닝", ""),
          ("Gold 정답", f'{gold_count()}<small>문장</small>', "검수 정답 (test 300 + holdout 80)", ""),
          ("이론 부호 일치", f'{n_ok}/{len(cmp)}' if cmp else "–", f"{n_ok / len(cmp):.1%}" if cmp else "", "")], cols=3)

    H('<div class="step"><span class="t">질문 여섯 개로 읽는 MacroPath</span>'
      '<span class="q">각 화면은 아래 질문 하나씩에 답합니다</span></div>')
    flow = "".join(f'<div><i>{n}</i><b>{esc(step_)}</b><span>{esc(q)}</span></div>' for n, step_, q, _ in FLOW)
    H(f'<div class="flow">{flow}</div>')
    cols = st.columns(6)
    for i, (n, step_, q, pg) in enumerate(FLOW):
        cols[i].button(f"{PAGES[pg][0]} 열기", key=f"flow{i}", use_container_width=True, on_click=go_page, args=(pg,))

    st.write("")
    left, right = st.columns([1.1, 1])
    with left:
        H(f'<div class="panel"><h3>분석 파이프라인</h3><div class="sub">문서에서 시나리오까지 {"여섯" if V3 else "다섯"} 단계를 거칩니다.</div>')
        stages = ([("한국은행 의사록", "569건 PDF·HWP"), ("텍스트 전처리", "문장 분리, 정제"),
                   ("규칙 v3.1", "변수·방향 / 문장 유형 / 인과"), ("M4", "측면 · 실제/가정"),
                   ("인과 그래프", f'{len(G["edges"])}개 관계, 근거마다 의미'), ("시나리오 분석", "부호를 곱해 경로 전파")] if V3 else
                  [("한국은행 의사록", "569건 PDF·HWP"), ("텍스트 전처리", "문장 분리, 정제"),
                   ("M1 · M2 · M3", "변수·방향 / 문장 유형 / 인과"), ("인과 그래프", f'{len(G["edges"])}개 관계, 부호·일치도'),
                   ("시나리오 분석", "부호를 곱해 경로 전파")])
        H('<div class="ribbon" style="row-gap:.7rem">' + '<span class="arr">→</span>'.join(
            f'<span class="node sm" style="color:var(--text2);border-color:var(--line2);flex-direction:column;align-items:flex-start;gap:0">'
            f'{esc(a)}<span style="font-weight:400;font-size:.72rem;color:var(--faint)">{esc(b)}</span></span>' for a, b in stages)
          + '</div></div>')
    with right:
        m1 = BS.get("m1_strict", {})
        m2 = BS.get("m2_acc", {})
        pr = BS.get("pair", {})
        finds = [
            ("교과서 관계 대부분과 부호가 같다",
             f"미리 고른 교과서 관계 {len(cmp)}개 중 {n_ok}개가 일치합니다. 어긋난 관계는 이론 비교 화면에 원인과 함께 따로 표시했습니다."),
            ("정답 문장에서는 모델이 사전 규칙을 넘지 못했다",
             f"Gold 기준 변수·방향 F1은 모델 {m1.get('model', 0):.3f}, 사전 규칙 {m1.get('silver', 0):.3f}입니다. "
             f"모델은 사전 규칙이 만든 약한 라벨로만 학습했습니다."),
            ("문장 유형과 인과 쌍은 차이가 불확실하다",
             f"문장 유형 정확도 {m2.get('model', 0):.3f} 대 {m2.get('silver', 0):.3f}, 인과 쌍 F1 {pr.get('model', 0):.3f} 대 "
             f"{pr.get('silver', 0):.3f}. 부트스트랩 95% 구간이 0을 포함합니다."),
        ]
        if V3:   # 최종 평가 (notebooks/19, 7개 평가셋 합계 문서 단위 그래프 F1)
            finds = [finds[0],
                     ("그래프의 뼈대는 규칙이 가장 정확했다",
                      "정답 그래프와 변수·방향까지 맞힌 비율(문서 F1)이 규칙 0.152, 규칙+신경망 혼합 0.133, 신경망 0.061입니다. "
                      "규칙이 만든 라벨로 배운 신경망은 규칙을 넘지 못했습니다."),
                     ("M4가 의미까지 맞히는 비율을 올렸다",
                      "수준인지 속도인지, 실제인지 가정인지까지 맞힌 비율이 0.034에서 0.083으로 올랐습니다 (부트스트랩 95% 구간 +0.023~+0.076). "
                      "어려운 사례 150문장을 더 라벨링하자 M4 모델 19개 중 15개가 유의하게 좋아졌습니다.")]
        H('<div class="panel"><h3>지금까지 확인한 것</h3>' + "".join(
            f'<div class="find"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in finds) + "</div>")


# =====================================================================================
# 페이지: 시나리오 분석
# =====================================================================================
CHECK_CLS = {"ok": "sky", "weak": "sky", "bad": "amber", "none": ""}


def sector_panel(p):
    """응용(v4): 시나리오의 거시 변수 방향 → 업종 가설. 노트북 18 검증 결과를 경로마다 붙인다."""
    rows = sector_outlook(p["start"], p["dir"], graph.propagate(p["start"], p["dir"]), load_json("v4/verified.json"))
    if not rows:
        return
    step("+", "업종으로 이어 보기 (응용 · 가설)", "거시 변수의 방향에 업종 민감도 가설을 곱한 결과")
    H('<div class="callout"><b>가설입니다. 통계적으로 확인된 업종 연결은 없습니다</b>'
      '<p>업종 27개의 2020~2026년 월별 수익률과 기준금리 변경 19건으로 검증했지만, 보정 후 유의한 연결은 하나도 없었습니다 '
      '(강한 가설 12칸 중 11칸은 방향만 일치). 각 경로 옆 표시는 그 칸의 검증 결과입니다. 어떤 업종이 오른다는 예측이나 투자 권유가 아닙니다.</p></div>')

    def card(r):
        via = "".join(
            f'<div style="margin:.25rem 0"><span class="node sm {v["macro_dir"].lower()}">{esc(v["macro"])} {ARROW[v["macro_dir"]]}</span>'
            f'<span class="note" style="margin:0 .35rem">가설 {v["hyp"]:+d}</span>'
            f'<span class="tag {CHECK_CLS[v["check"]["kind"]]}" title="{esc(v["check"]["detail"])}">{esc(v["check"]["label"])}</span></div>'
            for v in r["via"])
        mixed = f'<div class="note">엇갈리는 경로: {esc(", ".join(r["mixed"]))}</div>' if r["mixed"] else ""
        return (f'<div class="panel" style="margin-bottom:.5rem"><h3>{esc(r["sector"])} '
                f'<span class="tag {r["dir"].lower()}">{ARROW[r["dir"]]} {"오르는 쪽" if r["dir"] == "UP" else "내리는 쪽"} (가설)</span></h3>'
                f'{via}{mixed}<div class="note">{esc(r["why"])}</div></div>')
    if st.session_state.get("_sem_warn"):
        H('<div class="note"><b>위 M4 경고처럼 입력이 수준의 오르내림이 아니므로</b>, 아래 업종 가설은 실제보다 과장돼 있을 수 있습니다.</div>')
    up = [r for r in rows if r["dir"] == "UP"][:5]
    down = [r for r in rows if r["dir"] == "DOWN"][:5]
    c1, c2 = st.columns(2)
    with c1:
        H('<div class="note" style="margin:0 0 .3rem"><b>오르는 쪽 가설</b> (점수 큰 순)</div>' + ("".join(card(r) for r in up) or '<div class="note">없음</div>'))
    with c2:
        H('<div class="note" style="margin:0 0 .3rem"><b>내리는 쪽 가설</b> (점수 큰 순)</div>' + ("".join(card(r) for r in down) or '<div class="note">없음</div>'))
    H('<div class="note">점수 = 거시 변수 방향 × 업종 민감도 가설(±2 강함, ±1 약함)의 합. 가설 표와 근거는 <code>macropath/sectors.py</code>, '
      '검증은 노트북 18. 표시에 마우스를 올리면 계수와 q값(보정한 유의확률)이 보입니다.</div>')


def page_scenario():
    page_head("시나리오 분석", "경제 상황을 한 문장으로 쓰면, 의사록에서 배운 인과 경로를 따라 충격이 어디로 번지는지 "
                          "보여 줍니다. 위에서 아래로 읽으면 입력 → 해석 → 전달 → 근거 → 신뢰도 순서입니다.")

    def _ex():
        if st.session_state.get("ex_pick"):
            st.session_state.q = st.session_state.ex_pick
            st.session_state.ex_pick = None

    with st.form("ask", border=False):
        a, b = st.columns([6, 1])
        qv = a.text_input("경제 상황", value=st.session_state.q, label_visibility="collapsed",
                          placeholder="예: 물가가 예상보다 크게 오르면")
        if b.form_submit_button("분석", type="primary", use_container_width=True):
            st.session_state.q = qv
    st.pills("예시", EXAMPLES, key="ex_pick", on_change=_ex, label_visibility="collapsed")

    res = generate(st.session_state.q, graph, cond, m1=pipe)
    if "error" in res:
        H('<div class="callout"><b>입력에서 경제 변수와 방향을 찾지 못했습니다</b><p>\'물가\', \'환율\', \'금리\', \'경기\' 같은 변수와 '
          '\'오르면\', \'떨어질 것 같다\' 같은 방향을 함께 써 보세요. 위의 예시를 눌러도 됩니다.</p></div>')
        return
    p, A = res["parsed"], res["scenarios"][0]
    impacts = A.get("impacts", [])
    moving = [r for r in impacts if r["dir"] in ("UP", "DOWN", "MIXED")]
    strength = max([abs(r["score"]) for r in impacts] + [0])
    s_lab = "강함" if strength >= 0.5 else "중간" if strength >= 0.3 else "약함"
    stock = A.get("stock")

    # ---- 1. 요약
    step("1", "무슨 일이 일어날까", "입력한 충격과 전체 요약")
    sv = VERDICT.get(stock["verdict"]) if stock else None
    kpis([("초기 충격", f'<span style="color:{dcol(p["dir"])}">{esc(p["start"])} {ARROW[p["dir"]]}</span>',
           KO_DIR[p["dir"]] + (" · 예상보다 큰 움직임" if p["surprise"] else "") + (" · 이미 예상된 경우" if p["priced_in"] else ""), "t"),
          ("영향 변수", f'{len(moving)}<small>개</small>', f"핵심 변수 {len(impacts)}개 중 방향이 나온 수", ""),
          ("증시 판정", f'<span style="color:{dcol(sv)}">{VERDICT_SHORT[stock["verdict"]]}</span>' if stock else "경로 없음",
           f'확신도 {stock["confidence"]}' if stock else "주가까지 이어지는 경로가 없음", "t"),
          ("경로 강도", s_lab, f"가장 큰 경로 점수 {strength:.3f}", "t")], cols=4)

    # ---- 2. 모델이 읽은 방식
    step("2", "모델은 문장을 어떻게 읽었나", "변수·방향(M1)과 문장 유형(M2)")
    rec = pipe(st.session_state.q) if pipe else label_sentence(st.session_state.q)
    c1, c2 = st.columns([4.2, 1])
    with c1:
        H(f'<div class="panel"><h3>입력 문장을 이렇게 읽었습니다</h3>'
          f'<div class="sub">{esc(reader_name)}{"가" if gkey == "v3" else "이"} 찾은 변수와 방향 · 문장 유형 '
          f'<span class="tag sky">{MOD_KO.get(rec.get("modality"), "–")}</span></div>{sentence_html(st.session_state.q, rec)}</div>')
        st.session_state["_sem_warn"] = False
        sem_caution(st.session_state.q, rec, p)
    with c2:
        st.write("")
        st.button("단계별로 자세히", use_container_width=True, on_click=go_page, args=("analyzer",),
                  kwargs={"sent": st.session_state.q})

    # ---- 3. 충격 전달
    step("3", "어떤 변수가 움직이나", "그래프의 부호를 곱해 퍼뜨린 결과. 변수를 누르면 아래에 그 경로와 근거가 나옵니다.")
    opts = [r["target"] for r in sorted(moving, key=lambda r: -abs(r["score"]))] or [r["target"] for r in impacts]
    default = stock["path"].split("→")[-1].strip() if stock and stock.get("path") else (opts[0] if opts else None)
    if st.session_state.get("focus_var") not in opts:
        st.session_state.focus_var = default if default in opts else (opts[0] if opts else None)
    focus = st.session_state.focus_var
    left, right = st.columns([1.45, 1])
    with left:
        with st.container(border=True):
            H('<div class="ch"><h3>충격 전달 네트워크</h3>'
              '<div class="sub">변수마다 가장 강한 경로만 그렸습니다. 숫자는 경로 점수이며 실제 변화율이나 확률이 아닙니다.</div></div>')
            fig = shock_network(p["start"], p["dir"], impacts, focus)
            if fig:
                st.plotly_chart(fig, use_container_width=True, config=PCFG, key="net",
                                on_select=lambda: _pick_from_chart("net", "focus_var"), selection_mode="points")
    with right:
        with st.container(border=True):
            H('<div class="ch"><h3>변수별 영향</h3><div class="sub">빨강 상승 · 파랑 하락 · 주황 경로끼리 상충 · 막대를 눌러도 됩니다</div></div>')
            st.plotly_chart(impact_bars(impacts, focus), use_container_width=True, config=PCFG, key="bars",
                            on_select=lambda: _pick_from_chart("bars", "focus_var"), selection_mode="points")
    for r in [r for r in impacts if r["dir"] == "MIXED"]:
        H(f'<div class="callout"><b>{esc(r["target"])}: 방향 불확실</b><p>올리는 경로와 내리는 경로가 비슷한 세기로 함께 있습니다 '
          f'(점수 {r["score"]:+.3f}). 아래에서 두 경로의 근거 문장을 비교해 보세요.</p>'
          f'{ribbon(r["path"], p["dir"], True)}{ribbon(r["alt_path"], p["dir"], True) if r.get("alt_path") else ""}</div>')

    # ---- 4. 경로와 근거
    step("4·5", "왜 그렇게 되나, 근거는 무엇인가", "고른 변수까지의 경로와 화살표마다 붙은 의사록 문장")
    st.pills("경로를 볼 변수", opts, key="focus_var", label_visibility="collapsed")
    focus = st.session_state.focus_var
    r = next((x for x in impacts if x["target"] == focus), None)
    if r and r.get("path"):
        nodes = [n.strip() for n in r["path"].split("→")]
        H(f'<div class="panel"><h3>{esc(p["start"])} {ARROW[p["dir"]]} 에서 {esc(focus)}까지</h3>'
          f'<div class="sub">가장 강한 경로 · 점수 {r["score"]:+.3f} · 확신도 {r["confidence"]}</div>{ribbon(r["path"], p["dir"])}'
          + (f'<div class="note" style="margin-top:.6rem">반대로 작용하는 경로</div>{ribbon(r["alt_path"], p["dir"], True)}' if r.get("alt_path") else "")
          + "</div>")
        sups, agrs, tb_ok, n_conf = [], [], 0, 0
        for a, b in zip(nodes, nodes[1:]):
            e = graph.adj[a][b]
            doc = "문서" in e["sources"]
            if doc:
                sups.append(e["support"])
                agrs.append(e["agreement"])
            tb_ok += any(x in ("학습자료", "표준 거시") for x in e["sources"]) and not e.get("conflict")
            n_conf += bool(e.get("conflict"))
            src_tags = "".join(f'<span class="tag">{esc(s if s != "문서" else "의사록")}</span>' for s in e["sources"])
            sign_tag = f'<span class="tag {"up" if e["sign"] > 0 else "down"}">{"같은 방향 +" if e["sign"] > 0 else "반대 방향 −"}</span>'
            stat = (f'<span class="note mono">근거 {e["support"]}문장 · 일치도 {e["agreement"]:.0%}</span>' if doc else
                    '<span class="note">교과서 관계 (의사록 근거 문장 없음)</span>')
            why = f'<div class="note">교과서: {esc(e["why"])}</div>' if e.get("why") else ""
            conf = (f'<div class="callout" style="margin:.4rem 0"><b>교과서({esc(e["conflict"]["source"])})와 부호가 반대입니다</b>'
                    f'<p>{esc(MISMATCH_NOTE.get((a, b), e["conflict"]["why"]))}</p></div>') if e.get("conflict") else ""
            c1, c2 = st.columns([5, 1])
            with c1:
                H(f'<div class="panel"><div class="edge-h"><span class="e">{esc(a)} → {esc(b)}</span>{sign_tag}{src_tags}{stat}</div>'
                  f'{meter(e["agreement"]) if doc else ""}{why}{conf}{evidence_html(e["evidence"], 2, e["sign"])}</div>')
            with c2:
                if doc:
                    st.button("그래프에서 보기", key=f"tog_{a}_{b}", use_container_width=True, on_click=go_page,
                              args=("graph",), kwargs={"g_focus": a, "g_edge": f"{a}→{b}"})

        # ---- 5. 신뢰도
        step("6", "얼마나 믿을 수 있나", "이 경로를 이루는 관계와 문장 읽기 모델의 정확도")
        m1 = BS.get("m1_strict", {})
        kpis([("가장 약한 일치도", f'{min(agrs):.0%}' if agrs else "–", "0.65 아래면 의사록 안에서도 말이 엇갈림", ""),
              ("의사록 근거", f'{sum(sups)}<small>문장</small>' if sups else "–", "경로의 화살표에 붙은 문장 합", ""),
              ("교과서도 같은 부호", f'{tb_ok}/{len(nodes) - 1}',
               f"교과서와 부호가 반대인 화살표 {n_conf}개" if n_conf else "나머지는 의사록에서만 나온 관계", ""),
              (("문장 읽기 정확도", "0.465", "규칙 v3.1의 변수·방향 정확 일치 F1 (G-test 정답 라벨)", "") if gkey == "v3" else
               ("문장 읽기 정확도", f'{m1.get("model", 0):.3f}' if m1 else "–", "Gold 기준 변수·방향 F1 (최고 모델)", ""))], cols=4)
        H('<div class="note">경로 점수는 근거 문장 수와 일치도로 만든 가중치를 곱한 값입니다. 경제 변화율이나 발생 확률이 아닙니다. '
          '모델 성능과 한계는 실험 결과 화면에서 확인할 수 있습니다.</div>')

    # ---- 원인별 갈림길
    others = res["scenarios"][1:]
    if others:
        step("+", "원인에 따라 달라지는 경우", "같은 결과라도 원인이 다르면 함께 움직이는 변수가 달라집니다")
        names = []
        for sc in others:
            if sc["id"].startswith("B") and "'" in sc["title"]:
                names.append("원인이 " + sc["title"].split("'")[1] + "일 때")
            else:
                names.append("시장 기대")
        for t, sc in zip(st.tabs(names), others):
            with t:
                if sc.get("summary"):
                    H(f'<div class="note" style="font-size:.88rem">{esc(sc["summary"])}</div>')
                if sc.get("trap"):
                    H(f'<div class="callout"><b>보통의 예상: {esc(sc["trap"]["usual"])}</b>'
                      f'<p>가능한 실제 반응: {esc(sc["trap"]["possible"])} (학습자료)</p></div>')
                rows = (sc.get("impacts") or []) + (sc.get("side_effects") or [])
                rows = [x for x in rows if x.get("path") and x["path"] != "기대 = 실제"]
                if rows:
                    st.plotly_chart(impact_bars(rows, None), use_container_width=True, config=PCFG, key=f"b_{sc['id']}")
                if sc.get("stock"):
                    s = sc["stock"]
                    H(f'<div class="note">증시 판정 <b style="color:{dcol(VERDICT.get(s["verdict"]))}">{VERDICT_SHORT[s["verdict"]]}</b> · 확신도 {s["confidence"]}</div>'
                      f'{ribbon(s["path"], p["dir"], True) if s.get("path") and "→" in s["path"] else ""}')

    sector_panel(p)

    c1, c2 = st.columns(2)
    with c1:
        if res["bok_conditions"]:
            with st.expander(f"한국은행이 직접 쓴 '{p['start']} {KO_DIR[p['dir']]}' 조건문 {len(res['bok_conditions'])}개"):
                H(evidence_html([c | {"modality": "CONDITION"} for c in res["bok_conditions"]], 6))
    with c2:
        with st.expander("자산군과 투자 방식별 대응 (학습자료)"):
            if A.get("assets"):
                H("".join(f'<span class="tag {(a["dir"] or "").lower()}" title="{esc(a["why"])}" style="margin-bottom:.35rem">'
                          f'{esc(a["asset"])} {ARROW.get(a["dir"])}</span>' for a in A["assets"]))
                H('<div class="note">학습자료의 일반 원칙입니다. 태그에 마우스를 올리면 이유가 보입니다.</div>')
            for k, v in res["strategies"].items():
                H(f'<div class="note" style="font-size:.86rem;color:var(--text2)"><b>{esc(k)}</b> · {esc(v)}</div>')
    H(f'<div class="note">{esc(res["disclaimer"])}</div>')


# =====================================================================================
# 페이지: 인과 그래프 탐색
# =====================================================================================
def ego_figure(focus, ins, outs, sel):
    fig = go.Figure()
    bw = 0.085

    def ys(n):
        return [0.5] if n == 1 else [1 - i / (n - 1) for i in range(n)]
    mx = max([e["support"] for e in ins + outs] + [1])
    mid_x, mid_y, mid_cd, mid_txt, mid_col = [], [], [], [], []
    for side, lst in (("in", ins), ("out", outs)):
        for e, y in zip(lst, ys(len(lst))):
            other = e["cause"] if side == "in" else e["effect"]
            x_o = 0.1 if side == "in" else 0.9
            (xa, ya), (xb, yb) = ((x_o + bw, y), (0.5 - bw, 0.5)) if side == "in" else ((0.5 + bw, 0.5), (x_o - bw, y))
            key = f'{e["cause"]}→{e["effect"]}'
            on = key == sel
            tb = CMP.get((e["cause"], e["effect"]))
            bad = tb and tb["판정"] == "부호 반대"
            col = T["sky"] if on else (T["up"] if e["sign"] > 0 else T["down"])
            w = 1 + 5 * e["support"] / mx
            fig.add_trace(go.Scatter(x=[xa, xb], y=[ya, yb], mode="lines", hoverinfo="skip",
                                     line=dict(color=col, width=w + (1.5 if on else 0), dash="dash" if bad else "solid"),
                                     opacity=1 if on or not sel else max(0.35, e["agreement"] - 0.15)))
            fig.add_annotation(x=xb, y=yb, ax=xa + (xb - xa) * 0.8, ay=ya + (yb - ya) * 0.8, xref="x", yref="y",
                               axref="x", ayref="y", text="", showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.6, arrowcolor=col)
            fig.add_annotation(x=x_o, y=y, text=f"<b>{other}</b>", showarrow=False, font=dict(color=T["text"], size=12),
                               bgcolor=T["node"], bordercolor=T["sky"] if on else T["line2"], borderwidth=1.6 if on else 1, borderpad=7)
            t = 0.3 if side == "in" else 0.7
            mid_x.append(xa + (xb - xa) * t)
            mid_y.append(ya + (yb - ya) * t)
            mid_cd.append(key)
            mid_txt.append(f'{"+" if e["sign"] > 0 else "−"}{e["support"]}')
            mid_col.append(T["amber"] if bad else col)
    fig.add_annotation(x=0.5, y=0.5, text=f"<b>{focus}</b>", showarrow=False, font=dict(color=T["sky"], size=15),
                       bgcolor=T["node"], bordercolor=T["sky"], borderwidth=2, borderpad=10)
    fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers+text", text=mid_txt, textposition="top center",
                             textfont=dict(family="IBM Plex Mono, monospace", size=11, color=mid_col),
                             marker=dict(size=14, color=T["bg"], line=dict(color=mid_col, width=1.5)), customdata=mid_cd,
                             hovertext=mid_cd, hoverinfo="text"))
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    fig.update_xaxes(visible=False, range=[-0.02, 1.02])
    fig.update_yaxes(visible=False, range=[-0.12, 1.12])
    n = max(len(ins), len(outs), 3)
    return base_fig(fig, 90 + 52 * n)


def multi_figure(chosen, show, sel):
    """여러 변수 보기: 고른 변수는 안쪽 원, 이어진 다른 변수는 바깥 원에 둔다. 서로 반대 방향 간선은 휘어서 겹치지 않게 한다."""
    import math
    nodes = list(dict.fromkeys([v for v in chosen] + [x for e in show for x in (e["cause"], e["effect"])]))
    inner = [v for v in nodes if v in chosen]
    outer = [v for v in nodes if v not in chosen]
    pos = {}
    for ring, r, off in ((inner, 0.33 if outer else 0.42, -math.pi / 2), (outer, 0.47, -math.pi / 2 + 0.3)):
        for i, v in enumerate(ring):
            ang = off + 2 * math.pi * i / max(1, len(ring))
            pos[v] = (0.5 + r * math.cos(ang), 0.5 + r * math.sin(ang))
    pairs = {(e["cause"], e["effect"]) for e in show}
    mx = max([e["support"] for e in show] + [1])
    fig = go.Figure()
    mid_x, mid_y, mid_cd, mid_txt, mid_col = [], [], [], [], []
    for e in show:
        (x0, y0), (x1, y1) = pos[e["cause"]], pos[e["effect"]]
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) or 1
        bend = 0.07 if (e["effect"], e["cause"]) in pairs else 0.025
        cx, cy = (x0 + x1) / 2 - dy / L * bend, (y0 + y1) / 2 + dx / L * bend
        ts = [0.1 + 0.8 * i / 20 for i in range(21)]   # 상자와 겹치지 않게 양 끝 10%는 비운다
        bx = [(1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1 for t in ts]
        by = [(1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1 for t in ts]
        key = f'{e["cause"]}→{e["effect"]}'
        on = key == sel
        tb = CMP.get((e["cause"], e["effect"]))
        bad = tb and tb["판정"] == "부호 반대"
        col = T["sky"] if on else (T["up"] if e["sign"] > 0 else T["down"])
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", hoverinfo="skip",
                                 line=dict(color=col, width=1 + 4 * e["support"] / mx + (1.5 if on else 0),
                                           dash="dash" if bad else "solid"),
                                 opacity=1 if on or not sel else max(0.35, e["agreement"] - 0.15)))
        fig.add_annotation(x=bx[-1], y=by[-1], ax=bx[-3], ay=by[-3], xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=2, arrowsize=1.1, arrowwidth=1.6, arrowcolor=col)
        mid_x.append(bx[10]); mid_y.append(by[10]); mid_cd.append(key)
        mid_txt.append(f'{"+" if e["sign"] > 0 else "−"}{e["support"]}')
        mid_col.append(T["amber"] if bad else col)
    for v, (x, y) in pos.items():
        ch = v in chosen
        fig.add_annotation(x=x, y=y, text=f"<b>{v}</b>", showarrow=False,
                           font=dict(color=T["sky"] if ch else T["text2"], size=13 if ch else 11),
                           bgcolor=T["node"], bordercolor=T["sky"] if ch else T["line2"], borderwidth=1.6 if ch else 1,
                           borderpad=8 if ch else 5)
    fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers+text", text=mid_txt, textposition="top center",
                             textfont=dict(family="IBM Plex Mono, monospace", size=10, color=mid_col),
                             marker=dict(size=12, color=T["bg"], line=dict(color=mid_col, width=1.5)), customdata=mid_cd,
                             hovertext=mid_cd, hoverinfo="text"))
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    fig.update_xaxes(visible=False, range=[-0.02, 1.02])
    fig.update_yaxes(visible=False, range=[-0.03, 1.03], scaleanchor="x")
    return base_fig(fig, 600)


def page_graph():
    page_head("인과 그래프", "한 변수 중심으로 원인(왼쪽)과 결과(오른쪽)를 펼치거나, 여러 변수를 골라 그 사이의 관계를 함께 봅니다. "
                         "화살표 가운데 점을 누르면 오른쪽에 관계의 세부 정보가, 아래에 의사록 근거가 나옵니다.")
    edges = [e for e in G["edges"] if e["support"] >= min_sup and e["agreement"] >= min_agr]
    deg = defaultdict(int)
    for e in edges:
        deg[e["cause"]] += e["support"]
        deg[e["effect"]] += e["support"]
    vars_ = sorted(deg, key=lambda v: -deg[v])
    if not vars_:
        st.info("조건에 맞는 관계가 없습니다. 사이드바의 필터 기준을 낮춰 보세요.")
        return
    st.session_state.setdefault("g_mode", "한 변수 중심")
    st.session_state.setdefault("g_vars", [v for v in ["물가", "기준금리", "시장금리", "주가", "환율", "경기"] if v in vars_])
    m1, m2 = st.columns([2, 1])
    with m1:
        mode = st.segmented_control("보기", ["한 변수 중심", "여러 변수 함께"], default=st.session_state.g_mode,
                                    label_visibility="collapsed") or st.session_state.g_mode
        st.session_state.g_mode = mode
    with m2:
        H(f'<div class="kpi" style="padding:.55rem .8rem"><div class="l">필터를 통과한 관계</div>'
          f'<div class="v" style="font-size:1.3rem">{len(edges)}<small>/ {len(G["edges"])}</small></div></div>')

    if mode == "한 변수 중심":
        if st.session_state.g_focus not in vars_:
            st.session_state.g_focus = vars_[0]
        c1, c2, c3 = st.columns([2, 1.3, 1])
        c1.selectbox("가운데 둘 변수", vars_, key="g_focus", help="근거 문장이 많은 변수부터 정렬했습니다.")
        top = c2.slider("양쪽에 보일 관계 수", 3, 12, 7)
        with c3:
            st.write("")
            st.button("여러 변수 보기에 추가", use_container_width=True, on_click=lambda v: (
                st.session_state.update(g_mode="여러 변수 함께",
                                        g_vars=list(dict.fromkeys(st.session_state.g_vars + [v])))), args=(st.session_state.g_focus,))
        focus = st.session_state.g_focus
        ins = sorted([e for e in edges if e["effect"] == focus], key=lambda e: -e["support"])[:top]
        outs = sorted([e for e in edges if e["cause"] == focus], key=lambda e: -e["support"])[:top]
        show = ins + outs
    else:
        c1, c2, c3 = st.columns([3, 1.1, 1.1])
        chosen = c1.multiselect("함께 볼 변수", vars_, default=[v for v in st.session_state.g_vars if v in vars_],
                                placeholder="변수를 골라 추가하세요")
        st.session_state.g_vars = chosen
        with c2:
            st.write("")
            only_inside = st.toggle("고른 변수끼리만", value=st.session_state.get("g_inside", False))
            st.session_state.g_inside = only_inside
        top = c3.slider("보여 줄 관계 수", 5, 60, 15, help="근거 문장이 많은 순")
        show = [e for e in edges if chosen and ((e["cause"] in chosen and e["effect"] in chosen) if only_inside
                                                else (e["cause"] in chosen or e["effect"] in chosen))]
        show = sorted(show, key=lambda e: -e["support"])[:top]
    keys = [f'{e["cause"]}→{e["effect"]}' for e in show]
    if st.session_state.g_edge not in keys:
        st.session_state.g_edge = keys[0] if keys else None
    H(f'<div class="legend"><span style="--c:{T["up"]}">같은 방향(+): 원인이 오르면 결과도 오름</span>'
      f'<span style="--c:{T["down"]}">반대 방향(−): 원인이 오르면 결과는 내림</span>'
      f'<span style="--c:{T["amber"]}">점선: 교과서와 부호가 반대</span><span style="--c:{T["line2"]}">굵기: 근거 문장 수</span>'
      + (f'<span style="--c:{T["sky"]}">파란 테두리: 고른 변수</span>' if mode != "한 변수 중심" else "") + '</div>')
    left, right = st.columns([1.55, 1])
    with left:
        if not keys:
            st.info("보여 줄 관계가 없습니다. 변수를 추가하거나 '고른 변수끼리만'을 꺼 보세요.")
            return
        if mode == "한 변수 중심":
            fig = ego_figure(focus, ins, outs, st.session_state.g_edge)
        else:
            fig = multi_figure(chosen, show, st.session_state.g_edge)
        st.plotly_chart(fig, use_container_width=True, config=PCFG, key="ego",
                        on_select=lambda: _pick_from_chart("ego", "g_edge"), selection_mode="points")
        st.selectbox("관계 선택", keys, key="g_edge", label_visibility="collapsed")
    sel = st.session_state.g_edge
    e = EDGES.get(tuple(sel.split("→"))) if sel else None
    with right:
        if not e:
            st.info("관계를 고르세요.")
            return
        tb = CMP.get((e["cause"], e["effect"]))
        dropped = (e["cause"], e["effect"]) in graph.dropped_reverse
        verdict = ("교과서와 부호 일치", "sky") if tb and tb["판정"] == "일치" else \
                  ("교과서와 부호 반대", "amber") if tb and tb["판정"] == "부호 반대" else ("교과서에 없는 관계", "")
        pos_w = e["pos"] / max(1, e["pos"] + e["neg"])
        H(f'''<div class="panel"><div class="note" style="margin:0">선택한 관계</div>
<div style="font-size:1.3rem;font-weight:650;color:var(--text);margin:.1rem 0 .5rem">{esc(e["cause"])} → {esc(e["effect"])}
<span class="tag {"up" if e["sign"] > 0 else "down"}" style="vertical-align:middle;margin-left:.4rem">{"같은 방향 +" if e["sign"] > 0 else "반대 방향 −"}</span></div>
<div class="kpis" style="--cols:2;margin-bottom:.5rem"><div class="kpi"><div class="l">지지 문장</div><div class="v">{e["support"]}</div></div>
<div class="kpi"><div class="l">방향 일치도</div><div class="v" style="color:{T["sky"] if e["agreement"] >= .65 else T["amber"]}">{e["agreement"]:.1%}</div></div></div>
<div class="note" style="margin:0">같은 방향 {e["pos"]}문장 · 반대 방향 {e["neg"]}문장</div>
<div class="meter" style="height:8px;display:flex"><span style="width:{pos_w * 100:.0f}%;background:{T["up"] if e["sign"] > 0 else T["down"]};border-radius:4px 0 0 4px"></span>
<span style="width:{(1 - pos_w) * 100:.0f}%;background:{T["down"] if e["sign"] > 0 else T["up"]};opacity:.55;border-radius:0 4px 4px 0"></span></div>
<div style="margin-top:.7rem"><span class="tag {verdict[1]}">{verdict[0]}</span>{f'<span class="tag">{esc(tb["출처"])}</span>' if tb else ""}
{'<span class="tag amber">시나리오 계산에서 제외 (역방향 잡음)</span>' if dropped else ""}</div>
{f'<div class="note">교과서: {esc(tb["근거"])}</div>' if tb else ""}
{sem_summary(e)}
{f'<div class="callout" style="margin-top:.6rem"><b>왜 어긋났나</b><p>{esc(MISMATCH_NOTE[(e["cause"], e["effect"])])}</p></div>' if (e["cause"], e["effect"]) in MISMATCH_NOTE else ""}
</div>''')
        yr = {k: v for k, v in e["by_year"].items() if k != "None"}
        if yr:
            fig = go.Figure(go.Bar(x=list(yr), y=list(yr.values()), marker_color=T["sky"], hovertemplate="%{x}: %{y}문장<extra></extra>"))
            fig.update_xaxes(showgrid=False, tickfont=dict(size=10, color=T["faint"]), nticks=8)
            fig.update_yaxes(showgrid=True, gridcolor=T["line"], tickfont=dict(size=10, color=T["faint"]))
            H('<div class="note" style="margin:.2rem 0 0">연도별 근거 문장 수</div>')
            st.plotly_chart(base_fig(fig, 150, bargap=0.25), use_container_width=True, config=PCFG, key="yr")

    # ---- 근거 패널
    H('<div class="step"><span class="n">근거</span><span class="t">Evidence · 의사록 원문</span>'
      '<span class="q">주황 선은 관계의 다수 방향과 반대로 읽힌 문장입니다</span></div>')
    flt = st.segmented_control("문장 고르기", ["전체", "다수 방향과 같은 문장", "다수 방향과 반대인 문장"], default="전체",
                               key="evflt", label_visibility="collapsed")
    ev = e.get("evidence", [])
    if flt == "다수 방향과 같은 문장":
        ev = [s for s in ev if s.get("sign") == e["sign"]]
    elif flt == "다수 방향과 반대인 문장":
        ev = [s for s in ev if s.get("sign") is not None and s["sign"] != e["sign"]]
    note = None
    if not ev and e.get("evidence"):
        note = ("고른 조건에 맞는 문장이 저장된 근거 안에 없습니다. 근거는 관계마다 다수 방향 최대 30개, "
                "반대 방향 최대 10개만 저장합니다." if e.get("sem") else
                "이 그래프는 다수 방향과 같은 문장만 근거로 저장했습니다.")
    H(f'<div class="panel">{evidence_html(ev, 10, e["sign"], note)}'
      f'<div class="note">저장된 근거는 관계마다 최근 회의 순으로 다수 방향 최대 30개'
      f'{", 반대 방향 최대 10개" if e.get("sem") else ""}입니다. 전체 {e["support"]}문장 중 일부입니다.</div></div>')


# =====================================================================================
# 페이지: 이론 비교
# =====================================================================================
def page_theory():
    page_head("이론 비교", "의사록에서 배운 관계의 부호를 교과서(학습자료 「매크로 분석과 실전 투자 의사결정」과 표준 거시경제)와 "
                         "맞춰 봅니다. 맞는 관계보다 어긋난 관계를 먼저 보여 줍니다.")
    cmp = cmpj.get(gkey, {}).get("comparison", [])
    if not cmp:
        st.info("교과서 비교 파일이 없습니다. `python -m macropath.build --model auto` 를 실행하세요.")
        return
    ok = [r for r in cmp if r["판정"] == "일치"]
    bad = [r for r in cmp if r["판정"] == "부호 반대"]
    miss = [r for r in cmp if r["판정"] == "발견 안 됨"]
    left, right = st.columns([1, 1.7])
    with left:
        fig = go.Figure(go.Pie(values=[len(ok), len(bad), len(miss)], labels=["일치", "불일치", "미발견"], hole=0.74,
                               sort=False, direction="clockwise", marker=dict(colors=[T["sky"], T["amber"], T["line2"]]),
                               textinfo="none", hovertemplate="%{label} %{value}개<extra></extra>"))
        fig.add_annotation(text=f'<b>{len(ok) / len(cmp):.1%}</b>', x=0.5, y=0.55, showarrow=False,
                           font=dict(size=30, color=T["text"], family="IBM Plex Mono, monospace"))
        fig.add_annotation(text="부호 일치율", x=0.5, y=0.4, showarrow=False, font=dict(size=12, color=T["muted"]))
        st.plotly_chart(base_fig(fig, 250), use_container_width=True, config=PCFG, key="donut")
        kpis([("일치", f'{len(ok)}<small>개</small>', "", ""), ("불일치", f'<span style="color:{T["amber"]}">{len(bad)}</span><small>개</small>', "", ""),
              ("미발견", f'{len(miss)}<small>개</small>', "", "")], cols=3)
        H(f'<div class="note">사전에 고른 {len(cmp)}개 관계 기준이며 그래프 전체({len(G["edges"])}개)의 정확도가 아닙니다. '
          f'지금 보는 그래프: {esc(src)}</div>')
    with right:
        H(f'<div class="step" style="margin-top:0"><span class="t">부호가 어긋난 관계 {len(bad)}개</span>'
          f'<span class="q">원문을 다시 읽어 확인한 원인</span></div>')
        for r in bad:
            c, t = r["원인"], r["결과"]
            sgn = lambda s: "양(+)" if s == "+" else "음(−)"
            H(f'''<div class="panel" style="border-color:var(--amber)"><div class="edge-h"><span class="e">{esc(c)} → {esc(t)}</span>
<span class="tag">{esc(r["출처"])}</span></div>
<div class="kpis" style="--cols:3;margin:.4rem 0 .5rem">
<div class="kpi"><div class="l">이론</div><div class="v t" style="color:{T["text"]}">{sgn(r["교과서 부호"])}</div></div>
<div class="kpi"><div class="l">모델이 읽은 부호</div><div class="v t" style="color:{T["amber"]}">{sgn(r["학습 부호"])}</div></div>
<div class="kpi"><div class="l">방향 일치도 · 근거</div><div class="v t">{r["일치도"]:.1%}<small>{r["지지 문장 수"]}문장</small></div></div></div>
<div class="note" style="color:var(--text2);font-size:.86rem">{esc(MISMATCH_NOTE.get((c, t), "원문 근거를 확인하세요."))}</div></div>''')
            st.button(f"{c} → {t} 근거 문장 보기", key=f"bad_{c}_{t}", on_click=go_page, args=("graph",),
                      kwargs={"g_focus": c, "g_edge": f"{c}→{t}"})
    H('<div class="step"><span class="t">관계 전체</span><span class="q">불일치 행은 강조했습니다</span></div>')
    rows = "".join(
        f'<tr class="{"bad" if r["판정"] == "부호 반대" else ""}"><td>{esc(r["원인"])} → {esc(r["결과"])}</td>'
        f'<td class="n">{esc(r["교과서 부호"])}</td><td class="n" style="color:{T["amber"] if r["판정"] == "부호 반대" else T["text2"]}">'
        f'{esc(r["학습 부호"] or "–")}</td><td class="n">{r["지지 문장 수"] or 0}</td>'
        f'<td style="width:22%">{meter(r["일치도"] or 0) if r["일치도"] else ""}<span class="note mono">{(r["일치도"] or 0):.1%}</span></td>'
        f'<td>{esc(r["출처"])}</td><td><span class="tag {"sky" if r["판정"] == "일치" else "amber" if r["판정"] == "부호 반대" else ""}">{esc(r["판정"])}</span></td>'
        f'<td class="note">{esc(r["근거"])}</td></tr>' for r in cmp)
    H(f'<div class="panel"><table class="t"><thead><tr><th>관계</th><th>이론</th><th>모델</th><th>근거 문장</th><th>일치도</th>'
      f'<th>출처</th><th>판정</th><th>교과서 설명</th></tr></thead><tbody>{rows}</tbody></table></div>')
    nv = cmpj.get(gkey, {}).get("novel", [])
    if nv:
        with st.expander(f"교과서에는 없지만 의사록이 반복해서 말한 관계 {len(nv)}개"):
            H("".join(f'<span class="tag {"up" if e["sign"] > 0 else "down"}" style="margin-bottom:.4rem">{esc(e["cause"])} → {esc(e["effect"])} '
                      f'{"+" if e["sign"] > 0 else "−"} · {e["support"]}문장 · {e["agreement"]:.0%}</span>' for e in nv))


# =====================================================================================
# 페이지: 실험 결과
# =====================================================================================
M4_NAME = {"majority": "다수결 (하한)", "bow_lr": "BoW", "tfidf_lr": "TF-IDF", "w2v_lr": "Word2Vec 평균", "ft_lr": "FastText 평균",
           "bilstm_bpe_w2v": "BiLSTM(BPE) + Word2Vec", "bilstm_bpe_ft": "BiLSTM(BPE) + FastText", "cnn_char": "1D CNN (문자)",
           "cnn_bpe": "1D CNN (BPE)", "lstm_char": "단방향 LSTM (문자)", "lstm_bpe": "단방향 LSTM (BPE)", "bigru_char": "BiGRU (문자)",
           "bigru_bpe": "BiGRU (BPE)", "bilstm_char": "BiLSTM (문자)", "bilstm_bpe": "BiLSTM (BPE)", "transformer_char": "Transformer (문자)",
           "transformer_bpe": "Transformer (BPE)", "transformer_char_mlm": "Transformer + MLM (문자)", "transformer_bpe_mlm": "Transformer + MLM (BPE)"}


def lab_v3():
    """최종(v3) 결과: M4 수업 기술 비교와 train3 효과, 인과 그래프 단위 비교. 숫자는 artifacts/m4_t3·pipeline_eval에서 읽는다."""
    cmp_ = load_json("m4_t3/compare_vs_base.json")
    pe = load_json("pipeline_eval/results.json")
    if not (cmp_ or pe):
        return False
    step("1", "M4 · 언급 의미 분류: 수업 기술 비교", "정답 라벨로 학습, 네 판단(유형·측면·방향·사실성) 평균 F1, seed 3개 평균")
    if cmp_:
        sets = [x for x in dict.fromkeys(r["set"] for r in cmp_) if x not in ("majority",)]
        pick = st.segmented_control("평가셋", sets, default="G-test", key="lab_m4_set") or "G-test"
        rows = sorted([r for r in cmp_ if r["set"] == pick and r["model"] != "majority"], key=lambda r: r["B_s"])
        names = [M4_NAME.get(r["model"], r["model"]) for r in rows]
        fig = go.Figure([go.Bar(y=names, x=[r["A_s"] for r in rows], orientation="h", name="정답 550문장", marker_color=T["line2"],
                                hovertemplate="%{y}: %{x:.3f}<extra>train3 전</extra>"),
                         go.Bar(y=names, x=[r["B_s"] for r in rows], orientation="h", name="+ 어려운 사례 150문장 (train3)",
                                marker_color=[T["sky"] if r["lo"] > 0 else T["muted"] for r in rows],
                                text=[f'{r["B_s"]:.3f}{" ▲" if r["lo"] > 0 else (" ▼" if r["hi"] < 0 else "")}' for r in rows],
                                textposition="outside", hovertemplate="%{y}: %{x:.3f}<extra>train3 후</extra>")])
        fig.update_xaxes(showgrid=True, gridcolor=T["line"], tickfont=dict(color=T["faint"]), range=[0, max(r["B_s"] for r in rows) * 1.18])
        fig.update_yaxes(tickfont=dict(color=T["text2"]))
        st.plotly_chart(base_fig(fig, 40 + 26 * len(rows), barmode="group", bargap=0.25,
                                 legend=dict(orientation="h", y=1.04, x=0, font=dict(color=T["text2"]))),
                        use_container_width=True, config=PCFG, key="lab_m4")
        n_up = sum(r["lo"] > 0 for r in rows)
        H(f'<div class="note">▲ = train3를 더한 뒤 유의하게 오름 (짝지은 부트스트랩 95% 구간이 0을 넘음): {n_up}/{len(rows)}개 모델. '
          'BERT식 사전학습(MLM)이 가장 효과가 컸고, TF-IDF는 싸고 강한 기준선이다. 앱은 G-dev 최고인 TF-IDF를 쓴다.</div>')
    if pe:
        step("2", "인과 그래프 단위: 규칙 · 신경망 · 혼합", "7개 평가셋 합계, 문서 단위 그래프 F1 (노트북 19)")
        pooled = {}
        for b in pe.get("bootstrap", []):
            if b["queue"] == "평가셋 합계":
                pooled.setdefault(b["level"], {})[b["A"]] = b["A_s"]
                pooled[b["level"]][b["B"]] = b["B_s"]
        sel = pe.get("selected", {})
        keys = {"L2": [("규칙 v3", "규칙 v3"), ("신경망 (G-dev 최고)", sel.get("L2", {}).get("신경망")),
                       ("혼합 (G-dev 최고)", sel.get("L2", {}).get("혼합")), ("규칙 v3.1 + M4 (앱)", "규칙 v3.1")],
                "L3": [("규칙 v3", "규칙 v3"), ("신경망 (G-dev 최고)", sel.get("L3", {}).get("신경망")),
                       ("혼합 (G-dev 최고)", sel.get("L3", {}).get("혼합")), ("규칙 v3.1 + M4 (앱)", "혼합: 규칙 v3.1 + M4(MLM)")]}
        c1, c2 = st.columns(2)
        for col, lv, title in ((c1, "L2", "변수와 방향까지 맞히기 (L2)"), (c2, "L3", "의미까지 맞히기 (L3)")):
            vals = [(lab, pooled.get(lv, {}).get(k)) for lab, k in keys[lv]]
            vals = [(lab, v) for lab, v in vals if v is not None]
            if not vals:
                continue
            with col:
                fig = go.Figure(go.Bar(x=[l for l, _ in vals], y=[v for _, v in vals], text=[f"{v:.3f}" for _, v in vals],
                                       textposition="outside", marker_color=[T["sky"] if v == max(x for _, x in vals) else T["line2"]
                                                                             for _, v in vals]))
                fig.update_yaxes(showgrid=True, gridcolor=T["line"], tickfont=dict(color=T["faint"]),
                                 range=[0, max(v for _, v in vals) * 1.3])
                fig.update_xaxes(tickfont=dict(color=T["text2"]))
                H(f'<div class="note" style="margin:0"><b>{title}</b></div>')
                st.plotly_chart(base_fig(fig, 260), use_container_width=True, config=PCFG, key=f"lab_g_{lv}")
        H('<div class="note">변수·방향은 규칙이 가장 정확했고(규칙 → 혼합 −0.019, 규칙 → 신경망 −0.091, 둘 다 유의), 의미까지 보면 규칙에 M4를 '
          '붙인 조합이 가장 높다(+0.049, 유의). 그래서 앱은 규칙 v3.1로 뼈대를 만들고 M4로 의미를 붙인다. 절대 점수는 아직 낮다.</div>')
    st.write("")
    H('<div class="step"><span class="t">처음 실험 (v1)</span><span class="q">규칙이 만든 라벨로 M1·M2·M3를 학습한 첫 비교. 최종 결과는 위에 있습니다</span></div>')
    return True


def page_lab():
    page_head("실험 결과", "위에는 최종 결과(M4 수업 기술 비교, 인과 그래프 단위 비교)를, 아래에는 처음(v1) 실험 결과를 보여 줍니다. "
                         "자세한 수치와 해석은 코드설명서 6·7장에 있습니다.")
    lab_v3()
    df = results_table()
    if df is None:
        st.info("결과표가 없습니다. `python -m macropath.report` 를 실행하세요.")
        return
    TASK = {"M1": ("m1", "변수·방향 태깅"), "M2": ("m2", "문장 유형"), "M3": ("m3", "인과 관계")}
    METRIC = {"Gold 정답": "gold", "약한 라벨 test": "test", "Holdout (사전 밖)": "holdout"}
    c1, c2 = st.columns([1, 2])
    task = c1.segmented_control("과제", list(TASK), default="M1", key="lab_task")
    metric = c2.segmented_control("평가 기준", list(METRIC), default="Gold 정답", key="lab_metric")
    task, metric = task or "M1", metric or "Gold 정답"
    col = METRIC[metric]
    sub = df[df["task"] == TASK[task][0]].copy()
    if col == "holdout" and task != "M1":
        st.info("Holdout(사전에서 뺀 표현) 평가는 M1에서만 했습니다.")
        col = "gold"
        metric = "Gold 정답"

    def name(r):
        enc = "Transformer 튜닝" if "튜닝" in r["encoder"] else ("BiLSTM" if r["encoder"] == "bilstm" else "Transformer")
        tag = " · 규칙 v2 라벨" if str(r.get("silver", "")).strip() == "silver v2" else ""
        return f'{enc} · {"BPE" if r["tokenizer"] == "bpe" else "Char"}{tag}'
    sub["name"] = sub.apply(name, axis=1)
    sub = sub.sort_values(col + "_m", ascending=False)
    mx = max(sub[col + "_m"].max(), 0.01)
    left, right = st.columns([1.3, 1])
    with left:
        defn = {"gold": {"m1": "변수·방향 완전 일치 F1", "m2": "문장 유형 macro-F1", "m3": "정답 언급 위 관계 macro-F1"},
                "test": {"m1": "개체 micro-F1", "m2": "macro-F1", "m3": "macro-F1"},
                "holdout": {"m1": "개체 micro-F1", "m2": "", "m3": ""}}[col][TASK[task][0]]
        bars = "".join(
            f'<div class="lb {"top" if i == 0 else ""}"><div class="r"><span><i>{i + 1:02d}</i>{esc(r["name"])}</span>'
            f'<b>{r[col + "_m"]:.1%}<small>±{r[col + "_s"] * 100:.1f}</small></b></div>'
            f'<div class="bar"><span style="width:{r[col + "_m"] / mx * 100:.1f}%"></span></div></div>'
            for i, (_, r) in enumerate(sub.iterrows()))
        H(f'<div class="panel"><h3>{task} {TASK[task][1]} · {esc(metric)}</h3><div class="sub">{defn} · 시드 3개 평균 ± 표준편차</div>{bars}'
          f'<div class="note">약한 라벨 test는 사전 규칙이 만든 라벨을 얼마나 따라 하는지, Gold는 검수한 정답 380문장에서의 점수입니다. '
          f'M1의 test와 Gold는 지표 정의가 다릅니다.</div></div>')
    with right:
        # 튜닝 전후
        base = df[(df["encoder"] == "transformer") & (df["tokenizer"] == "char")]
        tuned = df[df["encoder"].str.contains("튜닝")]
        xs = ["M1", "M2", "M3"]
        y0 = [base[base["task"] == t.lower()][col + "_m"].iloc[0] for t in xs]
        y1 = [tuned[tuned["task"] == t.lower()][col + "_m"].iloc[0] for t in xs]
        fig = go.Figure([go.Bar(x=xs, y=y0, name="튜닝 전", marker_color=T["line2"], text=[f"{v:.3f}" for v in y0]),
                         go.Bar(x=xs, y=y1, name="튜닝 후", marker_color=T["sky"], text=[f"{v:.3f}" for v in y1])])
        fig.update_traces(textposition="outside", cliponaxis=False, textfont=dict(family="IBM Plex Mono, monospace", size=11))
        fig.update_yaxes(showgrid=True, gridcolor=T["line"], tickfont=dict(color=T["faint"]), range=[0, max(y0 + y1) * 1.25])
        fig.update_xaxes(tickfont=dict(color=T["text2"]))
        with st.container(border=True):
            H(f'<div class="ch"><h3>Transformer · Char 튜닝 전후</h3>'
              f'<div class="sub">임베딩 초기화와 학습률·epoch를 검증 점수로 골랐습니다 · {esc(metric)}</div></div>')
            st.plotly_chart(base_fig(fig, 270, showlegend=True, barmode="group", bargap=0.35,
                                     legend=dict(orientation="h", y=1.12, x=0, font=dict(color=T["text2"]))),
                            use_container_width=True, config=PCFG, key="tune")
            H('<div class="note">BiLSTM은 기본 설정 그대로라 튜닝 예산이 다릅니다.</div>')

    # Holdout 히트맵
    hm = holdout_matrix()
    left, right = st.columns([1, 1])
    with left:
        if hm is not None:
            expr = [c for c in hm.columns if c != "전체"]
            fig = go.Figure(go.Heatmap(z=hm[expr].values, x=expr, y=list(hm.index), zmin=0, zmax=1,
                                       colorscale=[[0, T["raised"]], [1, "#1D4ED8"]], xgap=3, ygap=3,
                                       text=[[f"{v:.2f}" for v in row] for row in hm[expr].values], texttemplate="%{text}",
                                       textfont=dict(family="IBM Plex Mono, monospace", size=11, color="#E5EAF2"), showscale=False,
                                       hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
            fig.update_xaxes(tickfont=dict(color=T["text2"]), side="top")
            fig.update_yaxes(tickfont=dict(color=T["text2"]), autorange="reversed")
            with st.container(border=True):
                H('<div class="ch"><h3>사전에서 뺀 표현을 알아보는가 (RQ3)</h3>'
                  '<div class="sub">M1 홀드아웃 표현별 재현율 · 설정별 시드 평균. 띄어쓰기만 다른 표현은 잡지만 '
                  '\'인플레이션\'·\'집값\'·\'코스피\' 같은 새 단어는 거의 못 잡습니다.</div></div>')
                st.plotly_chart(base_fig(fig, 260, margin=dict(l=8, r=8, t=30, b=8)), use_container_width=True, config=PCFG, key="hm")
    with right, st.container(border=True):
            scope_lab = {"전체 380": "all", "test 300": "test", "holdout 80": "holdout"}
            bsall = gold.get("bootstrap") or {}
            H('<div class="ch"><h3>최고 모델 − 사전 규칙 (Gold)</h3>'
              f'<div class="sub">문장 단위 짝지은 부트스트랩 {bsall.get("n_boot", 1000)}회 · 95% 구간 · 단위 %p</div></div>')
            scope = st.segmented_control("범위", list(scope_lab), default="전체 380", key="bs_scope", label_visibility="collapsed") or "전체 380"
            b = bsall.get(scope_lab[scope], {})
            names = [("m1_strict", "M1 완전 일치"), ("m1_lenient", "M1 구간 겹침"), ("m1_var", "M1 변수만"),
                     ("m2_macro", "M2 macro-F1"), ("m2_acc", "M2 정확도"), ("pair", "인과 쌍 F1")]
            names = [(k, n) for k, n in names if k in b]
            if names:
                ys = [n for _, n in names][::-1]
                vals = [b[k] for k, _ in names][::-1]
                cols = [T["sky"] if v["lo"] > 0 else T["up"] if v["hi"] < 0 else T["amber"] for v in vals]
                fig = go.Figure(go.Scatter(
                    x=[v["diff"] * 100 for v in vals], y=ys, mode="markers", marker=dict(size=11, color=cols),
                    error_x=dict(type="data", symmetric=False, array=[(v["hi"] - v["diff"]) * 100 for v in vals],
                                 arrayminus=[(v["diff"] - v["lo"]) * 100 for v in vals], color=T["muted"], thickness=2, width=6),
                    customdata=[[v["model"], v["silver"], v["lo"] * 100, v["hi"] * 100] for v in vals],
                    hovertemplate="%{y}<br>차이 %{x:+.1f}%p [%{customdata[2]:+.1f}, %{customdata[3]:+.1f}]"
                                  "<br>모델 %{customdata[0]:.3f} · 사전 %{customdata[1]:.3f}<extra></extra>"))
                m = max(max(abs(v["lo"]), abs(v["hi"])) for v in vals) * 100 * 1.15
                fig.add_vline(x=0, line=dict(color=T["text2"], width=1))
                fig.update_xaxes(range=[-m, m], showgrid=True, gridcolor=T["line"], zeroline=False, ticksuffix="",
                                 tickfont=dict(family="IBM Plex Mono, monospace", color=T["faint"]))
                fig.update_yaxes(tickfont=dict(color=T["text2"]))
                fig.add_annotation(x=-m * 0.97, y=-0.9, text="← 사전 규칙이 나음", showarrow=False, xanchor="left",
                                   font=dict(size=11, color=T["muted"]))
                fig.add_annotation(x=m * 0.97, y=-0.9, text="모델이 나음 →", showarrow=False, xanchor="right",
                                   font=dict(size=11, color=T["muted"]))
                st.plotly_chart(base_fig(fig, 280, margin=dict(l=8, r=8, t=8, b=8)), use_container_width=True, config=PCFG, key="forest")
                H(f'<div class="legend"><span style="--c:{T["up"]}">구간 전체가 0 아래: 사전 우위</span>'
                  f'<span style="--c:{T["amber"]}">0을 포함: 차이 불확실</span><span style="--c:{T["sky"]}">구간 전체가 0 위: 모델 우위</span></div>'
                  '<div class="note">\'최고 모델\'은 여러 실험 중 Gold 점수가 가장 높은 것을 고른 것이라 모델 쪽에 약간 유리합니다.</div>')

    with st.expander("실험별 상세 표"):
        rows = "".join(f'<tr><td>{r["task"].upper()}</td><td>{esc(r["encoder"])}</td><td>{esc(r["tokenizer"])}</td>'
                       + "".join(f'<td class="n">{esc(r[c])}</td>' for c in ("val", "test", "holdout", "gold"))
                       + f'<td class="n">{int(r["params"]):,}</td><td class="n">{int(r["train_items"]):,}</td><td class="n">{r["sec"]}</td></tr>'
                       for _, r in df.iterrows())
        H(f'<table class="t"><thead><tr><th>과제</th><th>인코더</th><th>토크나이저</th><th>val</th><th>test(약한 라벨)</th>'
          f'<th>holdout</th><th>gold</th><th>파라미터</th><th>학습 샘플</th><th>시간(초)</th></tr></thead><tbody>{rows}</tbody></table>')


# =====================================================================================
# 페이지: 문장 분석기
# =====================================================================================
ANALYZER_EXAMPLES = [
    "기준금리 상승으로 소비와 투자가 감소할 것으로 전망된다",
    "유가 상승으로 물가 오름세가 확대될 경우 기준금리 인상 압력이 커질 수 있음",
    "미 국채금리 상승으로 원/달러 환율이 큰 폭 상승하였음",
    "가계대출은 증가세 둔화가 다소 주춤한 모습을 보였다",
    "소비자물가 상승세가 둔화되었음",
    "소비자물가가 하락하였음",
    "기준금리 인하 기대가 커지면서 시장금리가 하락하였음",
    "기준금리를 인하하면서 시장금리가 하락하였음",
]


DIR_CLS = {"상승": "up", "하락": "down"}


def page_analyzer():
    page_head("문장 분석기", "학습한 모델이 문장 하나를 어떻게 읽고 구조화하는지 단계별로 보여 줍니다. "
                          "M1이 변수와 방향을, M2가 문장 유형을, M3가 인과 관계를, M4가 변수의 의미(수준·속도, 실제·기대)를 찾습니다.")

    def _ex():
        if st.session_state.get("sx_pick"):
            st.session_state.sent = st.session_state.sx_pick
            st.session_state.sx_pick = None
    sv = st.text_area("문장", value=st.session_state.sent, height=80, label_visibility="collapsed")
    if sv != st.session_state.sent:
        st.session_state.sent = sv
    st.pills("예시", ANALYZER_EXAMPLES, key="sx_pick", on_change=_ex, label_visibility="collapsed")
    p2 = load_pipeline()
    modes = ["최종 (규칙 v3.1 + M4)"] + (["v1 학습 모델", "v1 사전 규칙", "나란히 비교"] if p2 else ["v1 사전 규칙", "나란히 비교"])
    c1, c2 = st.columns([3, 1])
    with c1:
        mode = st.segmented_control("읽는 방법", modes, default=modes[0], key="an_mode") or modes[0]
    with c2:
        st.button("이 문장으로 시나리오 분석", type="primary", use_container_width=True, on_click=go_page,
                  args=("scenario",), kwargs={"q": st.session_state.sent})
    s = st.session_state.sent.strip()
    if not s:
        return
    if mode == "나란히 비교":
        a, b = st.columns(2)
        with a:
            nlp_cards(s, label_sentence(s), "v1 사전 규칙 (처음 만든 방법)", compact=True)
        with b:
            nlp_cards(s, read_v3(s), "최종: 규칙 v3.1 + M4", compact=True)
    elif mode.startswith("최종"):
        ch = m4_choices()
        m4 = None
        if len(ch) > 1:
            best = max(ch, key=lambda x: x[2])[0]
            opts = {f"{lab}{' (앱 기본)' if nm == best else ''}": nm for nm, lab, _ in ch}
            opts["두 모델 나란히"] = "both"
            pick = st.segmented_control("M4 모델", list(opts), default=next(k for k, v in opts.items() if v == best),
                                        key="m4_pick")
            m4 = opts.get(pick) if pick else None
            H('<div class="note" style="margin:-.2rem 0 .4rem">앱 기본은 검증셋(G-dev) 점수로 고른 모델입니다. '
              '최종 시험(G-test)에서는 Transformer+MLM이 가장 높았습니다. 인과 그래프와 시나리오는 앱 기본 모델로 만들었습니다.</div>')
        nlp_cards(s, read_v3(s), m4=m4)
    else:
        rec = p2(s) if (mode == "v1 학습 모델" and p2) else label_sentence(s)
        nlp_cards(s, rec)


# =====================================================================================
{"overview": page_overview, "scenario": page_scenario, "graph": page_graph, "theory": page_theory,
 "lab": page_lab, "analyzer": page_analyzer}[st.session_state.page]()
