"""제출용 폴더 만들기: 코드·노트북·문서·숫자 결과만 모으고, 이용 조건상 내보내면 안 되는 것은 뺀다.

    python scripts/make_submission.py            # submission/MacroPath_소스코드/ 와 같은 이름의 .zip
    python scripts/make_submission.py --dry      # 무엇이 들어가고 빠지는지만 출력

넣는 것 (허용 목록)
  README.md, requirements.txt, run_platform.bat, macropath/, apps/, tests/, scripts/, docs/, notebooks/
  artifacts/ 의 숫자 결과(아래 '빼는 것' 제외), 앱용 그래프(graph_v3.json 등, 금통위 의사록에서만 만든 것)
  experiments*/ 의 config·history·metrics (가중치 .pt 등은 뺌), experiments_m4_export/tfidf_lr_s42 (앱의 M4)
  data/gold_v3·data/gold·data/diagnostic 의 라벨 (아래 검사 통과분만)

빼는 것
  - 신문 말뭉치(국립국어원): 원문 재배포 금지. 원문 폴더 전체를 빼고, 넣는 파일 안에 신문 문장이 들어 있는지 검사한다.
    노트북은 신문 문장이 나온 셀의 출력만 지우고, 다른 파일은 통째로 뺀다. 노트북 10·11·12(신문 표집·봉인)는 출력을 모두 지운다.
  - 시세(KRX·공공데이터포털)·ECOS 원자료와 그것을 그대로 옮긴 표(artifacts/v4/sector_daily.csv)
  - API 키 파일. 넣는 모든 파일에 키 문자열이 없는지 한 번 더 검사한다.
  - 다른 프로젝트에서 가져온 외부 데이터(data/external), 원문·전처리 말뭉치(data/raw*, data/processed*), 예측 파일(preds_*)
결과는 MANIFEST.md(넣은 것·뺀 것·이유·검사 결과)로 남긴다.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "MacroPath_소스코드"
OUT = ROOT / "submission" / NAME

INCLUDE = ["README.md", "requirements.txt", "run_platform.bat",
           "macropath/**/*.py", "macropath/README.md", "apps/*.py", "tests/**/*.py", "scripts/**/*.bat", "scripts/**/*.py",
           "docs/**/*.md", "notebooks/*.ipynb",
           "artifacts/**/*.json", "artifacts/**/*.md", "artifacts/**/*.csv",
           "experiments*/**/config.json", "experiments*/**/history.json", "experiments*/**/metrics.json",
           "experiments_m4_export/tfidf_lr_s42/*",
           "data/gold_v3/labels_*.jsonl", "data/gold/*.jsonl", "data/diagnostic/*"]
EXCLUDE = {
    "**/preds_*.json": "문장 원문이 든 예측 파일 (신문·공공문서 평가셋 포함)",
    "artifacts/analysis_v3/errors_*.csv": "문장 원문이 든 오류 목록",
    "artifacts/gold_eval/selected_predictions.jsonl": "문장 원문이 든 예측 파일",
    "artifacts/v4/sector_daily.csv": "시세 원자료를 그대로 옮긴 일별 표 (KRX 이용 조건)",
    "data/gold_v3/labels_OOD-news*.jsonl": "신문 말뭉치 문장 (재배포 금지)",
    "**/*key*.txt": "API 키",
    "**/.env": "비밀 값",
    "scripts/legacy/**": "v1·v2 일괄 실행 (재현용 아님)",
    "**/__pycache__/**": "실행 부산물",
}
NEWS_NOTEBOOKS = ("10_", "11_", "12_")       # 신문 표집·봉인 노트북: 출력 전부 지움
KEY_FILES = ["data/external/market/api_key.txt", "data/external/macro/ecos_key.txt"]
NEWS_SOURCES = ["data/processed_news/*.jsonl", "data/processed_v3r_news/*.jsonl", "data/gold_v3/labels_OOD-news*.jsonl"]
PUBLIC_SOURCES = ["data/processed_public/*.jsonl", "data/processed_v3r_pub/*.jsonl"]
# 금통위 의사록 문장 (공개 자료). 신문이 의사록 문장을 그대로 인용한 경우를 '신문 문장'으로 잘못 세지 않으려고 뺀다
MINUTES_SOURCES = ["data/processed/corpus.jsonl", "data/processed_v3r/*.jsonl", "data/processed_v3/*.jsonl"]
NO_SCAN = ("artifacts/graph_", "artifacts/conditions.json", "artifacts/scenario_examples.json",
           "artifacts/textbook_comparison", "experiments_m4_export/")   # 금통위 의사록에서만 만든 것, 또는 이진 모델
TEXT_EXT = {".json", ".jsonl", ".md", ".csv", ".txt", ".ipynb", ".py", ".bat"}
W = 20   # 문장 일치 검사 창 길이 (공백 뺀 글자 수)


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def match(path: str, pat: str) -> bool:
    if fnmatch.fnmatch(path, pat):
        return True
    return "**/" in pat and fnmatch.fnmatch(path, pat.replace("**/", ""))


def collect():
    files, skipped = {}, {}
    for pat in INCLUDE:
        for p in ROOT.glob(pat):
            if not p.is_file() or "submission" in p.relative_to(ROOT).parts:
                continue
            r = rel(p)
            why = next((w for x, w in EXCLUDE.items() if match(r, x)), None)
            if why:
                skipped[r] = why
            else:
                files[r] = p
    return files, skipped


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


HANGUL = re.compile(r"[가-힣]")


def _korean(w):
    return len(HANGUL.findall(w)) >= W // 2


def windows(texts):
    """검사할 글에서 한글이 절반 이상인 W글자 창을 모두 뽑는다 (공백 제거, 메모리를 아끼려 해시로)."""
    out = set()
    for t in texts:
        t = squash(t)
        for i in range(0, max(0, len(t) - W + 1)):
            w = t[i:i + W]
            if _korean(w):
                out.add(hash(w))
    return out


def _texts(patterns):
    for pat in patterns:
        for p in ROOT.glob(pat):
            with p.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        yield squash(json.loads(line).get("text", ""))
                    except (json.JSONDecodeError, AttributeError):
                        continue


def minutes_set():
    return {hash(t) for t in _texts(MINUTES_SOURCES) if t}


def source_keys(patterns, wins, minutes, log):
    """원문 말뭉치를 한 줄씩 읽어, 문장의 앞 W글자와 가운데 W글자가 둘 다 검사 대상에 있으면 (앞, 가운데) 짝을 모은다.
    의사록에도 있는 문장(신문·공공문서가 의사록을 그대로 인용한 것)과 30글자 미만의 짧은 문장은 세지 않는다."""
    hits = set()
    n = quoted = 0
    for t in _texts(patterns):
        n += 1
        if len(t) < 30:
            continue
        m = (len(t) - W) // 2
        a, b = hash(t[:W]), hash(t[m:m + W])
        if a in wins and b in wins:
            if hash(t) in minutes:
                quoted += 1
                continue
            hits.add((a, b))
    log(f"  원문 {n:,}문장 확인, 검사 대상에 통째로 든 문장 {len(hits)}개 (의사록 인용이라 제외 {quoted}개)")
    return hits


def cell_texts(cell):
    for o in cell.get("outputs", []):
        if "text" in o:
            yield "".join(o["text"]) if isinstance(o["text"], list) else o["text"]
        for v in (o.get("data") or {}).values():
            if isinstance(v, (str, list)):
                yield "".join(v) if isinstance(v, list) else v


def has(text, pairs):
    """글 안에 어떤 원문 문장의 앞 조각과 가운데 조각이 둘 다 있으면 그 문장이 들어 있다고 본다."""
    if not pairs:
        return False
    t = squash(text)
    w = {hash(t[i:i + W]) for i in range(0, max(0, len(t) - W + 1))}
    return any(a in w and b in w for a, b in pairs)


def main(dry=False, no_public=False, log=print):
    files, skipped = collect()
    log(f"[1] 후보 {len(files)}개, 규칙으로 뺀 것 {len(skipped)}개")

    scan = {r: p for r, p in files.items()
            if p.suffix in TEXT_EXT and p.suffix not in (".py", ".bat") and not r.startswith(NO_SCAN)}
    texts = {}
    for r, p in scan.items():
        if r.endswith(".ipynb"):
            nb = json.loads(p.read_text(encoding="utf-8"))
            texts[r] = "\n".join(t for c in nb["cells"] for t in cell_texts(c))
        else:
            texts[r] = p.read_text(encoding="utf-8", errors="replace")
    log(f"[2] 원문 검사 대상 {len(scan)}개 파일")
    wins = windows(texts.values())
    minutes = minutes_set()
    log(f"  의사록 문장 {len(minutes):,}개 (인용 판별용)")
    news = source_keys(NEWS_SOURCES, wins, minutes, log)
    public = source_keys(PUBLIC_SOURCES, wins, minutes, log)

    keys = [k.strip() for f in KEY_FILES if (ROOT / f).exists()
            for k in (ROOT / f).read_text(encoding="utf-8").splitlines() if len(k.strip()) >= 8]
    report = {"news_cleared": {}, "news_dropped": [], "public": [], "key_hits": []}
    for r, p in list(files.items()):
        if p.suffix in TEXT_EXT:
            body = p.read_text(encoding="utf-8", errors="replace")
            if any(k in body for k in keys):
                report["key_hits"].append(r)
                skipped[r] = "API 키 문자열이 들어 있음"
                files.pop(r)
                continue
        if r in texts and not r.endswith(".ipynb") and news and has(texts[r], news):
            report["news_dropped"].append(r)
            skipped[r] = "신문 말뭉치 문장이 들어 있음"
            files.pop(r)
        elif r in texts and public and has(texts[r], public):
            if no_public and not r.endswith(".ipynb"):
                skipped[r] = "공공문서 문장이 들어 있음 (--no-public)"
                files.pop(r)
            else:
                report["public"].append(r)

    if dry:
        log(json.dumps(report, ensure_ascii=False, indent=1))
        return report
    if OUT.exists():
        shutil.rmtree(OUT)
    for r, p in files.items():
        dst = OUT / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        if r.endswith(".ipynb"):
            nb = json.loads(p.read_text(encoding="utf-8"))
            cleared = 0
            for c in nb["cells"]:
                if c.get("cell_type") != "code" or not c.get("outputs"):
                    continue
                if Path(r).name.startswith(NEWS_NOTEBOOKS) or (news and any(has(t, news) for t in cell_texts(c))) or \
                        (no_public and public and any(has(t, public) for t in cell_texts(c))):
                    c["outputs"], c["execution_count"] = [], None
                    cleared += 1
            if cleared:
                report["news_cleared"][r] = cleared
            dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            shutil.copy2(p, dst)

    total = sum(p.stat().st_size for p in files.values())
    lines = [f"# {NAME} 구성", "",
             "`scripts/make_submission.py`가 만든 목록이다. 코드·노트북·문서·숫자 결과만 넣고, 이용 조건상 내보낼 수 없는 원문과 키는 뺐다.", "",
             f"- 넣은 파일: {len(files)}개, {total / 1e6:.1f} MB",
             f"- 규칙으로 뺀 파일: {len(skipped)}개 (아래 표)",
             f"- 신문 문장이 나와 출력을 지운 노트북 셀: {sum(report['news_cleared'].values())}개 "
             f"({', '.join(f'{Path(k).name} {v}' for k, v in report['news_cleared'].items()) or '없음'})",
             f"- 신문 문장이 들어 있어 뺀 파일: {len(report['news_dropped'])}개",
             f"- API 키 문자열 검사: {'통과' if not report['key_hits'] else '키가 든 파일을 뺐음'}",
             f"- 공공문서 문장이 든 파일 (공공누리 출처 표기 대상, 뺄지 확인): {', '.join(report['public']) or '없음'}", "",
             "## 함께 내지 않은 것", "",
             "| 무엇 | 이유 |", "|---|---|",
             "| 신문 말뭉치와 그 전처리본, 신문 평가셋 라벨 | 국립국어원 이용 약정: 연구 목적, 원문 재배포 금지 |",
             "| 시세·거시 원자료 (data/external/market, macro) | KRX·공공데이터포털·ECOS 이용 조건. 계산 결과만 넣음 |",
             "| 원문·전처리 말뭉치 (data/raw*, data/processed*) | 용량, 재현 시 노트북 01·06으로 다시 만듦 |",
             "| 모델 가중치 (.pt) | 용량. 앱에 필요한 M4(TF-IDF)만 넣음 |",
             "| API 키 | 비밀 값 |", "",
             "## 규칙으로 뺀 파일", "", "| 파일 | 이유 |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in sorted(skipped.items())]
    (OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    zp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, Path(NAME) / p.relative_to(OUT))
    log(f"[done] {OUT}  ({len(files)}개 파일, {total / 1e6:.1f} MB) -> {zp.name} {zp.stat().st_size / 1e6:.1f} MB")
    log(f"       신문 셀 출력 지움 {sum(report['news_cleared'].values())}, 신문 파일 뺌 {len(report['news_dropped'])}, "
        f"키 검사 {'통과' if not report['key_hits'] else '실패 → 뺐음'}, 공공문서 포함 {len(report['public'])}개 (MANIFEST.md 확인)")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-public", action="store_true", help="공공문서 문장이 든 라벨 파일을 빼고 노트북 출력도 지운다")
    a = ap.parse_args()
    sys.exit(0 if main(a.dry, a.no_public) is not None else 1)
