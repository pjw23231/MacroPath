"""GitHub 공개 저장소 + Streamlit Community Cloud 배포용 폴더 만들기.

    python scripts/prepare_github.py      # make_submission 결과를 복사해 submission/MacroPath_github/ 를 만든다

make_submission.py가 이미 걸러 낸 제출 폴더(신문 원문·시세 원자료·API 키 없음)를 그대로 쓰고, 배포에 필요한 파일만 더한다.
  apps/requirements.txt   앱만 돌리는 최소 패키지. 지금 PC의 버전으로 고정 (TF-IDF M4 모델이 pickle이라 버전이 같아야 열림)
  .streamlit/config.toml  run_platform.bat과 같은 어두운 테마
  .gitignore              실행 부산물
  DEPLOY.md               Streamlit Community Cloud에 올리는 순서
Streamlit Cloud는 메인 파일(apps/macropath_platform.py) 옆의 requirements.txt를 먼저 읽는다.
루트의 requirements.txt(torch 등 학습용 전체)는 PC에서 재현할 때 쓴다.
"""
from __future__ import annotations

import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "submission" / "MacroPath_소스코드"
OUT = ROOT / "submission" / "MacroPath_github"
APP_PKGS = ["streamlit", "pandas", "numpy", "scipy", "scikit-learn", "plotly"]

CONFIG = """[theme]
base = "dark"
primaryColor = "#2563EB"
backgroundColor = "#0B1120"
secondaryBackgroundColor = "#151E2E"
textColor = "#E5EAF2"

[server]
headless = true
"""
GITIGNORE = """__pycache__/
*.pyc
.ipynb_checkpoints/
.streamlit/secrets.toml
.env
*key*.txt
"""


def pinned() -> str:
    lines = ["# 앱(apps/macropath_platform.py)만 돌리는 최소 패키지. prepare_github.py가 이 PC의 버전으로 고정했다.",
             "# 학습·재현용 전체 패키지는 저장소 루트의 requirements.txt"]
    for p in APP_PKGS:
        try:
            lines.append(f"{p}=={version(p)}")
        except PackageNotFoundError:
            lines.append(p)
    return "\n".join(lines) + "\n"


def deploy_md(py: str) -> str:
    return f"""# 앱을 인터넷에 올리기 (Streamlit Community Cloud, 무료)

1. https://share.streamlit.io 에 GitHub 계정으로 로그인한다.
2. **Create app → Deploy a public app from GitHub**를 누른다.
3. 아래처럼 채운다.
   - Repository: 이 저장소 (예: `내아이디/MacroPath`)
   - Branch: `main`
   - Main file path: `apps/macropath_platform.py`
   - App URL: 원하는 주소 (예: `macropath`)
4. **Advanced settings**에서 Python 버전을 **{py}**로 고른다 (M4 모델을 만든 PC와 같은 버전).
5. **Deploy**를 누르면 몇 분 뒤 앱이 열린다. 주소를 README 맨 위에 적어 두면 된다.

- 패키지는 `apps/requirements.txt`(앱 전용, 버전 고정)를 쓴다. torch 없이 돈다: 앱의 M4는 TF-IDF 모델이다.
- 앱이 한동안 쓰이지 않으면 잠든다. 다시 열면 1분 정도 뒤 깨어난다.
- 코드를 고쳐 GitHub에 올리면 앱이 자동으로 다시 배포된다.
"""


def main():
    if not SRC.exists():
        sys.exit("먼저 scripts\\make_submission.bat 을 실행하세요 (submission/MacroPath_소스코드 가 없음)")
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    (OUT / "apps" / "requirements.txt").write_text(pinned(), encoding="utf-8")
    (OUT / ".streamlit").mkdir(exist_ok=True)
    (OUT / ".streamlit" / "config.toml").write_text(CONFIG, encoding="utf-8")
    (OUT / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    (OUT / "DEPLOY.md").write_text(deploy_md(py), encoding="utf-8")
    need = ["apps/macropath_platform.py", "artifacts/graph_v3.json", "experiments_m4_export/tfidf_lr_s42/model.pkl",
            "artifacts/v4/verified.json", "artifacts/pipeline_eval/results.json", "artifacts/m4_t3/compare_vs_base.json"]
    miss = [n for n in need if not (OUT / n).exists()]
    big = [(p.relative_to(OUT).as_posix(), p.stat().st_size) for p in OUT.rglob("*") if p.is_file() and p.stat().st_size > 50e6]
    n = sum(1 for p in OUT.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"[done] {OUT}  ({n}개 파일, {size / 1e6:.1f} MB), Python {py}")
    print("       앱 패키지:", ", ".join(l for l in pinned().splitlines() if not l.startswith("#")))
    print("       앱에 필요한 파일:", "모두 있음" if not miss else f"없음 → {miss}")
    print("       50MB 넘는 파일:", big or "없음 (GitHub 한 파일 한도 100MB)")


if __name__ == "__main__":
    main()
