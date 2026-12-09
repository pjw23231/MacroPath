@echo off
chcp 65001 > nul
REM Build the submission folder and zip: code, notebooks, docs, numeric results only.
REM News text, raw market data and API keys are left out. Run build_app_graph.bat first.
cd /d %~dp0..
set PYTHONUTF8=1

python scripts\make_submission.py || goto FAIL
echo.
echo 끝: submission\MacroPath_소스코드.zip  (submission\MacroPath_소스코드\MANIFEST.md 를 꼭 열어 확인)
goto END
:FAIL
echo.
echo 실패했습니다. 위 오류 메시지를 복사해 주세요.
:END
pause
