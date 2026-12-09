@echo off
chcp 65001 > nul
REM Build the GitHub / Streamlit Cloud folder from the submission folder (run make_submission.bat first).
cd /d %~dp0..
set PYTHONUTF8=1
python scripts\prepare_github.py || goto FAIL
echo.
echo 끝: submission\MacroPath_github  (DEPLOY.md 에 앱 올리는 순서)
goto END
:FAIL
echo.
echo 실패했습니다. 위 오류 메시지를 복사해 주세요.
:END
pause
