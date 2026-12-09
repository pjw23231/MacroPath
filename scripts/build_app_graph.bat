@echo off
chcp 65001 > nul
REM Build the final app graph: rules v3.1 read all minutes, M4 adds meaning to each mention.
REM Usage: activate the venv, then  scripts\build_app_graph.bat   (CPU, a few minutes)
cd /d %~dp0..
set PYTHONUTF8=1

python -m macropath.build_v3 || goto FAIL
echo.
echo 끝: artifacts\graph_v3.json, artifacts\textbook_comparison_v3.json
echo 앱 켜기: run_platform.bat  (사이드바 '그래프 출처' 첫 항목이 최종 그래프)
goto END
:FAIL
echo.
echo 실패했습니다. 위 오류 메시지를 복사해 주세요.
:END
pause
