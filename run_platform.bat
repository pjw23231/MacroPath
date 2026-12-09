@echo off
REM MacroPath Research Platform (dark theme applies to this app only)
cd /d "%~dp0"
where uv 2>NUL && goto UV
python -c "import plotly" 2>NUL || python -m pip install plotly
python -m streamlit run apps\macropath_platform.py --theme.base dark --theme.primaryColor "#2563EB" --theme.backgroundColor "#0B1120" --theme.secondaryBackgroundColor "#151E2E" --theme.textColor "#E5EAF2"
goto END
:UV
uv run python -c "import plotly" 2>NUL || uv pip install plotly
uv run streamlit run apps\macropath_platform.py --theme.base dark --theme.primaryColor "#2563EB" --theme.backgroundColor "#0B1120" --theme.secondaryBackgroundColor "#151E2E" --theme.textColor "#E5EAF2"
:END
pause
