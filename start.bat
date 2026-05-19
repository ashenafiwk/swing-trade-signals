@echo off
cd /d %~dp0
echo Starting Swing Trade Signals dashboard...
echo Open http://localhost:8501 in your browser if it doesn't open automatically.
python -m streamlit run app.py
