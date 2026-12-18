@echo off
rem Starts without a window: closing a console window would stop the run. Output: data\qlib\logs
cd /d D:\DataMining
set FORWARD_SHADOW_TRIGGER=windows_scheduler
start "" D:\DataMining\.venv\Scripts\pythonw.exe data_pipeline\run_hidden.py data_pipeline.run_daily_forward_shadow
