@echo off
cd /d D:\DataMining
set FORWARD_SHADOW_TRIGGER=windows_scheduler
D:\DataMining\.venv\Scripts\python.exe -m data_pipeline.run_daily_forward_shadow
