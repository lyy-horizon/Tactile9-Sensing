@echo off
cd /d "%~dp0"
py -X utf8 sampler.pyw
if errorlevel 1 pause
