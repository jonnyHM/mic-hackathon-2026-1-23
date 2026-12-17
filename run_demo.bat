@echo off
REM Runs the bundled synthetic sample and opens the result page. Run from the repository folder after installing.
call .venv\Scripts\activate.bat
aidic demo --out results_demo
start "" results_demo\index.html
