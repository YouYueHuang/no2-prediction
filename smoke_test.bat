@echo off
REM ============================================================================
REM smoke_test.bat - run in Anaconda Prompt:
REM   1) create conda env "no2" (skipped if it exists)  2) install requirements
REM   3) run run_all_experiments.py with small settings (spring only, Optuna 5 trials)
REM
REM   cd /d C:\Users\ychuang\Desktop\mlflow-exp
REM   smoke_test.bat
REM ============================================================================
setlocal
cd /d "%~dp0"
set ENV_NAME=no2
if not exist logs mkdir logs

call conda env list | findstr /B /C:"%ENV_NAME% " >nul
if errorlevel 1 (
    echo [1/3] Creating conda env %ENV_NAME% ...
    call conda create -y -n %ENV_NAME% python=3.11 || goto :fail
)
call conda activate %ENV_NAME% || goto :fail

echo [2/3] Installing packages ...
python -m pip install -r requirements.txt > logs\pip_install.log 2>&1 || goto :fail
python -c "import xgboost, optuna, pandas, pyarrow; print('xgboost', xgboost.__version__, '| optuna', optuna.__version__, '| pandas', pandas.__version__)" || goto :fail

echo [3/3] Running all experiments (small settings) ...
python run_all_experiments.py --seasons spring --optuna-trials 5 --output-root outputs\smoke || goto :fail

echo.
echo SMOKE TEST PASSED
goto :eof

:fail
echo.
echo SMOKE TEST FAILED - see logs\ (pip_install.log / run_*.log)
exit /b 1
