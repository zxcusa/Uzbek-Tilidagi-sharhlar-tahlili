@echo off
chcp 65001 >nul
cd /d "%~dp0"
title GuestPulse — Uzbek Sentiment AI Dashboard

echo ===================================================
echo   GuestPulse ishga tushirilmoqda...
echo ===================================================
echo.

set "PY_CMD="
where python >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=py -3"
    )
)

if "%PY_CMD%"=="" (
    echo [XATO] Python topilmadi! Iltimos, Python 3.10+ o'rnating.
    pause
    exit /b 1
)

%PY_CMD% -c "import fastapi, uvicorn, sklearn, pandas, joblib" >nul 2>&1
if not %errorlevel%==0 (
    echo Kerakli kutubxonalar o'rnatilmoqda...
    %PY_CMD% -m pip install -r requirements.txt
    if not %errorlevel%==0 (
        echo [XATO] Kutubxonalarni o'rnatib bo'lmadi. Internetni tekshiring.
        pause
        exit /b 1
    )
)

echo Server ishga tushmoqda: http://127.0.0.1:8000
echo Brauzer avtomatik ochiladi. To'xtatish uchun ushbu oynani yoping.
echo.

start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
%PY_CMD% -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
