@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  start "ESHARA local server" /min cmd /c "py -m http.server 8000"
) else (
  where python >nul 2>nul
  if %errorlevel%==0 (
    start "ESHARA local server" /min cmd /c "python -m http.server 8000"
  ) else (
    echo Python 3 was not found.
    echo Install Python 3 or open this folder with VS Code Live Server.
    pause
    exit /b 1
  )
)
timeout /t 2 >nul
start "" http://127.0.0.1:8000
 echo ESHARA is running at http://127.0.0.1:8000
 echo Keep the server window open while you use the app.
endlocal
