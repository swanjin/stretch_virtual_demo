@echo off
REM Start the Mimi online server + a Cloudflare quick tunnel for a rehearsal.
REM The server opens in its own window; this window runs the tunnel and prints the PUBLIC URL.
REM NOTE: each run gets a NEW random *.trycloudflare.com URL. Keep this window open during the study.

start "Mimi online server (keep open)" "C:\Users\jinsw\AppData\Local\Programs\Python\Python314\python.exe" "%~dp0app.py"
echo Waiting for the server to boot...
timeout /t 4 >nul
echo.
echo === Public URL will appear below (share the https://...trycloudflare.com link) ===
echo.
"C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://localhost:5000
