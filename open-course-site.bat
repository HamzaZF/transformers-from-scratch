@echo off
rem Double-click this file to start the Transformers from Scratch website
rem and open it in your browser. Keep the window open while you study;
rem close it (or press Ctrl+C) to stop the site.
title Transformers from Scratch - course site
cd /d "%~dp0web"
if not exist node_modules (
  echo Installing the site's packages, first run only...
  call npm install
)
echo.
echo Starting the course site. Your browser will open in a few seconds.
echo Keep this window open. Close it to stop the site.
echo.
call npm run dev -- --open
pause
