@echo off
setlocal EnableExtensions
REM Train Strict Local urban co COMA, khong loc Pareto (py -3.13, channel-seed 2027).
REM Bam dup de chay. Neu bi dung giua chung, bam dup lai: file nay tu resume
REM tu checkpoint gan nhat (latest_resume.pt, luu sau moi global episode).
REM Trong luc train: KHONG sua file .py, KHONG nang cap Python 3.13/torch.
cd /d "%~dp0"
title Urban - COMA - no Pareto - full training
set "OUT=training_outputs_urban_no_pareto_seed2027_710global"
set "PY=py -3.13"
set "ARGS=--channel-model urban --channel-seed 2027 --training-seed 2027 --coordination-mode none --global-episodes 710 --warmup-global-episodes 10 --device cpu --torch-num-threads 4 --output-dir .\%OUT%"

%PY% -c "import sys; print('Python', sys.version)" || (
  echo [!] Khong chay duoc "py -3.13". Hay cai Python 3.13 roi chay lai.
  pause
  exit /b 1
)
%PY% -c "import torch, gymnasium, numpy, matplotlib; print('torch', torch.__version__, '| gymnasium', gymnasium.__version__, '| numpy', numpy.__version__)" || (
  echo [!] Python 3.13 thieu thu vien. Cai bang: py -3.13 -m pip install torch gymnasium numpy matplotlib
  pause
  exit /b 1
)

if exist "%OUT%\checkpoints\final_model.pt" (
  echo Run nay da train xong: %OUT%\checkpoints\final_model.pt - khong chay lai de tranh ghi de.
  pause
  exit /b 0
)

set "RESUME_ARG="
if exist "%OUT%\checkpoints\latest_resume.pt" (
  set "RESUME_ARG=--resume .\%OUT%\checkpoints\latest_resume.pt"
  echo RESUME tu %OUT%\checkpoints\latest_resume.pt
  goto run
)
if exist "%OUT%\" (
  echo [!] Thu muc %OUT% da co du lieu nhung chua co latest_resume.pt
  echo     ^(run dung truoc khi xong global episode dau tien^).
  echo     Hay doi ten hoac xoa thu muc do roi bam dup lai de chay moi.
  pause
  exit /b 1
)
echo Bat dau run moi: %OUT%

:run
echo Bat dau luc %DATE% %TIME%  (dung de may sleep trong luc train)
echo.
%PY% -u run_pareto_global.py %ARGS% %RESUME_ARG%
set "RC=%ERRORLEVEL%"
echo.
echo Ket thuc luc %DATE% %TIME%
if "%RC%"=="0" (
  echo Train xong. Ket qua nam trong %OUT%
) else (
  echo [!] Dung voi ma loi %RC%. Bam dup lai file nay de resume tu checkpoint gan nhat.
)
pause
exit /b %RC%
