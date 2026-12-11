@echo off
setlocal
rem ===================================================================
rem  Build the Strata qwen4exp engine for RTX 2080 Ti (Turing sm_75).
rem  Output: <repo>\build\strata.exe
rem  Adjust VSROOT / CUDA paths below if your install differs.
rem ===================================================================
set "VSCMD_SKIP_SENDTELEMETRY=1"
set "REPO=%~dp0.."
set "VSROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
set "VS_CMAKE=%VSROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake"
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"
set "CUDACXX=%CUDA_BIN%\nvcc.exe"
set "PYTHONUTF8=1"

if not exist "%REPO%\build" mkdir "%REPO%\build"

call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" > "%REPO%\build\build.log" 2>&1
if errorlevel 1 exit /b %errorlevel%

set "PATH=%CUDA_BIN%;%VS_CMAKE%\Ninja;%PATH%"

"%VS_CMAKE%\CMake\bin\cmake.exe" -S "%REPO%\engine" -B "%REPO%\build" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=75 ^
  -DSTRATA_GEOMETRY=q4_lite ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_BUILD_INKLING=OFF ^
  -DSTRATA_BUILD_INKLING2=OFF >> "%REPO%\build\build.log" 2>&1
if errorlevel 1 exit /b %errorlevel%

"%VS_CMAKE%\CMake\bin\cmake.exe" --build "%REPO%\build" --target strata --parallel >> "%REPO%\build\build.log" 2>&1
exit /b %errorlevel%