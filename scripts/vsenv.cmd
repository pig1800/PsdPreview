@echo off
rem Runs the given command inside a VS 2026 developer environment (with Ninja on PATH) for
rem x64, or for ARM64 when PP_ARCH=arm64 (cross-compiling from x64, or native on ARM64).
set "PP_WANT_ARCH=x64"
if /i "%PP_ARCH%"=="arm64" set "PP_WANT_ARCH=arm64"
if defined VSCMD_VER if /i "%VSCMD_ARG_TGT_ARCH%"=="%PP_WANT_ARCH%" goto run
if defined VSCMD_VER (
    set "INCLUDE="
    set "LIB="
    set "LIBPATH="
)
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
if /i "%PP_WANT_ARCH%"=="arm64" (
    if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (set "VCVARS=vcvarsarm64.bat") else (set "VCVARS=vcvarsamd64_arm64.bat")
) else (
    if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" (set "VCVARS=vcvarsarm64_amd64.bat") else (set "VCVARS=vcvars64.bat")
)
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\%VCVARS%" >nul || exit /b 1
:run
where ninja >nul 2>&1 || set "PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
%*
