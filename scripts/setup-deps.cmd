@echo off
rem Downloads and prepares third_party\ (Intel IPP static NuGet package for x64, mozjpeg built from
rem source, Little CMS 2 source - compiled by the main CMake build).
rem Needs: curl + tar (built into Windows 10+), CMake, VS 2026 C++ tools (+ NASM for x64; ARM64 tools for arm64).
rem Usage: setup-deps.cmd [arm64] [third_party_dir]
rem   (default): prepares x64 dependencies (Intel IPP, x64 mozjpeg, lcms2, and the x64 CUDA runtime
rem              library if the installed CUDA Toolkit has none: the one for Windows on Arm doesn't).
rem   arm64:     prepares ARM64 dependencies only (lcms2, ARM64 Neon mozjpeg into third_party\mozjpeg-arm64).
setlocal
rem %~dp0 is re-resolved against the current directory when the script was called by a relative
rem path, so it is wrong after the pushd below: keep it.
set "SCRIPTS=%~dp0"
set "ARM64="
if /i "%~1"=="arm64" (
    set "ARM64=1"
    shift /1
)
set "TP=%~1"
if "%TP%"=="" set "TP=%SCRIPTS%..\third_party"
for %%i in ("%TP%") do set "TP=%%~fi"
set "IPP_VER=2026.1.0.761"
set "MOZJPEG_VER=4.1.5"
set "LCMS2_VER=2.20"
set "CUDART_VER=13.0.96"
set "CUDACRT_VER=13.0.88"
rem Use the Windows-bundled tools (a GNU tar on PATH would treat "C:" as a remote host).
set "TAR=%SystemRoot%\System32\tar.exe"
set "CURL=%SystemRoot%\System32\curl.exe"
if not exist "%TP%\dl" mkdir "%TP%\dl"

rem psd_sdk is a git submodule (github.com/pig1800/psd_sdk, the fork with the fixes PsdPreview needs).
if exist "%SCRIPTS%..\external\psd_sdk\src\Psd\PsdDecompressRle.cpp" goto ipp
echo === psd_sdk submodule
git -C "%SCRIPTS%.." submodule update --init --recursive || exit /b 1

:ipp
if defined ARM64 goto lcms2
if exist "%TP%\ipp-static-pkg\build\native\win-x64\ippimt.lib" goto cudart
echo === Intel IPP %IPP_VER%
"%CURL%" -fsSL -o "%TP%\dl\ipp-static.nupkg" "https://api.nuget.org/v3-flatcontainer/intelipp.static.win-x64/%IPP_VER%/intelipp.static.win-x64.%IPP_VER%.nupkg" || exit /b 1
mkdir "%TP%\ipp-static-pkg" 2>nul
"%TAR%" -xf "%TP%\dl\ipp-static.nupkg" -C "%TP%\ipp-static-pkg" || exit /b 1

:cudart
rem cudart_static.lib and its headers from NVIDIA's redistributable packages (CMakeLists.txt uses
rem them when present). cudart goes last: its .lib marks a complete download.
if defined CUDA_PATH if exist "%CUDA_PATH%\lib\x64\cudart_static.lib" goto mozjpeg
if exist "%TP%\cuda-x64\lib\x64\cudart_static.lib" goto mozjpeg
echo === CUDA runtime %CUDART_VER% (x64)
mkdir "%TP%\cuda-x64" 2>nul
call :fetch_cuda cuda_crt %CUDACRT_VER% || exit /b 1
call :fetch_cuda cuda_cudart %CUDART_VER% || exit /b 1

:mozjpeg
rem Built against the static CRT (/MT) like everything else, so psdpreview_native.dll needs no VC++ runtime.
rem The marker file tells a static-CRT build apart from an older /MD one, which gets rebuilt.
if exist "%TP%\mozjpeg\static-crt.txt" goto lcms2
if exist "%TP%\mozjpeg" rmdir /s /q "%TP%\mozjpeg"
echo === mozjpeg %MOZJPEG_VER%
call :fetch_mozjpeg || exit /b 1
if exist "%TP%\mozjpeg-build" rmdir /s /q "%TP%\mozjpeg-build"
set "MOZ_X64_CMAKE="
if /i "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "MOZ_X64_CMAKE=-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=AMD64"
call "%SCRIPTS%vsenv.cmd" cmake -S "%TP%\mozjpeg-src" -B "%TP%\mozjpeg-build" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    %MOZ_X64_CMAKE% ^
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=OFF ^
    -DPNG_SUPPORTED=OFF -DWITH_CRT_DLL=OFF -DREQUIRE_SIMD=ON "-DCMAKE_INSTALL_PREFIX=%TP%\mozjpeg" || exit /b 1
call "%SCRIPTS%vsenv.cmd" cmake --build "%TP%\mozjpeg-build" --target install || exit /b 1
rmdir /s /q "%TP%\mozjpeg-build"
echo mozjpeg %MOZJPEG_VER% built with the static CRT (/MT)> "%TP%\mozjpeg\static-crt.txt"

:lcms2
if exist "%TP%\lcms2-src\include\lcms2.h" goto mozjpeg_arm64
echo === Little CMS %LCMS2_VER%
"%CURL%" -fsSL -o "%TP%\dl\lcms2.tar.gz" "https://github.com/mm2/Little-CMS/archive/refs/tags/lcms%LCMS2_VER%.tar.gz" || exit /b 1
mkdir "%TP%\lcms2-src" 2>nul
"%TAR%" -xzf "%TP%\dl\lcms2.tar.gz" -C "%TP%\lcms2-src" --strip-components=1 || exit /b 1

:mozjpeg_arm64
if not defined ARM64 goto done
if exist "%TP%\mozjpeg-arm64\neon-fdct-fixed.txt" goto done
if exist "%TP%\mozjpeg-arm64" rmdir /s /q "%TP%\mozjpeg-arm64"
echo === mozjpeg %MOZJPEG_VER% for ARM64
call :fetch_mozjpeg || exit /b 1
rem Fix for the Neon forward DCT, which overflows on blocks that mozjpeg's deringing pushed
rem past 255 (see the patch). git apply works outside a repository; the ceiling stops it from
rem taking the enclosing checkout for one. Skipped if already applied.
pushd "%TP%\mozjpeg-src" || exit /b 1
set "GIT_CEILING_DIRECTORIES=%TP%"
git apply --reverse --check -p0 "%SCRIPTS%mozjpeg-neon-fdct.patch" 2>nul || git apply -p0 "%SCRIPTS%mozjpeg-neon-fdct.patch" || (popd & exit /b 1)
set "GIT_CEILING_DIRECTORIES="
popd
if exist "%TP%\mozjpeg-build-arm64" rmdir /s /q "%TP%\mozjpeg-build-arm64"
rem Cross-compiled (or native on ARM64); CMAKE_SYSTEM_PROCESSOR makes mozjpeg build its Neon intrinsics.
set "PP_ARCH=arm64"
call "%SCRIPTS%vsenv.cmd" cmake -S "%TP%\mozjpeg-src" -B "%TP%\mozjpeg-build-arm64" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=ARM64 ^
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=OFF ^
    -DPNG_SUPPORTED=OFF -DWITH_CRT_DLL=OFF -DREQUIRE_SIMD=ON "-DCMAKE_INSTALL_PREFIX=%TP%\mozjpeg-arm64" || exit /b 1
call "%SCRIPTS%vsenv.cmd" cmake --build "%TP%\mozjpeg-build-arm64" --target install || exit /b 1
rmdir /s /q "%TP%\mozjpeg-build-arm64"
echo mozjpeg %MOZJPEG_VER% for ARM64 built with the static CRT (/MT)> "%TP%\mozjpeg-arm64\static-crt.txt"
echo with scripts\mozjpeg-neon-fdct.patch> "%TP%\mozjpeg-arm64\neon-fdct-fixed.txt"

:done
rmdir /s /q "%TP%\dl" 2>nul
echo third_party ready: %TP%
exit /b 0

:fetch_cuda
"%CURL%" -fsSL -o "%TP%\dl\%~1.zip" "https://developer.download.nvidia.com/compute/cuda/redist/%~1/windows-x86_64/%~1-windows-x86_64-%~2-archive.zip" || exit /b 1
"%TAR%" -xf "%TP%\dl\%~1.zip" -C "%TP%\cuda-x64" --strip-components=1 || exit /b 1
exit /b 0

:fetch_mozjpeg
if exist "%TP%\mozjpeg-src\CMakeLists.txt" exit /b 0
"%CURL%" -fsSL -o "%TP%\dl\mozjpeg.tar.gz" "https://github.com/mozilla/mozjpeg/archive/refs/tags/v%MOZJPEG_VER%.tar.gz" || exit /b 1
mkdir "%TP%\mozjpeg-src" 2>nul
"%TAR%" -xzf "%TP%\dl\mozjpeg.tar.gz" -C "%TP%\mozjpeg-src" --strip-components=1 || exit /b 1
exit /b 0
