param(
    [string]$RepoUrl = "https://github.com/ggml-org/llama.cpp.git",
    [string]$Commit = "47c786924ad1ab7e91da2cdc72fcdb563780c2bd",
    [string]$Directory = "third_party/llama.cpp",
    [string]$Generator = "Visual Studio 18 2026",
    [switch]$Clean
)

# Fetch and build the pinned llama.cpp revision used by ZOE.
#
# The build is intentionally conservative for the validation host: baseline
# AVX only, no AVX2/FMA/F16C/BMI2/AVX-512/AMX, no OpenMP, static libraries,
# single-job builds. Output paths match build.rs:
#   build/src/Release/llama.lib
#   build/ggml/src/Release/{ggml,ggml-base,ggml-cpu}.lib
#
# The checkout is pinned by commit. Re-running with a matching checkout only
# rebuilds what CMake considers stale; use -Clean for a reproducible rebuild.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$target = Join-Path $repoRoot $Directory
$build = Join-Path $target "build"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git was not found on PATH."
}
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "cmake was not found on PATH."
}

# 1. Materialize the pinned revision.
if (-not (Test-Path (Join-Path $target ".git"))) {
    if (Test-Path $target) {
        throw "$target exists but is not a git checkout. Move it aside or pass -Directory."
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
    Write-Host "Cloning $RepoUrl into $target"
    & git clone --filter=blob:none --no-checkout $RepoUrl $target
    if ($LASTEXITCODE -ne 0) { throw "git clone failed with exit code $LASTEXITCODE" }
}

$head = (& git -C $target rev-parse HEAD 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $head) {
    # No checkout yet: fetch the pinned commit (tags fallback covers servers
    # that refuse fetch-by-sha).
    & git -C $target fetch --depth 1 origin $Commit
    if ($LASTEXITCODE -ne 0) {
        & git -C $target fetch --tags origin
        if ($LASTEXITCODE -ne 0) { throw "git fetch failed with exit code $LASTEXITCODE" }
    }
    & git -C $target checkout --detach $Commit
    if ($LASTEXITCODE -ne 0) { throw "git checkout $Commit failed" }
} elseif ($head.Trim() -ne $Commit) {
    Write-Host "Checkout is $($head.Trim()); switching to $Commit"
    & git -C $target fetch --tags origin
    if ($LASTEXITCODE -ne 0) { throw "git fetch failed with exit code $LASTEXITCODE" }
    & git -C $target checkout --detach $Commit
    if ($LASTEXITCODE -ne 0) { throw "git checkout $Commit failed" }
}

$head = (& git -C $target rev-parse HEAD).Trim()
if ($head -ne $Commit) {
    throw "llama.cpp HEAD is $head, expected $Commit"
}
Write-Host "llama.cpp pinned at $head"

# 2. Configure a static, baseline-AVX build.
if ($Clean -and (Test-Path $build)) {
    Write-Host "Removing $build"
    Remove-Item -Recurse -Force $build
}

$env:CMAKE_BUILD_PARALLEL_LEVEL = "1"
$configure = @(
    "-S", $target,
    "-B", $build,
    "-G", $Generator,
    "-A", "x64",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_CPU=ON",
    "-DGGML_CPU_ALL_VARIANTS=OFF",
    "-DGGML_BACKEND_DL=OFF",
    "-DGGML_AVX=ON",
    "-DGGML_AVX2=OFF",
    "-DGGML_AVX_VNNI=OFF",
    "-DGGML_AVX_VNNI_INT8=OFF",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX512_VBMI=OFF",
    "-DGGML_AVX512_VNNI=OFF",
    "-DGGML_AVX512_BF16=OFF",
    "-DGGML_AMX_TILE=OFF",
    "-DGGML_AMX_INT8=OFF",
    "-DGGML_AMX_BF16=OFF",
    "-DGGML_FMA=OFF",
    "-DGGML_F16C=OFF",
    "-DGGML_BMI2=OFF",
    "-DGGML_OPENMP=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_VULKAN=OFF",
    "-DGGML_SYCL=OFF",
    "-DGGML_HIP=OFF",
    "-DGGML_METAL=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_OPENSSL=OFF"
)

Write-Host "Configuring with generator '$Generator' (AVX only; no AVX2/FMA/F16C/BMI2)"
& cmake @configure
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with exit code $LASTEXITCODE" }

# 3. Build the static libraries with one job.
Write-Host "Building llama target (Release, parallel=1)"
& cmake --build $build --config Release --target llama --parallel 1
if ($LASTEXITCODE -ne 0) { throw "cmake build failed with exit code $LASTEXITCODE" }

# 4. Verify the exact files build.rs links.
$required = @(
    (Join-Path $build "src\Release\llama.lib"),
    (Join-Path $build "ggml\src\Release\ggml.lib"),
    (Join-Path $build "ggml\src\Release\ggml-base.lib"),
    (Join-Path $build "ggml\src\Release\ggml-cpu.lib"),
    (Join-Path $target "include\llama.h"),
    (Join-Path $target "ggml\include\ggml.h")
)
foreach ($path in $required) {
    if (-not (Test-Path $path)) {
        throw "required native artifact is missing: $path"
    }
}
Get-ChildItem (Join-Path $build "src\Release"), (Join-Path $build "ggml\src\Release") -Filter *.lib |
    Select-Object FullName, Length |
    Format-Table -AutoSize

Write-Host "Native backend is ready. Rebuild ZOE with: cargo build --release -j 1"
