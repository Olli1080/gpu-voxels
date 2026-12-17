# Quick test run for the Vulkan build: starts test_vulkan.exe directly (no ctest, one process for all cases) and leaves out
# the slow tests unless asked. The full suite (ctest, ~13 min) stays the check before a commit / push.
#
#   tools\quick_test.ps1                          all cases except the slow ones, on both GPUs (about 3 minutes)
#   tools\quick_test.ps1 -Filter '*JumpFlood*'    only matching cases (gtest filter, ':' separated)
#   tools\quick_test.ps1 -Changed                 the cases of the test files that git shows as changed / new in tests/vulkan
#   tools\quick_test.ps1 -Device 1                one GPU only (0 = GTX 1060, 1 = Intel UHD 770; other machines: see Get-CimInstance Win32_VideoController)
#   tools\quick_test.ps1 -Build                   build test_vulkan first (Debug)
#   tools\quick_test.ps1 -Slow                    include the slow tests
#   tools\quick_test.ps1 -List                    only print the filter that would be used
param(
    [string]$Filter = '*',
    [switch]$Changed,
    [switch]$Slow,
    [switch]$Build,
    [switch]$List,
    [int[]]$Device = @(0, 1)
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# Cases that take more than 30 s each (measured 2026-12-17: together 421 of 784 s of the full run).
$slowCases = @(
    'VulkanTest.CheckpointFrontierOfTreeCollision',
    'VulkanTest.CheckpointBytesPerVoxel',
    'VulkanTest.OctreePackFreeSpaceMatchesReference',
    'VulkanTest.OctreeSensorInsertMatchesReference'
)

if ($Changed) {
    $files = @(git status --porcelain -- tests/vulkan tests/octree | ForEach-Object { $_.Substring(3).Trim() } | Where-Object { $_ -like '*.cpp' })
    $names = foreach ($f in $files) {
        Select-String -Path $f -Pattern '^\s*TEST(_F|_P)?\(\s*(\w+)\s*,\s*(\w+)' | ForEach-Object { "$($_.Matches[0].Groups[2].Value).$($_.Matches[0].Groups[3].Value)" }
    }
    if (-not $names) { Write-Host 'No changed test cases found.'; exit 0 }
    $Filter = ($names | Sort-Object -Unique) -join ':'
}

$unfiltered = (-not $Changed) -and $Filter -eq '*'   # (PowerShell variable names are case-insensitive: $filter would be $Filter)
$effective = $Filter
if (-not $Slow) {
    $join = if ($effective.Contains('-')) { ':' } else { '-' }  # a filter that already has a negative part gets the slow cases appended to it
    $effective = $effective + $join + ($slowCases -join ':')
}
Write-Host "filter: $effective"
if ($List) { exit 0 }

if (-not $env:VULKAN_SDK) { $env:VULKAN_SDK = 'C:\VulkanSDK\1.4.363.0' }
if ($Build) {
    cmake --build build/vulkan --config Debug --target test_vulkan --parallel 2
    if ($LASTEXITCODE -ne 0) { Write-Host 'BUILD FAILED'; exit 1 }
}

$failed = $false
$watch = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($d in $Device) {
    $env:GVL_VULKAN_DEVICE = "$d"
    Write-Host "=== device $d ==="
    $ErrorActionPreference = 'Continue'   # the library logs to stderr; that is not an error
    $out = & build/vulkan/tests/vulkan/Debug/test_vulkan.exe "--gtest_filter=$effective" 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $out | Select-String -Pattern '^\[  (FAILED|PASSED)|^\[==========\] .* ran|tests? FAILED|SKIPPED\]' | ForEach-Object { $_.Line }
    if ($code -ne 0) { $failed = $true; $out | Select-String -Pattern '^\[  FAILED  \]' | ForEach-Object { $_.Line } }
}
Remove-Item Env:GVL_VULKAN_DEVICE -ErrorAction SilentlyContinue
if ($unfiltered) {
    # the two backend-independent executables are fast; include them in an unfiltered run
    foreach ($exe in 'build/vulkan/tests/Debug/test_octree_reference.exe', 'build/vulkan/tests/Debug/test_build_config.exe') {
        if (Test-Path $exe) { & $exe --gtest_brief=1 | Select-Object -Last 2; if ($LASTEXITCODE -ne 0) { $failed = $true } }
    }
}
Write-Host ("{0:N0} s" -f $watch.Elapsed.TotalSeconds)
if ($failed) { Write-Host 'RESULT: FAILED'; exit 1 }
Write-Host 'RESULT: OK'
