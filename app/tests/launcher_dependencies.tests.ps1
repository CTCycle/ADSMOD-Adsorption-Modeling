[CmdletBinding()]
param()

# Runs the launcher's own dependency functions against a scripted uv, so no
# package is downloaded and no real environment changes.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-Equal {
    param([object]$Expected, [object]$Actual, [Parameter(Mandatory)][string]$Message)
    if ($Expected -ne $Actual) { throw "Assertion failed: $Message (expected '$Expected', got '$Actual')" }
}

$launcher = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'setup_and_maintenance.ps1'
$ast = [System.Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$null, [ref]$null)
$needed = @('Read-StateFile', 'Get-StateValue', 'Write-StateFile', 'Test-BackendPackageInstalled', 'Get-RecordedBackendProfile', 'Sync-BackendEnvironment', 'Assert-LastExitCode', 'Set-RuntimeEnvironment', 'Invoke-BackendPython')
foreach ($definition in $ast.FindAll({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -in $needed }, $false)) {
    . ([scriptblock]::Create($definition.Extent.Text))
}
function Write-Step([string]$Message) { }
function Write-Ok([string]$Message) { }
function Write-Warn([string]$Message) { $script:Warnings += $Message }
function Get-PythonVersion([string]$PythonExe) { return $PythonVersion }
function Get-BackendDependencyFingerprint { return 'current' }
function Ensure-CacheLayout { }
# The scripted uv fails to sync deep learning, as it does without a network.
function Invoke-FakeUv {
    $script:Calls += , ($args -join ' ')
    $global:LASTEXITCODE = if ($script:UvFails -or $args -contains 'ml') { 1 } else { 0 }
}

$root = Join-Path ([System.IO.Path]::GetTempPath()) "adsmod-launcher-$([guid]::NewGuid().ToString('N'))"
$BackendDir = $root
$VenvDir = Join-Path $root '.venv'
$VenvPython = Join-Path $VenvDir 'python.exe'
$BackendDependencyStateFile = Join-Path $VenvDir 'state.json'
$DependencyStateSchemaVersion = 1
$PythonVersion = '3.14.7'
$PythonExe = 'python.exe'
$UvExe = 'Invoke-FakeUv'
$sitePackages = Join-Path $VenvDir 'Lib\site-packages'

try {
    New-Item -ItemType Directory -Path $sitePackages -Force | Out-Null
    Set-Content -LiteralPath $VenvPython -Value ''

    # A missing or corrupt record is rebuilt from the installed packages.
    Assert-Equal 'Standard/Base' ((Get-RecordedBackendProfile).PSObject.Properties.Value -join '/') 'an empty environment has the default profile'
    New-Item -ItemType Directory -Path (Join-Path $sitePackages 'torch-2.10.0+cu130.dist-info') | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $sitePackages 'pytest-9.0.0.dist-info') | Out-Null
    foreach ($content in @($null, '{"install', '{"schemaVersion": 1}')) {
        if ($null -ne $content) { Set-Content -LiteralPath $BackendDependencyStateFile -Value $content }
        Assert-Equal 'Development/ML' ((Get-RecordedBackendProfile).PSObject.Properties.Value -join '/') "installed packages define the profile when the record is '$content'"
    }

    # A record wins over the packages: an interrupted uninstall must not come back.
    Set-Content -LiteralPath $BackendDependencyStateFile -Value '{"installationType": "Standard", "featureSet": "Base"}'
    Assert-Equal 'Standard/Base' ((Get-RecordedBackendProfile).PSObject.Properties.Value -join '/') 'a recorded profile is kept'

    # A failed deep learning sync falls back to the core and keeps the profile.
    Set-Content -LiteralPath $BackendDependencyStateFile -Value '{"installationType": "Standard", "featureSet": "ML"}'
    $script:Calls = @(); $script:Warnings = @(); $script:UvFails = $false
    Sync-BackendEnvironment -InstallationType 'Standard'
    Assert-Equal 2 $script:Calls.Count 'the core is synced after deep learning failed'
    Assert-Equal 'sync --locked --inexact --python python.exe --no-dev' $script:Calls[1] 'the core sync keeps the packages that are installed'
    Assert-Equal 1 $script:Warnings.Count 'the user is told'
    Assert-Equal 'ML' (Get-RecordedBackendProfile).FeatureSet 'the profile still asks for deep learning'

    # A core failure still stops the launch.
    $script:UvFails = $true
    $failed = $false
    try { Sync-BackendEnvironment -InstallationType 'Standard' } catch { $failed = $true }
    Assert-Equal $true $failed 'a failed core sync is an error'
    # GitHub Actions ends the step with this value; the failure above was scripted.
    $global:LASTEXITCODE = 0

    # A uv run that may change the environment holds the dependency lock.
    function Test-BackendDependenciesCurrent { return $false }
    function Enter-DependencyLock { $script:Calls += , 'lock'; return 'held' }
    function Exit-DependencyLock($Stream) { $script:Calls += , "unlock $Stream" }
    $script:Calls = @(); $script:UvFails = $false
    Invoke-BackendPython -Arguments @('-V')
    Assert-Equal 'lock|unlock held' (($script:Calls[0], $script:Calls[2]) -join '|') 'the lock surrounds uv'
    Assert-Equal $true $script:Calls[1].StartsWith('run --locked') 'uv runs inside the lock'

    # Personal uv settings are dropped; network settings are kept.
    $directories = 'UvCacheDir', 'PipCacheDir', 'NpmCacheDir', 'RuntimeCacheDir', 'PythonCacheDir', 'PytestCacheDir', 'PytestTempDir', 'RuffCacheDir', 'MypyCacheDir', 'CoverageDir', 'PlaywrightCacheDir', 'RuntimeTempDir', 'AppDir', 'NodeDir', 'UvDir'
    foreach ($name in $directories) { Set-Variable -Name $name -Value $root }
    $saved = @{}
    Get-ChildItem Env: | ForEach-Object { $saved[$_.Name] = $_.Value }
    try {
        $env:UV_FROZEN = '1'; $env:UV_INDEX_URL = 'http://127.0.0.1:9'; $env:UV_HTTP_TIMEOUT = '90'
        Set-RuntimeEnvironment
        Assert-Equal $false (Test-Path Env:UV_FROZEN) 'UV_FROZEN is dropped'
        Assert-Equal $false (Test-Path Env:UV_INDEX_URL) 'UV_INDEX_URL is dropped'
        Assert-Equal '90' $env:UV_HTTP_TIMEOUT 'UV_HTTP_TIMEOUT is kept'
        Assert-Equal $root $env:UV_CACHE_DIR 'the project cache is used'
    } finally {
        Get-ChildItem Env: | Where-Object { -not $saved.ContainsKey($_.Name) } | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
        foreach ($name in $saved.Keys) { Set-Item -LiteralPath "Env:$name" -Value $saved[$name] }
    }
    Write-Host 'Launcher dependency tests passed.'
} finally {
    if (Test-Path -LiteralPath $root) { Remove-Item -LiteralPath $root -Recurse -Force }
}
