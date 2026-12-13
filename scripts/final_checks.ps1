param(
    [switch]$SkipSlow
)

$ErrorActionPreference = "Continue"

$LogDir = "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "final_checks.txt"
"" | Set-Content -Encoding UTF8 $LogFile
Write-Output "Writing final_checks log to: $LogFile"

$VenvBin = ".venv\Scripts"
$PythonExe = Join-Path $VenvBin "python.exe"
$RuffExe = Join-Path $VenvBin "ruff.exe"
$PyreflyExe = Join-Path $VenvBin "pyrefly.exe"
$PytestExe = Join-Path $VenvBin "pytest.exe"
$AlembicExe = Join-Path $VenvBin "alembic.exe"

# Parse .env into a local hashtable WITHOUT loading it into the process environment
$DotEnv = @{}
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $k = $parts[0].Trim()
            $v = $parts[1].Trim().Trim('"').Trim("'")
            $DotEnv[$k] = $v
        }
    }
}

function Invoke-WithCleanMLEnv {
    param([scriptblock]$Action)
    $prefixes = @("DETECTOR_", "VERIFIER_", "STOP_", "REPAIR_", "CHOOSER_", "SPLIT_")
    $saved = @{}
    foreach ($entry in Get-ChildItem Env:) {
        foreach ($pfx in $prefixes) {
            if ($entry.Name.StartsWith($pfx, [System.StringComparison]::OrdinalIgnoreCase)) {
                $saved[$entry.Name] = $entry.Value
                Remove-Item "Env:$($entry.Name)" -ErrorAction SilentlyContinue
                break
            }
        }
    }
    try {
        return (& $Action)
    } finally {
        foreach ($k in $saved.Keys) {
            [Environment]::SetEnvironmentVariable($k, $saved[$k], "Process")
        }
    }
}

$Results = New-Object System.Collections.Generic.List[string]

function Write-Log {
    param([string]$Message)
    Write-Output $Message
    Add-Content -Encoding UTF8 -Path $LogFile -Value $Message
}

function Run-Check {
    param(
        [string]$Name,
        [scriptblock]$Action
    )
    Write-Log "`n--- [$Name] ---"
    $ok = & $Action
    if ($ok) {
        $line = "PASS: $Name"
        $Results.Add($line)
        Write-Log $line
    } else {
        $line = "FAIL: $Name"
        $Results.Add($line)
        Write-Log $line
    }
    return $ok
}

$allOk = $true

$allOk = (Run-Check "ruff check ." {
    & $RuffExe check . 2>&1 | ForEach-Object { Add-Content -Encoding UTF8 -Path $LogFile -Value $_ }
    return ($LASTEXITCODE -eq 0)
}) -and $allOk

$allOk = (Run-Check "pyrefly check src tests scripts" {
    & $PyreflyExe check src tests scripts --python-interpreter-path $PythonExe 2>&1 | ForEach-Object {
        Add-Content -Encoding UTF8 -Path $LogFile -Value $_
    }
    return ($LASTEXITCODE -eq 0)
}) -and $allOk

$allOk = (Run-Check "pytest -q" {
    return (Invoke-WithCleanMLEnv {
        & $PytestExe -q 2>&1 | ForEach-Object { Add-Content -Encoding UTF8 -Path $LogFile -Value $_ }
        return ($LASTEXITCODE -eq 0)
    })
}) -and $allOk

$allOk = (Run-Check "pytest -q -m mysql" {
    return (Invoke-WithCleanMLEnv {
        & $PytestExe -q -m mysql 2>&1 | ForEach-Object { Add-Content -Encoding UTF8 -Path $LogFile -Value $_ }
        return ($LASTEXITCODE -eq 0)
    })
}) -and $allOk

$allOk = (Run-Check "alembic heads (exactly one) & upgrade head on test DB" {
    $headsOut = & $AlembicExe heads 2>&1
    $headsOut | ForEach-Object { Add-Content -Encoding UTF8 -Path $LogFile -Value $_ }
    if ($LASTEXITCODE -ne 0) { return $false }
    $headLines = @($headsOut | Where-Object { $_.ToString().Trim() -ne "" })
    if ($headLines.Count -ne 1) {
        Write-Log "Expected exactly 1 Alembic head, found $($headLines.Count)"
        return $false
    }
    $origMysqlTestUrl = [Environment]::GetEnvironmentVariable("MYSQL_TEST_URL")
    $origDbUrl = [Environment]::GetEnvironmentVariable("DATABASE_URL")
    $testUrl = if ($origMysqlTestUrl) { $origMysqlTestUrl } else { $DotEnv["MYSQL_TEST_URL"] }
    if (-not $testUrl) {
        Write-Log "MYSQL_TEST_URL is not set; cannot run alembic upgrade head on test DB."
        return $false
    }
    if (-not ($testUrl -match "/[^/?]+_test(\?|$)")) {
        Write-Log "Refusing alembic upgrade head: MYSQL_TEST_URL database name must end with _test."
        return $false
    }
    try {
        [Environment]::SetEnvironmentVariable("MYSQL_TEST_URL", $testUrl, "Process")
        [Environment]::SetEnvironmentVariable("DATABASE_URL", $testUrl, "Process")
        & $AlembicExe upgrade head 2>&1 | ForEach-Object {
            $s = $_.ToString() -replace "mysql\+pymysql://[^@\s]+@", "mysql+pymysql://***:***@"
            Add-Content -Encoding UTF8 -Path $LogFile -Value $s
        }
        return ($LASTEXITCODE -eq 0)
    } finally {
        [Environment]::SetEnvironmentVariable("MYSQL_TEST_URL", $origMysqlTestUrl, "Process")
        [Environment]::SetEnvironmentVariable("DATABASE_URL", $origDbUrl, "Process")
    }
}) -and $allOk

$allOk = (Run-Check "secret scan (tracked files & history + untracked artifacts)" {
    $patterns = @("nvapi-[A-Za-z0-9_-]{20,}", "gsk_[A-Za-z0-9_-]{20,}", "AIza[0-9A-Za-z_-]{20,}", "sk-[A-Za-z0-9_-]{20,}")
    $hits = 0
    foreach ($pat in $patterns) {
        $out = & git grep -n -E $pat -- ":(exclude)scripts/final_checks.ps1" ":(exclude)README.md" ":(exclude)docs/*" ":(exclude)tests/test_llm_client.py" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) {
            Write-Log "Tracked secret pattern match ($pat):"
            $out | ForEach-Object { Write-Log "  $_" }
            $hits++
        }
    }
    foreach ($pat in @("nvapi-[A-Za-z0-9_-]{20,}", "gsk_[A-Za-z0-9_-]{20,}", "AIza[0-9A-Za-z_-]{20,}")) {
        $hist = & git log -G $pat --oneline -- ":(exclude)scripts/final_checks.ps1" ":(exclude)README.md" ":(exclude)docs/*" ":(exclude)tests/test_llm_client.py" 2>$null
        if ($hist) {
            Write-Log "History secret pattern match ($pat):"
            $hist | ForEach-Object { Write-Log "  $_" }
            $hits++
        }
    }
    $forbidden = & git ls-files ".env" "data/*" "*.pkl" "*.joblib" "*.parquet" "mlruns/*" 2>$null
    if ($forbidden) {
        Write-Log "Tracked forbidden files found:"
        $forbidden | ForEach-Object { Write-Log "  $_" }
        $hits++
    }
    return ($hits -eq 0)
}) -and $allOk

if (-not $SkipSlow) {
    $allOk = (Run-Check "pytest -q -m slow" {
        return (Invoke-WithCleanMLEnv {
            & $PytestExe -q -m slow 2>&1 | ForEach-Object { Add-Content -Encoding UTF8 -Path $LogFile -Value $_ }
            return ($LASTEXITCODE -eq 0)
        })
    }) -and $allOk
} else {
    $Results.Add("SKIP: pytest -q -m slow (-SkipSlow)")
    Write-Log "`nSKIP: pytest -q -m slow (-SkipSlow)"
}

Write-Log "`n=== Final Checks Summary ==="
foreach ($r in $Results) {
    Write-Log $r
}
Write-Output "Full log written to: $LogFile"

if (-not $allOk) {
    exit 1
}
exit 0
