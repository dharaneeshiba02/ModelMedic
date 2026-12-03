<#
.SYNOPSIS
    Interactive MySQL 8 setup helper for ModelMedic (Windows PowerShell).
.DESCRIPTION
    Finds mysql.exe, prompts securely for MySQL root password and a new
    modelmedic_user password, creates modelmedic + modelmedic_test databases,
    grants least-privilege access on those two databases, updates local .env
    (never .env.example or any tracked file), runs Alembic migrations, runs
    @pytest.mark.mysql checks, and verifies .env is git-ignored.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Find-MySqlExe {
    $onPath = Get-Command "mysql.exe" -ErrorAction SilentlyContinue
    if ($onPath -and (Test-Path -LiteralPath $onPath.Source)) {
        return $onPath.Source
    }
    $onPathShort = Get-Command "mysql" -ErrorAction SilentlyContinue
    if ($onPathShort -and (Test-Path -LiteralPath $onPathShort.Source)) {
        return $onPathShort.Source
    }

    $pattern = "C:\Program Files\MySQL\MySQL Server 8.*\bin\mysql.exe"
    $candidates = @(Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue | Sort-Object FullName -Descending)
    if ($candidates.Count -gt 0) {
        return $candidates[0].FullName
    }
    return $null
}

function ConvertTo-UrlEncoded {
    param(
        [Parameter(Mandatory = $true)]
        [AllowEmptyString()]
        [string]$Value
    )
    return [System.Uri]::EscapeDataString($Value)
}

function Convert-SecureStringToPlainText {
    param(
        [Parameter(Mandatory = $true)]
        [System.Security.SecureString]$SecureValue
    )
    $ptr = [System.IntPtr]::Zero
    try {
        $ptr = [System.Runtime.InteropServices.Marshal]::SecureStringToGlobalAllocUnicode($SecureValue)
        return [System.Runtime.InteropServices.Marshal]::PtrToStringUni($ptr)
    }
    finally {
        if ($ptr -ne [System.IntPtr]::Zero) {
            [System.Runtime.InteropServices.Marshal]::ZeroFreeGlobalAllocUnicode($ptr)
        }
    }
}

function Set-EnvKeyValueLines {
    param(
        [Parameter(Mandatory = $false)]
        [AllowEmptyCollection()]
        [string[]]$Lines = @(),
        [Parameter(Mandatory = $true)]
        [string]$Key,
        [Parameter(Mandatory = $true)]
        [AllowEmptyString()]
        [string]$Value
    )
    $updated = New-Object System.Collections.Generic.List[string]
    $replaced = $false
    $prefix = "$Key="

    foreach ($line in $Lines) {
        if (-not $replaced -and $line.StartsWith($prefix)) {
            $updated.Add("$Key=$Value")
            $replaced = $true
        }
        elseif ($line.StartsWith($prefix)) {
            # Drop duplicate entries if any existed previously
            continue
        }
        else {
            $updated.Add($line)
        }
    }

    if (-not $replaced) {
        $updated.Add("$Key=$Value")
    }
    return ,$updated.ToArray()
}

function Escape-MySqlSqlString {
    param([string]$Value)
    return $Value.Replace("\", "\\").Replace("'", "''")
}

function Escape-MySqlCnfString {
    param([string]$Value)
    return $Value.Replace("\", "\\").Replace('"', '\"')
}

function Invoke-ModelMedicMySqlSetup {
    $repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    $envPath = Join-Path $repoRoot ".env"
    $examplePath = Join-Path $repoRoot ".env.example"

    $mysqlExe = Find-MySqlExe
    if (-not $mysqlExe) {
        Write-Host "mysql.exe was not found on PATH or under C:\Program Files\MySQL\MySQL Server 8.*\bin." -ForegroundColor Yellow
        Write-Host ""
        Write-Host "Install MySQL 8 Community Server (free):"
        Write-Host "  1. Download MySQL Community Server 8.x from https://dev.mysql.com/downloads/mysql/"
        Write-Host "     (or install via winget: winget install Oracle.MySQL)"
        Write-Host "  2. Start the MySQL80 Windows service."
        Write-Host "  3. Re-run: powershell -ExecutionPolicy Bypass -File scripts\setup_mysql.ps1"
        exit 1
    }

    Write-Host "Using MySQL client: $mysqlExe"

    $rootSecure = Read-Host "Enter MySQL root password (hidden; used only for this run)" -AsSecureString
    $appSecure = Read-Host "Enter NEW password for 'modelmedic_user' (hidden)" -AsSecureString
    $appConfirmSecure = Read-Host "Confirm NEW password for 'modelmedic_user' (hidden)" -AsSecureString

    $rootPlain = $null
    $appPlain = $null
    $appConfirmPlain = $null
    $tmpCnf = $null

    try {
        $rootPlain = Convert-SecureStringToPlainText -SecureValue $rootSecure
        $appPlain = Convert-SecureStringToPlainText -SecureValue $appSecure
        $appConfirmPlain = Convert-SecureStringToPlainText -SecureValue $appConfirmSecure

        if ([string]::IsNullOrWhiteSpace($rootPlain)) {
            throw "MySQL root password cannot be empty."
        }
        if ([string]::IsNullOrWhiteSpace($appPlain)) {
            throw "App user password cannot be empty."
        }
        if ($appPlain -cne $appConfirmPlain) {
            throw "The two passwords entered for 'modelmedic_user' did not match."
        }

        $tmpCnf = [System.IO.Path]::GetTempFileName()
        $cnfLines = @(
            "[client]",
            "user=root",
            ('password="' + (Escape-MySqlCnfString $rootPlain) + '"'),
            "host=localhost",
            "port=3306"
        )
        [System.IO.File]::WriteAllLines($tmpCnf, $cnfLines, (New-Object System.Text.UTF8Encoding($false)))

        # Restrict permissions on temp option file to current user only
        $currentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
        & icacls.exe $tmpCnf /inheritance:r /grant:r "${currentUser}:(R,W)" | Out-Null

        $appSqlEscaped = Escape-MySqlSqlString $appPlain
        $sql = @"
CREATE DATABASE IF NOT EXISTS modelmedic CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE DATABASE IF NOT EXISTS modelmedic_test CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'modelmedic_user'@'localhost' IDENTIFIED BY '$appSqlEscaped';
ALTER USER 'modelmedic_user'@'localhost' IDENTIFIED BY '$appSqlEscaped';
GRANT ALL PRIVILEGES ON modelmedic.* TO 'modelmedic_user'@'localhost';
GRANT ALL PRIVILEGES ON modelmedic_test.* TO 'modelmedic_user'@'localhost';
FLUSH PRIVILEGES;
"@

        Write-Host "Provisioning MySQL databases and 'modelmedic_user'..."
        $sql | & $mysqlExe "--defaults-extra-file=$tmpCnf"
        if ($LASTEXITCODE -ne 0) {
            throw "mysql.exe failed with exit code $LASTEXITCODE."
        }

        if (-not (Test-Path -LiteralPath $envPath)) {
            if (Test-Path -LiteralPath $examplePath) {
                Copy-Item -LiteralPath $examplePath -Destination $envPath
            }
            else {
                New-Item -ItemType File -Path $envPath -Force | Out-Null
            }
        }

        $encodedAppPw = ConvertTo-UrlEncoded -Value $appPlain
        $runtimeUrl = "mysql+pymysql://modelmedic_user:${encodedAppPw}@localhost:3306/modelmedic"
        $testUrl = "mysql+pymysql://modelmedic_user:${encodedAppPw}@localhost:3306/modelmedic_test"

        $existingLines = @(Get-Content -LiteralPath $envPath -Encoding UTF8)
        $updatedLines = Set-EnvKeyValueLines -Lines $existingLines -Key "DATABASE_URL" -Value $runtimeUrl
        $updatedLines = Set-EnvKeyValueLines -Lines $updatedLines -Key "MYSQL_TEST_URL" -Value $testUrl
        [System.IO.File]::WriteAllLines($envPath, $updatedLines, (New-Object System.Text.UTF8Encoding($false)))
        Write-Host "Updated DATABASE_URL and MYSQL_TEST_URL in .env (credentials redacted)."

        Push-Location $repoRoot
        $prevMysqlTestUrl = $env:MYSQL_TEST_URL
        try {
            $alembicExe = Join-Path $repoRoot ".venv\Scripts\alembic.exe"
            $pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
            if (-not (Test-Path -LiteralPath $alembicExe)) {
                throw "Expected $alembicExe; create and install .venv first."
            }

            Write-Host "Running Alembic migrations against DATABASE_URL from .env..."
            & $alembicExe upgrade head
            if ($LASTEXITCODE -ne 0) {
                throw "alembic upgrade head failed with exit code $LASTEXITCODE."
            }
            $rev = (& $alembicExe current) | Out-String
            Write-Host "Alembic current revision: $($rev.Trim())"

            Write-Host "Running pytest -q -m mysql..."
            $env:MYSQL_TEST_URL = $testUrl
            & $pythonExe -m pytest -q -m mysql
            if ($LASTEXITCODE -eq 0) {
                Write-Host "MySQL pytest check: PASS" -ForegroundColor Green
            }
            else {
                throw "MySQL pytest check: FAIL (exit code $LASTEXITCODE)"
            }

            Write-Host "Checking Git ignore and status for .env..."
            & git check-ignore -v .env
            $statusLines = @(& git status --short)
            $envTracked = $statusLines | Where-Object { $_ -match "(^|\s)\.env$" }
            if ($envTracked) {
                throw ".env appeared in git status! Check .gitignore immediately."
            }
            Write-Host "Git hygiene confirmed: .env is ignored and untracked."
        }
        finally {
            $env:MYSQL_TEST_URL = $prevMysqlTestUrl
            Pop-Location
        }
    }
    finally {
        if ($tmpCnf -and (Test-Path -LiteralPath $tmpCnf)) {
            [System.IO.File]::WriteAllText($tmpCnf, "")
            Remove-Item -LiteralPath $tmpCnf -Force -ErrorAction SilentlyContinue
        }
        $rootPlain = $null
        $appPlain = $null
        $appConfirmPlain = $null
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    Invoke-ModelMedicMySqlSetup
}
