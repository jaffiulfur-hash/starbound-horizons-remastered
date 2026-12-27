# The usual jobs, from PowerShell. The same in Bash: scripts/dev.sh
#   .\scripts\dev.ps1 setup            make .venv and install the locked packages
#   .\scripts\dev.ps1 services         start the database, mail catcher and relay (Docker), then the backend and two workers
#   .\scripts\dev.ps1 clients [-n 4]   open two (or more) game windows       --auto: let them play by themselves
#   .\scripts\dev.ps1 play             open one window
#   .\scripts\dev.ps1 test             every test that doesn't need a running service (they start their own)
#   .\scripts\dev.ps1 build            the standalone client, into dist\
# If Windows won't run it: powershell -ExecutionPolicy Bypass -File scripts\dev.ps1 setup
$ErrorActionPreference = "Stop"
$job = if ($args.Count) { $args[0] } else { "help" }
$rest = if ($args.Count -gt 1) { $args[1..($args.Count - 1)] } else { @() }
$py = ".venv\Scripts\python.exe"
function Step { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE) { throw "$($args[0]) failed ($LASTEXITCODE)" } }
Push-Location (Join-Path $PSScriptRoot "..")
try {
    switch ($job) {
        "setup" {
            $python = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
            Step $python "-m" "venv" ".venv"
            Step $py "-m" "pip" "install" "--require-hashes" "-r" "requirements\dev.txt"
            Step $py "-m" "pip" "install" "--no-deps" "-e" "."
        }
        "services" { & $py -m devtools.stack --docker @rest }
        "clients" { & $py -m devtools.two_clients @rest }
        "play" { & $py -m starbound_online.client.main @rest }
        "test" { Step $py "-m" "ruff" "check" "."; & $py -m pytest -q @rest }
        "build" { & $py packaging\build.py @rest }
        default { Get-Content $PSCommandPath -TotalCount 9 }
    }
} finally { Pop-Location }
