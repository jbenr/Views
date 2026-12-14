# Launches the signal dashboard, research and oven apps in one tmux session ("views"), one window each, then attaches.
# Apps that are already up are left alone, so it's safe to rerun. workspace.ps1 uses the same session and window names.

$Session = 'views'
$Apps = @(
    @{ Name = 'signal';   Port = 8052; Module = 'dashboard.app' }
    @{ Name = 'research'; Port = 8053; Module = 'research.app' }
    @{ Name = 'oven';     Port = 8054; Module = 'oven' }
)

foreach ($app in $Apps) {
    if (Get-NetTCPConnection -LocalPort $app.Port -State Listen -ErrorAction SilentlyContinue) {
        Write-Host "$($app.Name): port $($app.Port) already in use, skipping"
        continue
    }
    # Base64-encoded because psmux splits a command on ';' and drops quoted strings
    $command = "mamba activate 2s10s; python -m $($app.Module) --host raptor --port $($app.Port) --reload"
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
    $shell = 'pwsh', '-NoLogo', '-NoExit', '-EncodedCommand', $encoded

    tmux has-session -t $Session 2>$null
    if ($LASTEXITCODE -ne 0) {
        tmux new-session -d -s $Session -n $app.Name -c $PSScriptRoot @shell
    } elseif ($app.Name -notin (tmux list-windows -t $Session -F '#{window_name}')) {
        tmux new-window -d -t "${Session}:" -n $app.Name -c $PSScriptRoot @shell
    } else {
        Write-Host "$($app.Name): window exists but the app isn't running, restart it there"
    }
}

if ($env:TMUX) { Write-Host "Already inside tmux; from a normal terminal run: tmux attach -t $Session" }
else { tmux attach -t $Session }
