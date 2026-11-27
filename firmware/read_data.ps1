param(
    [string]$Port = '',
    [string]$OutputFile = ''
)
$ErrorActionPreference = 'Stop'
$ports = @([System.IO.Ports.SerialPort]::GetPortNames() | Sort-Object)
if (-not $Port) {
    if ($ports.Count -ne 1) {
        Write-Host ('Available ports: ' + ($ports -join ', '))
        throw 'Specify the board port, for example: .\read_data.ps1 -Port COM5'
    }
    $Port = $ports[0]
}
if (-not $OutputFile) {
    $dataDir = Join-Path $PSScriptRoot 'data'
    New-Item -ItemType Directory -Path $dataDir -Force | Out-Null
    $OutputFile = Join-Path $dataDir ('tactile9_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.csv')
}
if (Test-Path -LiteralPath $OutputFile) { throw ('Output file already exists: ' + $OutputFile) }
$serial = New-Object System.IO.Ports.SerialPort $Port,115200,None,8,One
$serial.DtrEnable = $true
$serial.ReadTimeout = 3000
$serial.NewLine = "`n"
$writer = $null
$frames = 0
$watch = [System.Diagnostics.Stopwatch]::StartNew()
try {
    $serial.Open()
    $writer = New-Object System.IO.StreamWriter $OutputFile,$false,([System.Text.UTF8Encoding]::new($false))
    $writer.WriteLine('seq,t_ms,s1,s2,s3,s4,s5,s6,s7,s8,s9')
    $writer.AutoFlush = $true
    Write-Host "Reading $Port. Press Ctrl+C to stop."
    Write-Host "CSV: $OutputFile"
    Write-Host 'Columns: sensor 1 (PB0) ... sensor 9 (PA0); raw ADC counts 0..4095.'
    while ($true) {
        try { $line = $serial.ReadLine().Trim() }
        catch [System.TimeoutException] {
            Write-Host 'No complete data line yet. Check board USB data cable and firmware.'
            continue
        }
        if ($line -notmatch '^\d+(,\d+){10}$') { continue }
        $fields = $line.Split(',')
        $valid = $true
        foreach ($field in $fields[2..10]) { if ([int]$field -gt 4095) { $valid = $false } }
        if (-not $valid) { continue }
        $writer.WriteLine($line)
        $frames++
        if ($frames % 10 -eq 0) {
            $rate = [Math]::Round($frames / [Math]::Max($watch.Elapsed.TotalSeconds,0.001),1)
            Write-Host (('{0,7} ms | ' -f $fields[1]) + (($fields[2..10] | ForEach-Object { '{0,4}' -f $_ }) -join ' ') + " | $rate Hz")
        }
    }
} finally {
    if ($writer) { $writer.Dispose() }
    if ($serial.IsOpen) { $serial.Close() }
    $serial.Dispose()
    Write-Host "Saved $frames frames to $OutputFile"
}
