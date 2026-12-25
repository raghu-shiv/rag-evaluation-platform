$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$certDirectory = Join-Path $projectRoot "certs"
$bundlePath = Join-Path $certDirectory "windows-trusted-roots.pem"
New-Item -ItemType Directory -Path $certDirectory -Force | Out-Null

$certificatesByThumbprint = @{}
foreach ($storePath in @("Cert:\CurrentUser\Root", "Cert:\LocalMachine\Root")) {
    if (Test-Path -LiteralPath $storePath) {
        foreach ($certificate in Get-ChildItem -LiteralPath $storePath) {
            $certificatesByThumbprint[$certificate.Thumbprint] = $certificate
        }
    }
}

if ($certificatesByThumbprint.Count -eq 0) {
    throw "No trusted root certificates were found in the Windows certificate stores."
}

$builder = [System.Text.StringBuilder]::new()
foreach ($certificate in ($certificatesByThumbprint.Values | Sort-Object Subject, Thumbprint)) {
    [void]$builder.AppendLine("-----BEGIN CERTIFICATE-----")
    $encodedCertificate = [Convert]::ToBase64String($certificate.RawData)
    for ($offset = 0; $offset -lt $encodedCertificate.Length; $offset += 64) {
        $length = [Math]::Min(64, $encodedCertificate.Length - $offset)
        [void]$builder.AppendLine($encodedCertificate.Substring($offset, $length))
    }
    [void]$builder.AppendLine("-----END CERTIFICATE-----")
}

[IO.File]::WriteAllText($bundlePath, $builder.ToString(), [Text.Encoding]::ASCII)
Write-Output "Exported $($certificatesByThumbprint.Count) trusted root certificates to certs\windows-trusted-roots.pem"
