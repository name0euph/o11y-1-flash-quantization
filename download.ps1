# Grafana 公式の O11y-1 Flash BF16 版を指定したリビジョンでダウンロードする。

param([string]$Root="$PSScriptRoot\models")
$ErrorActionPreference='Stop'

# 再開時に異なる版の重みが混ざるのを防ぐため、最新版を自動取得しない。
$revision='fa9d1604b16a9f6bbbca0604132d75925a3a186c'
$base='https://huggingface.co/grafanalabs/o11y-1-flash'
New-Item -ItemType Directory -Force -Path "$Root\source" | Out-Null
Set-Location -LiteralPath $Root

# 固定したリビジョンのファイル一覧を取得し、モデル名と版を照合する。
if(!(Test-Path source-manifest.json)){
    Invoke-RestMethod "https://huggingface.co/api/models/grafanalabs/o11y-1-flash/revision/${revision}?blobs=true" | ConvertTo-Json -Depth 20 | Set-Content source-manifest.json
}
$m=Get-Content source-manifest.json -Raw | ConvertFrom-Json
if($m.sha -ne $revision -or $m.id -ne 'grafanalabs/o11y-1-flash'){throw 'Unexpected revision'}

# 小さいファイルから順に処理し、取得済みのファイルはサイズを確認してスキップする。
foreach($f in ($m.siblings | Sort-Object size)){
    $name=$f.rfilename
    if($name -notmatch '^[\w.-]+$' -or $name -in '.','..'){throw 'Invalid path'}
    $dest="source\$name"
    if(Test-Path -LiteralPath $dest){
        if((Get-Item -Force $dest).Length -ne $f.size){throw "Invalid size: $name"}
        continue
    }

    # 途中まで取得した .part ファイルがあれば、続きからダウンロードする。
    Write-Output $name
    if(!(Test-Path "$dest.part") -or (Get-Item "$dest.part").Length -lt $f.size){
        curl.exe -fsSL --retry 5 --retry-all-errors -C - -o "$dest.part" "$base/resolve/$revision/$name"
        if($LASTEXITCODE){throw "Download failed: $name"}
    }

    # サイズと利用可能な SHA-256 を照合してから、ファイル名の .part を外す。
    if((Get-Item "$dest.part").Length -ne $f.size){throw "Invalid size: $name"}
    if($f.lfs -and (Get-FileHash "$dest.part").Hash -ne $f.lfs.sha256){throw "Checksum mismatch: $name"}
    Move-Item -LiteralPath "$dest.part" -Destination $dest
}
