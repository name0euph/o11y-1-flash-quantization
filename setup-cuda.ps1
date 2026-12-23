# NVIDIA GPU で推論するために CUDA 版 llama.cpp とランタイムを準備する。

#Requires -Version 7.4
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot

# 一時ファイルと CUDA キャッシュの保存先を設定する。
New-Item -ItemType Directory -Force -Path tools,tmp | Out-Null
$env:TEMP=$env:TMP="$PSScriptRoot\tmp"
$env:CUDA_CACHE_PATH="$PSScriptRoot\cache\cuda"

# CUDA ランタイムと llama.cpp 本体の配布ファイル名と SHA-256 を固定する。
$assets=[ordered]@{
    'cudart-llama-bin-win-cuda-12.4-x64.zip'='8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
    'llama-b13642-bin-win-cuda-12.4-x64.zip'='0bd93a63cb6f7bdaf1e2d30bccce1588f92619a384e9ae48468dfacf44ab8087'
}

# 不足する ZIP を取得し、保存済みの ZIP も検証して同じフォルダに展開する。
foreach($name in $assets.Keys){
    $path="tools\$name"
    if(!(Test-Path $path)){
        curl.exe -fsSL --retry 4 -o "$path.part" "https://github.com/ggml-org/llama.cpp/releases/download/b13642/$name"
        if($LASTEXITCODE -or (Get-FileHash "$path.part").Hash -ne $assets[$name]){throw "Download failed: $name"}
        Move-Item -LiteralPath "$path.part" -Destination $path
    }
    if((Get-FileHash $path).Hash -ne $assets[$name]){throw "Checksum mismatch: $name"}
    Expand-Archive -LiteralPath $path -DestinationPath tools\cuda -Force
}

# CUDA 版の起動を確認し、認識したデバイスを一覧表示する。
.\tools\cuda\llama-completion.exe --version
if($LASTEXITCODE){throw 'CUDA build failed to start'}
.\tools\cuda\llama-completion.exe --list-devices
if($LASTEXITCODE){throw 'Device check failed'}
