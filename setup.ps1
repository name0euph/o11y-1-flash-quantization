# O11y-1 Flash の変換と量子化に必要な Python 環境と CPU 版 llama.cpp を準備する。

#Requires -Version 7.4
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location $PSScriptRoot

# 作業フォルダを作り、Python と各種キャッシュの保存先を指定する。
New-Item -ItemType Directory -Force -Path tools,cache,tmp,models | Out-Null
$env:TEMP=$env:TMP="$PSScriptRoot\tmp"
$env:UV_CACHE_DIR="$PSScriptRoot\cache\uv"
$env:UV_PYTHON_INSTALL_DIR="$PSScriptRoot\tools\python"
$env:HF_HOME="$PSScriptRoot\cache\hf"

# 未取得の ZIP をダウンロードし、既存の ZIP も含めて SHA-256 を照合する。
function Get-Archive([string]$Url,[string]$Path,[string]$Digest) {
    if(!(Test-Path $Path)){
        curl.exe -fsSL --retry 4 -o "$Path.part" $Url
        if($LASTEXITCODE){throw "Could not download $Url"}
        Move-Item -LiteralPath "$Path.part" -Destination $Path
    }
    if((Get-FileHash $Path).Hash -ne $Digest){throw "Checksum mismatch: $Path"}
}

$env:UV_PROJECT_ENVIRONMENT="$PSScriptRoot\.venv"
uv --version

# 同じビルドの CPU 版と変換用ソースを取得し、必要なものだけ展開する。
Get-Archive 'https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-win-cpu-x64.zip' 'tools\cpu.zip' 'fc193cab4a3bc2b927936e15d541736d66e7b29946ce5e64304bf9ea42aaafb6'
Get-Archive 'https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/b13642' 'tools\src.zip' '1A45B3900499064E64BF8146561120DC5BC8F836B61C8EB411E03867AAD13F63'
if(!(Test-Path tools\cpu\llama-quantize.exe)){Expand-Archive tools\cpu.zip tools\cpu}
if(!(Test-Path tools\llama.cpp-b13642\convert_hf_to_gguf.py)){Expand-Archive tools\src.zip tools}

# uv.lock に従って Python 環境を同期する。
uv sync --locked --managed-python
if($LASTEXITCODE){throw 'uv sync failed'}

# 変換スクリプトと CPU 版の推論ツールが起動するか確認する。
.\.venv\Scripts\python.exe tools\llama.cpp-b13642\convert_hf_to_gguf.py --help | Out-Null
if($LASTEXITCODE){throw 'Converter unavailable'}
.\tools\cpu\llama-completion.exe --version
