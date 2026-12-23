# 公式の BF16 モデルから Q4_K_M 形式の GGUF を作成し、CPU で動作を確認する。

param([string]$Root="$PSScriptRoot\models")
$ErrorActionPreference='Stop'

# 変換用の一時ファイル、ログ、GGUF の保存先を用意する。
Set-Location -LiteralPath $Root
New-Item -ItemType Directory -Force -Path "$PSScriptRoot\tmp" | Out-Null
New-Item -ItemType Directory -Force -Path logs,gguf | Out-Null
$ToolsRoot=$PSScriptRoot
$env:TEMP=$env:TMP="$ToolsRoot\tmp"

# 仮想環境が uv.lock と一致するかオフラインで確認する。
$env:UV_PROJECT_ENVIRONMENT="$ToolsRoot\.venv"
$env:UV_CACHE_DIR="$ToolsRoot\cache\uv"
$env:UV_PYTHON_INSTALL_DIR="$ToolsRoot\tools\python"
uv sync --project $ToolsRoot --locked --check --offline --managed-python
if($LASTEXITCODE){throw 'Run setup.ps1 to sync the locked environment'}

# ローカルの重みだけを使い、変換時の OpenMP スレッド数を指定する。
$env:HF_HOME="$ToolsRoot\cache\hf"
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='6'

# 変換ツールと各工程の出力ファイルを指定する。
$py="$ToolsRoot\.venv\Scripts\python.exe"
$convert="$ToolsRoot\tools\llama.cpp-b13642\convert_hf_to_gguf.py"
$bf='gguf\O11y-1-Flash-BF16.gguf'
$q='gguf\O11y-1-Flash-Q4_K_M.gguf'

# 各工程の進捗を時刻付きで画面とログに記録する。
function Write-Stage([string]$Message) {
    "$(Get-Date -Format o) $Message" | Tee-Object -FilePath logs\pipeline.log -Append
}

# 工程ごとに標準出力と標準エラーを分け、失敗した時点で停止する。
function Invoke-Stage([string]$Name,[string]$Exe,[string[]]$Arguments) {
    Write-Stage "Starting $Name"
    & $Exe @Arguments > "logs\$Name.out" 2> "logs\$Name.err"
    if($LASTEXITCODE -ne 0){throw "$Name failed ($LASTEXITCODE), see logs\$Name.err"}
    Write-Stage "Completed $Name"
}

try {
    # モデルのリビジョン、分割数、各ファイルのサイズを確認する。
    $manifest=Get-Content source-manifest.json -Raw | ConvertFrom-Json
    if($manifest.sha -ne 'fa9d1604b16a9f6bbbca0604132d75925a3a186c'){throw 'Unexpected revision'}
    if(@(Get-ChildItem source -Filter '*.safetensors').Count -ne 18){throw 'Incomplete source'}
    foreach($f in $manifest.siblings){
        $path="source\$($f.rfilename)"
        if((Get-Item -Force $path).Length -ne $f.size){throw "Incomplete $path"}
    }

    # 配布元の SHA256SUMS と手元のファイルを照合する。
    foreach($line in Get-Content source\SHA256SUMS){
        if($line -notmatch '^([a-f0-9]{64})  ([\w.-]+)$'){throw 'Bad SHA256SUMS'}
        $hash=$Matches[1]; $file=$Matches[2]
        $actual=(Get-FileHash "source\$file").Hash
        if($actual -ne $hash){throw "Checksum mismatch: $file"}
    }

    # 空き容量を確認し、分割された重みを BF16 のまま GGUF にまとめる。
    if(!(Test-Path $bf) -and (Get-Item $Root).PSDrive.Free -lt 85GB){throw 'Insufficient free space'}
    if(!(Test-Path $bf)){
        # 再量子化で誤差が重なるため、公式の Q8_0 は入力に使わない。
        Invoke-Stage convert $py @($convert,'source','--outtype','bf16','--outfile',"$bf.partial.gguf")
        Move-Item -LiteralPath "$bf.partial.gguf" -Destination $bf
    }

    # BF16 GGUF を CPU 6スレッドで Q4_K_M に量子化する。
    if(!(Test-Path $q)){
        Invoke-Stage quantize "$ToolsRoot\tools\cpu\llama-quantize.exe" @($bf,"$q.partial.gguf",'Q4_K_M','6')
        Move-Item -LiteralPath "$q.partial.gguf" -Destination $q
    }

    # CPU で短い生成テストを行い、完成したモデルの SHA-256 を保存する。
    Invoke-Stage smoke "$ToolsRoot\tools\cpu\llama-completion.exe" @('-m',$q,'-ngl','0','-c','512','-t','6','-n','8','--temp','0','--single-turn','-p','The capital of Japan is')
    (Get-FileHash $q).Hash.ToLower()+'  '+(Split-Path $q -Leaf) | Set-Content "$q.sha256" -Encoding ascii
    Write-Stage "Verified $q $((Get-Item $q).Length) bytes"
} catch {Write-Stage "$_";throw}
