# 量子化した O11y-1 Flash を GPU で実行し、質問への回答と推論速度を表示する。

#Requires -Version 7.4
param(
    [string]$Prompt='Write only a PromQL query for the per-second rate of http_requests_total over the last 5 minutes, summed by job.',
    [ValidateRange(512,131072)][int]$ContextSize=16384,
    [ValidateRange(1,4096)][int]$MaxTokens=256
)

$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot

# CUDA 版の実行ファイルと量子化済みモデルが揃っているか確認する。
$exe='.\tools\cuda\llama-completion.exe'
$model='.\models\gguf\O11y-1-Flash-Q4_K_M.gguf'
if(!(Test-Path $exe)){throw 'Run setup-cuda.ps1 first'}
if(!(Test-Path $model)){throw "Missing $model"}

# CUDA キャッシュの保存先と、実行ごとの診断ログを用意する。
New-Item -ItemType Directory -Force -Path models\logs,cache\cuda,tmp | Out-Null
$env:TEMP=$env:TMP="$PSScriptRoot\tmp"
$env:CUDA_CACHE_PATH="$PSScriptRoot\cache\cuda"
$log="models\logs\cuda-$(Get-Date -Format yyyyMMdd-HHmmss)-$PID.err"
Write-Host "Log: $log"

# GPU で質問を1件処理し、診断メッセージをログに分ける。
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$response = & $exe -m $model --device CUDA0 -ngl 999 -fa on -c $ContextSize -n $MaxTokens --temp 0 --single-turn --jinja --reasoning off --reasoning-budget 0 -lv 4 --no-display-prompt -p $Prompt 2> $log
if($LASTEXITCODE){Get-Content $log -Tail 15; throw 'CUDA inference failed'}

# 思考タグの後にある最終回答を取り出し、GPU への配置状況と処理速度を表示する。
$answer=(($response -join "`n") -split '</think>')[-1].Replace('[end of text]','').Trim()
if(!$answer -or $answer.Contains('<think>')){throw 'No final answer. Increase -MaxTokens.'}
Write-Output $answer
Select-String -Path $log -Pattern 'offloaded .+ layers|CUDA0 model buffer|CUDA0 KV buffer|eval time =' | ForEach-Object { Write-Host $_.Line }
