# 文脈の長さが GPU での生成速度と VRAM 使用量に与える影響を測り、入力処理の速度も記録する。

"""Windows + NVIDIA. Run from the repository with the locked Python environment."""
import argparse, datetime, json, os, pathlib, subprocess, time

# 実行場所にかかわらず、モデルと一時ファイルのパスをリポジトリ基準に揃える。
root = pathlib.Path(__file__).resolve().parent
os.chdir(root)
os.environ["CUDA_CACHE_PATH"] = str(root / "cache/cuda")
os.environ["TEMP"] = os.environ["TMP"] = str(root / "tmp")
exe = "tools/cuda/llama-bench.exe"
model = "models/gguf/O11y-1-Flash-Q4_K_M.gguf"

# 測定するフェーズと文脈長をコマンドラインから受け取る。
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["1","2","both"], default="both")
parser.add_argument("--contexts", type=int, nargs="+", default=[4,8,16,32,64,80,88,96,128])
args = parser.parse_args()

# 実行日時ごとに結果の保存先を分ける。
run = pathlib.Path("models/logs") / datetime.datetime.now().strftime("bench-%Y%m%d-%H%M%S")
run.mkdir(parents=True)
print(run, flush=True)

# 両フェーズで共通の推論条件と GPU の監視項目を指定する。
base = [exe,"-m",model,"--device","CUDA0","-ngl","999","-fa","on","-ctk","f16","-ctv","f16",
        "-t","6","-b","2048","-ub","512","-o","json","--progress","-v"]
smi = ["nvidia-smi","-i","0","--query-gpu=memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu","--format=csv,noheader,nounits"]

# 文脈長から必要な VRAM を見積もり、空きが足りない条件は記録してスキップする。
def bench(label, options, depth=0):
    before = subprocess.check_output(smi, text=True).strip()
    free = int(before.split(",")[1])
    # 重みだけで判定すると KV キャッシュと計算領域の分だけ VRAM を過小評価する。
    need = 16384 + depth*64
    if depth and free < need:
        print(label, "skipped: free",free,"MiB; budget",need,"MiB",flush=True)
        (run / (label+".skip")).write_text(f"{before}\nbudget MiB: {need}\n")
        return

    # 測定中は 250 ms ごとに GPU を監視し、速度と使用状況を別々に保存する。
    cmd = base + options
    print(label, before, flush=True)
    t = time.monotonic()
    with (run/(label+".json")).open("wb") as out, (run/(label+".log")).open("wb") as log, (run/(label+".csv")).open("w") as gpu:
        mon = subprocess.Popen(smi+["-lms","250"], stdout=gpu)
        try:
            result = subprocess.run(cmd,stdout=out,stderr=log,timeout=600)
        finally:
            mon.terminate()
            mon.wait()
    elapsed = time.monotonic()-t

    # GPU の監視データから数値が5項目揃った行だけを取り出す。
    rows=[]
    for line in (run/(label+".csv")).read_text().splitlines():
        try:
            row = list(map(float,line.split(",")))
            if len(row)==5: rows.append(row)
        except ValueError:
            pass
    if result.returncode or not rows:
        raise RuntimeError(f"Check {run}/{label}.log and .csv ({result.returncode})")

    # VRAM、電力、温度の集計値を保存し、条件ごとの平均速度を表示する。
    tests=json.loads((run/(label+".json")).read_text())
    info=dict(command=cmd,baseline=before,elapsed=elapsed,peak_mib=max(r[0] for r in rows),
              min_free_mib=min(r[1] for r in rows),peak_w=max(r[3] for r in rows),
              peak_c=max(r[4] for r in rows),mean_w=sum(r[3] for r in rows)/len(rows))
    (run/(label+".summary")).write_text(json.dumps(info,indent=2))
    print(label,info["peak_mib"],[(x["n_prompt"],x["n_gen"],round(x["avg_ts"],2)) for x in tests],flush=True)

# Phase 1 では入力処理とトークン生成を別々に5回ずつ測る。
if args.phase!="2":
    bench("phase1",["-p","512,2048,4096,8192","-n","128,512","-r","5"])

# Phase 2 では文脈の末尾に128トークン分を残し、その生成速度を3回測る。
if args.phase!="1":
    for k in args.contexts:
        if not 1 <= k <= 256: parser.error("context must be in 1..256 Ki tokens")
        bench(f"ctx{k}",["-p","0","-n","128","-d",str(k*1024-128),"-r","3"],k)
