# ローカル推論サーバーの起動時間、初回応答時間、GPU の電力効率を測定する。

"""Local streaming latency and board energy. Run on an otherwise idle GPU."""
import datetime, json, os, pathlib, socket, statistics, subprocess, threading, time, urllib.request

# 実行ごとにログの保存先を分け、一時ファイルをリポジトリ内に置く。
root = pathlib.Path(__file__).resolve().parent
os.chdir(root)
os.environ["CUDA_CACHE_PATH"] = str(root / "cache/cuda")
os.environ["TEMP"] = os.environ["TMP"] = str(root / "tmp")
run = pathlib.Path("models/logs") / datetime.datetime.now().strftime("latency-%Y%m%d-%H%M%S")
run.mkdir(parents=True)

# ローカルの空きポートを選び、プロキシを経由せずに接続する。
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0))
    port = sock.getsockname()[1]
url = f"http://127.0.0.1:{port}"
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 同時実行数を1に固定し、文脈長 16K のサーバーを設定する。
cmd = ["tools/cuda/llama-server.exe","-m","models/gguf/O11y-1-Flash-Q4_K_M.gguf","--device","CUDA0",
       "-ngl","999","-fa","on","-c","16384","-np","1","--host","127.0.0.1","--port",str(port),
       "--no-ui","--no-cache-prompt"]

clock = time.perf_counter
samples=[]

# GPU の消費電力をリクエストと同じ時計で記録する。
def record(proc):
    for line in proc.stdout:
        try:
            samples.append((clock(),float(line.strip())))
        except ValueError:
            pass

# 出力トークン数を固定して、最初の応答までの時間と全体の所要時間を測る。
def measure(n):
    prompt = "Write only a PromQL query for the per-second rate of http_requests_total over the last 5 minutes, summed by job.\n"
    # 同じ入力の繰り返しで初回応答時間が短く見えるため、プロンプトキャッシュを使わない。
    req = urllib.request.Request(url+"/completion", json.dumps(dict(prompt=prompt,temperature=0,
        stream=True,cache_prompt=False,n_predict=n,ignore_eos=True)).encode(),{"Content-Type":"application/json"})

    # 最初に空でない本文が届いた時刻と、サーバーが返す生成統計を取得する。
    first=None
    timings=None
    t0=clock()
    with client.open(req,timeout=90) as response:
        for line in response:
            if not line.startswith(b"data: "): continue
            data=line[6:].strip()
            if data==b"[DONE]": break
            part=json.loads(data)
            if first is None and part.get("content"): first=clock()
            if part.get("timings"): timings=part["timings"]

    # 生成数を確認し、リクエスト中の電力サンプルだけを集計する。
    end=clock()
    if not timings or first is None or timings["predicted_n"]!=n:
        raise RuntimeError(f"Unexpected stream timings: {timings}")
    powers=[w for t,w in samples if t0<=t<=end]
    return dict(ttft_ms=(first-t0)*1000, duration_s=end-t0, prompt=timings["prompt_n"],
                generated=n, watts=statistics.mean(powers) if powers else None, readings=len(powers))

print(run,flush=True)
with (run/"server.log").open("wb") as log:
    start=clock()
    server=subprocess.Popen(cmd,stdout=log,stderr=log)
    sensor=None
    try:
        # サーバーの起動からヘルスチェックが成功するまでの時間を測る。
        while True:
            if server.poll() is not None or clock()-start>180: raise RuntimeError("Check server.log")
            try:
                with client.open(url+"/health",timeout=2) as status:
                    if status.status==200: break
            except OSError:
                time.sleep(0.1)
        ready=clock()-start
        print("ready",ready,flush=True)

        # 短い生成でウォームアップし、電力の監視を開始する。
        measure(16)
        sensor=subprocess.Popen(["nvidia-smi","-i","0","--query-gpu=power.draw",
            "--format=csv,noheader,nounits","-lms","250"],stdout=subprocess.PIPE,text=True)
        threading.Thread(target=record,args=(sensor,),daemon=True).start()
        time.sleep(1)

        # 同じ条件で5回測定し、各試行の結果を JSON に保存する。
        results=[]
        for _ in range(5):
            r=measure(256)
            results.append(r)
            print(r,flush=True)
        (run/"latency.json").write_text(json.dumps(dict(ready_s=ready,trials=results),indent=2))

        # 電力量あたりの生成トークン数と初回応答時間の中央値を表示する。
        if all(r["watts"] for r in results):
            print("tokens/J",sum(r["generated"] for r in results)/sum(r["watts"]*r["duration_s"] for r in results))
        print("median TTFT ms",statistics.median(r["ttft_ms"] for r in results))
    finally:
        # 測定が途中で失敗した場合も、監視プロセスとサーバーを終了する。
        for p in (sensor,server):
            if p is not None and p.poll() is None:
                p.terminate()
                p.wait(timeout=15)
