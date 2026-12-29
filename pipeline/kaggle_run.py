"""Run a Kaggle GPU kernel from Actions, behind the usage guard.

usage: python pipeline/kaggle_run.py SPEC.json OUTDIR --ledger L
SPEC: {"slug": "...", "samples": {"krispin": "path"}, "lines": [...], "estimate_min": 25, "max_min": 20}
Needs KAGGLE_USERNAME and KAGGLE_API_TOKEN.
"""
import argparse, base64, json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
GUARD = [sys.executable, os.path.join(HERE, "usage_guard.py")]


def sh(*cmd, check=True):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"{' '.join(cmd)} failed: {r.stdout}{r.stderr}")
    return (r.stdout + r.stderr).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("outdir")
    ap.add_argument("--ledger", required=True)
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    user = os.environ["KAGGLE_USERNAME"]
    kid = f"{user}/{spec['slug']}"
    max_min, est = spec.get("max_min", 20), spec.get("estimate_min", 25)

    r = subprocess.run(GUARD + ["reserve", "kaggle_gpu_minutes", str(est), "--ledger", a.ledger, "--note", spec["slug"]],
                       capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    if r.returncode:
        sys.exit(r.returncode)
    rid = r.stdout.strip()

    d = tempfile.mkdtemp()
    src = open(os.path.join(HERE, "..", "kaggle", spec.get("kernel", "animate"), "run.py")).read()
    samples = {k: base64.b64encode(open(p, "rb").read()).decode() for k, p in spec.get("samples", {}).items()}
    src = src.replace("MAX_MIN = 20", f"MAX_MIN = {max_min}", 1)
    src = src.replace("SAMPLES = {}", "SAMPLES = " + json.dumps(samples), 1)
    src = src.replace("LINES = []", "LINES = " + json.dumps(spec["lines"]), 1)
    open(os.path.join(d, "run.py"), "w").write(src)
    if len(src.encode()) > 900_000:   # Kaggle rejects scripts around 1 MB with a bare "400 Bad Request"
        sys.exit(f"kernel script is {len(src.encode())} bytes; Kaggle's limit is about 1 MB. make the pictures smaller.")
    json.dump({"id": kid, "title": spec["slug"], "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "machine_shape": spec.get("machine_shape", ""), "dataset_sources": [], "competition_sources": [],
               "kernel_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"))

    os.makedirs(a.outdir, exist_ok=True)
    plog = open(os.path.join(a.outdir, "poll.txt"), "a")
    t0 = time.time()
    # attach: the job is already in Kaggle's queue, so only wait for it. The time is still reserved and counted above and below.
    r = subprocess.run(["kaggle", "kernels", "status", kid] if spec.get("attach") else ["kaggle", "kernels", "push", "-p", d], capture_output=True, text=True)
    pushed = (r.stdout + r.stderr).strip() + f" (exit {r.returncode}, script {os.path.getsize(os.path.join(d, 'run.py'))} bytes)"
    plog.write("push: " + pushed + "\n"); plog.flush()
    if r.returncode or "error" in pushed.lower():
        sys.exit("push failed: " + pushed)
    print(pushed)
    status = "unknown"
    deadline = t0 + (spec.get("queue_wait_min", 10) + max_min + 8) * 60   # queue wait + kernel watchdog
    while time.time() < deadline:
        time.sleep(30)
        out = sh("kaggle", "kernels", "status", kid, check=False).lower()
        print(f"{int(time.time() - t0)}s: {out}", flush=True)
        plog.write(f"{int(time.time() - t0)}s: {out}\n"); plog.flush()
        if any(s in out for s in ("complete", "error", "cancel")):
            status = out
            break
        if "queued" in out and time.time() - t0 > spec.get("queue_wait_min", 10) * 60:
            status = "still queued (GPU never started, so no GPU time used)"
            break
    minutes = 0.0 if status.startswith("still queued") else round((time.time() - t0) / 60 + 0.5, 1)   # wall time, rounded up: over-counts GPU time
    subprocess.run(GUARD + ["settle", rid, str(minutes), "--ledger", a.ledger])
    plog.write("output: " + sh("kaggle", "kernels", "output", kid, "-p", a.outdir, check=False) + "\n")
    json.dump({"status": status, "wall_min": minutes}, open(os.path.join(a.outdir, "run.json"), "w"))
    shutil.rmtree(d)
    if status.startswith("still queued"):
        # Kaggle's free GPUs were all busy. Not an error in our code: report it and let the caller retry later.
        print("::warning::Kaggle GPU queue full; nothing ran, retry later")
        open(os.path.join(a.outdir, "RETRY"), "w").write(status)
        return
    if "complete" not in status:
        sys.exit(f"kernel did not complete: {status}")


if __name__ == "__main__":
    main()
