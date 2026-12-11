"""
Remote side: build and run one lesson binary on a Modal GPU, optionally under Nsight Compute.

Image and ncu handling are ported from optimization-agent/harness/modal_runner.py. Keep imports here to
modal + stdlib: Modal imports this module again inside the container. Call it through tools/gpu.py.

One call = one GPU container:
  1. nvcc the lesson for the GPU's arch (ptxas -v output comes back as the build log)
  2. run the binary with no profiler attached: this is where the timings come from
  3. optionally run it again under ncu with HARNESS_NCU=1, which makes harness.cuh profile exactly one launch
     per kernel inside the NVTX range "profile"; export the raw CSV and the text report
"""
import os

import modal

# Modal GPU name -> the arch we compile for there. One Modal function per GPU (a function's GPU is fixed when
# it is defined), all sharing _run_lesson. tools/gpu.py picks the function from the lesson's `// target:` line.
ARCH = {"A100": "sm_80", "H100": "sm_90a"}

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("cuda-nsight-compute-13-0")
)
app = modal.App("fa3-from-scratch", image=image)


def _find_ncu() -> str | None:
    import glob
    import shutil
    found = shutil.which("ncu")
    if found:
        return found
    for pat in ("/opt/nvidia/nsight-compute/*/ncu", "/usr/local/cuda*/bin/ncu", "/usr/local/cuda*/nsight-compute*/ncu"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


def _sh(cmd: list[str], cwd: str, timeout: int, env: dict | None = None) -> dict:
    import subprocess
    import time
    t0 = time.time()
    print("[run] $", " ".join(cmd), flush=True)
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        out = {"returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr, "timed_out": False}
    except subprocess.TimeoutExpired as e:
        dec = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
        out = {"returncode": -1, "stdout": dec(e.stdout), "stderr": dec(e.stderr), "timed_out": True}
    out["wall_s"] = round(time.time() - t0, 2)
    print(out["stdout"][-4000:], out["stderr"][-4000:], sep="\n", flush=True)   # visible in the Modal dashboard
    return out


def _run_lesson(gpu: str, files: dict[str, str], lesson: str, args: list[str], nvcc_flags: list[str],
                ncu: dict | None = None, run_timeout_s: int = 600) -> dict:
    """files: repo-relative path -> text (common/*, lessons/<dir>/*). lesson: e.g. '00_gemm_baselines/gemm'."""
    import subprocess
    import tempfile
    from pathlib import Path

    arch = ARCH[gpu]
    res: dict = {"arch": arch, "gpu": gpu, "artifacts": {}}
    res["gpu_info"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,memory.total", "--format=csv"],
        capture_output=True, text=True).stdout

    with tempfile.TemporaryDirectory() as d:
        for name, text in files.items():
            p = Path(d, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)

        exe = str(Path(d, "lesson_bin"))
        res["build"] = _sh(["nvcc", "-O3", "-std=c++17", "-lineinfo", "-Xptxas=-v", f"-arch={arch}", "-Icommon",
                            *nvcc_flags, f"lessons/{lesson}.cu", "-o", exe,
                            "-L/usr/local/cuda/lib64/stubs", "-lcublas", "-lcuda"], d, 900)
        if res["build"]["returncode"] != 0:
            return res

        res["run"] = _sh([exe, *args], d, run_timeout_s)
        if res["run"]["returncode"] != 0 or not ncu:
            return res

        ncu_bin = _find_ncu()
        if not ncu_bin:
            res["ncu"] = {"returncode": 127, "stdout": "", "stderr": "ncu not found in image", "timed_out": False}
            return res
        rep = str(Path(d, "ncu"))
        # --clock-control none: Modal containers cannot lock clocks. ncu durations are relative; trust the run log for latency.
        cmd = [ncu_bin, "--nvtx", "--nvtx-include", "profile/", "--clock-control", "none",
               "--set", ncu.get("set", "detailed"), "--import-source", "yes", "-f", "-o", rep]
        if ncu.get("kernel_regex"):
            cmd += ["--kernel-name", f"regex:{ncu['kernel_regex']}"]
        if ncu.get("metrics"):
            cmd += ["--metrics", ncu["metrics"]]
        res["ncu"] = _sh(cmd + [exe, *args], d, 1500, env={**os.environ, "HARNESS_NCU": "1"})
        if Path(rep + ".ncu-rep").exists():
            res["artifacts"]["ncu.ncu-rep"] = Path(rep + ".ncu-rep").read_bytes()
            for page, flags in (("raw", ["--csv", "--print-units", "base"]), ("details", [])):
                r = subprocess.run([ncu_bin, "--import", rep + ".ncu-rep", "--page", page, *flags],
                                   capture_output=True, text=True, timeout=300)
                ext = "csv" if flags else "txt"
                res["artifacts"][f"ncu_{page}.{ext}"] = r.stdout if r.returncode == 0 else f"(export failed)\n{r.stderr[-2000:]}"
    return res


@app.function(gpu="A100-80GB", timeout=60 * 30, retries=0)
def run_a100(*args, **kwargs) -> dict:
    return _run_lesson("A100", *args, **kwargs)


@app.function(gpu="H100", timeout=60 * 30, retries=0)
def run_h100(*args, **kwargs) -> dict:
    return _run_lesson("H100", *args, **kwargs)


RUNNERS = {"A100": run_a100, "H100": run_h100}
