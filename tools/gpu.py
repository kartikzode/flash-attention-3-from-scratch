"""
Run a lesson on a Modal GPU (A100 or H100, from the lesson) and keep everything it produced.

  .venv/bin/python -m tools.gpu run 00_gemm_baselines/gemm                  # build + run, print the output
  .venv/bin/python -m tools.gpu run 00_gemm_baselines/gemm -- 4096          # args after -- go to the binary
  .venv/bin/python -m tools.gpu run 00_gemm_baselines/gemm --ncu            # + Nsight Compute, one launch per kernel
  .venv/bin/python -m tools.gpu run 00_gemm_baselines/gemm --ncu --kernel regtile --set full
  .venv/bin/python -m tools.gpu ncu                    # re-read the latest report: summary + NVIDIA's advice
  .venv/bin/python -m tools.gpu ncu runs/<...> --kernel smem --section "Memory Workload"

Results land in runs/<lesson>/<timestamp>/: build.log, run.log, ncu.ncu-rep (open in Nsight Compute),
ncu_raw.csv, ncu_details.txt, summary.json. The GPU comes from the lesson's `// target: A100|H100` line;
--gpu overrides it.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import ncu as ncu_summary
from . import ncu_text

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def collect_files(lesson: str) -> dict[str, str]:
    lesson_dir = ROOT / "lessons" / Path(lesson).parent
    if not (ROOT / "lessons" / f"{lesson}.cu").exists():
        sys.exit(f"no such lesson source: lessons/{lesson}.cu")
    files = {}
    for d in (ROOT / "common", lesson_dir):
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in {".cu", ".cuh", ".h", ".hpp", ".cpp"}:
                files[str(p.relative_to(ROOT))] = p.read_text()
    return files


def lesson_target(lesson: str) -> str:
    for line in (ROOT / "lessons" / f"{lesson}.cu").read_text().splitlines():
        m = re.match(r"//\s*target:\s*(\S+)", line)
        if m:
            return m.group(1).upper()
    sys.exit(f"lessons/{lesson}.cu has no `// target: A100` or `// target: H100` line")


def log_text(step: dict) -> str:
    s = step.get("stdout", "") + (("\n--- stderr ---\n" + step["stderr"]) if step.get("stderr") else "")
    if step.get("timed_out"):
        s += "\n[TIMED OUT]"
    return s + f"\n[exit {step.get('returncode')}, {step.get('wall_s', '?')} s]\n"


def print_summary(out: Path, kernel: str | None = None, section: str | None = None, full: bool = False) -> None:
    raw, txt = out / "ncu_raw.csv", out / "ncu_details.txt"
    if not raw.exists():
        print(f"no ncu report in {out}")
        return
    summary = ncu_summary.summarize(raw.read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if summary.get("ok"):
        print(f"\n{'kernel':<46}{'time us':>9}{'regs':>6}{'smem KB':>8}{'SM%':>6}{'mem%':>6}{'DRAM%':>6}"
              f"{'tensor%':>8}{'occ%':>6}  bound")
        for k in summary["kernels"]:
            f = lambda v, w, p=0: f"{v:>{w}.{p}f}" if v is not None else f"{'-':>{w}}"
            print(f"{k['short'][:45]:<46}{f(k['duration_ns'] / 1e3, 9, 1)}{f(k['regs'], 6)}"
                  f"{f((k['smem'] or 0) / 1024, 8, 1)}{f(k['sm_pct'], 6)}{f(k['mem_pct'], 6)}{f(k['dram_pct'], 6)}"
                  f"{f(k['tensor_pct'], 8)}{f(k['occupancy_pct'], 6)}  {k['bound']}")
        print("(ncu runs with unlocked clocks: durations are relative; the run log has the real timings)")
    else:
        print(summary.get("reason"))
    if txt.exists():
        print()
        print(ncu_text.render(txt.read_text(), kernel=kernel, section=section, advice_only=not full))


def cmd_run(a) -> int:
    import modal
    from . import modal_app

    files = collect_files(a.lesson)
    gpu = (a.gpu or lesson_target(a.lesson)).upper()
    if gpu not in modal_app.RUNNERS:
        sys.exit(f"unknown GPU {gpu}; choose from {', '.join(modal_app.RUNNERS)}")
    out = RUNS / a.lesson / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    ncu = {"set": a.set, "kernel_regex": a.kernel} if a.ncu else None
    print(f"[gpu] {a.lesson} on Modal {gpu} ({modal_app.ARCH[gpu]}), {len(files)} files"
          f"{', with ncu' if ncu else ''} -> {out.relative_to(ROOT)}", flush=True)
    t0 = time.time()
    with (modal.enable_output() if a.verbose else _null()), modal_app.app.run():
        res = modal_app.RUNNERS[gpu].remote(files, a.lesson, a.args, a.nvcc_flag or [], ncu, a.timeout)
    print(f"[gpu] done in {time.time() - t0:.0f} s\n{res.get('gpu_info', '').strip()}\n")

    for step in ("build", "run", "ncu"):
        if step in res:
            (out / f"{step}.log").write_text(log_text(res[step]))
    for name, data in res.get("artifacts", {}).items():
        (out / name).write_bytes(data) if isinstance(data, bytes) else (out / name).write_text(data)

    b = res["build"]
    if b["returncode"] != 0:
        print(log_text(b))
        print(f"BUILD FAILED; log in {out.relative_to(ROOT)}/build.log")
        return 1
    print(res["run"]["stdout"], end="")
    if res["run"]["returncode"] != 0 or res["run"].get("timed_out"):
        print(log_text(res["run"]))
        print(f"RUN FAILED; log in {out.relative_to(ROOT)}/run.log")
        return 1
    if ncu:
        if res.get("ncu", {}).get("returncode") != 0:
            print(log_text(res.get("ncu", {})))
        print_summary(out, kernel=a.kernel)
    print(f"\n[gpu] logs: {out.relative_to(ROOT)}/")
    return 0


def cmd_ncu(a) -> int:
    if a.dir:
        out = Path(a.dir)
    else:
        reps = sorted(RUNS.rglob("ncu_raw.csv"), key=lambda p: p.stat().st_mtime)
        if not reps:
            sys.exit("no profiled runs yet: use `run ... --ncu`")
        out = reps[-1].parent
    print(f"[gpu] {out}")
    print_summary(out, kernel=a.kernel, section=a.section, full=a.full)
    return 0


class _null:
    def __enter__(self): return self
    def __exit__(self, *e): return False


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m tools.gpu", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="build and run a lesson on Modal")
    r.add_argument("lesson", help="path under lessons/ without .cu, e.g. 00_gemm_baselines/gemm")
    r.add_argument("--gpu", help="A100 or H100 (default: the lesson's `// target:` line)")
    r.add_argument("--ncu", action="store_true", help="also profile with Nsight Compute")
    r.add_argument("--set", default="detailed", help="ncu section set: basic, detailed, full, roofline")
    r.add_argument("--kernel", help="only profile kernels whose name matches this regex")
    r.add_argument("--nvcc-flag", action="append", help="extra nvcc flag (repeatable), e.g. --nvcc-flag=-DBM=128")
    r.add_argument("--timeout", type=int, default=600, help="seconds the binary may run (default 600)")
    r.add_argument("-v", "--verbose", action="store_true", help="stream Modal's image build / container logs")
    r.set_defaults(fn=cmd_run)

    n = sub.add_parser("ncu", help="show a saved Nsight Compute report (default: the latest)")
    n.add_argument("dir", nargs="?", help="a runs/<lesson>/<timestamp> directory")
    n.add_argument("--kernel", help="regex on kernel name")
    n.add_argument("--section", help="regex on section name, e.g. 'Memory Workload'")
    n.add_argument("--full", action="store_true", help="full section text instead of only NVIDIA's advice")
    n.set_defaults(fn=cmd_ncu)

    argv = sys.argv[1:]
    bin_args = argv[argv.index("--") + 1:] if "--" in argv else []   # everything after -- goes to the binary
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    a.args = bin_args
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
