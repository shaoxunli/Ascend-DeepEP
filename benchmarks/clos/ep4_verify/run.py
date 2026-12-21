"""Launch a matched single-node comparison without changing the installed DeepEP."""

import argparse
import datetime as dt
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from suite import (
    HERE,
    PINS,
    REVS,
    WORLD,
    case,
    digest,
    file_sha,
    harness_hash,
    load,
    matrix,
    require,
    save,
    schedule,
    supported,
)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, help="main wheel, prepared source tree, venv or Python executable")
    p.add_argument("--pr", type=Path, help="PR wheel, prepared source tree, venv or Python executable")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--from-git",
        action="store_true",
        help="check out both pinned revisions, initialize submodules, build and run",
    )
    source.add_argument(
        "--fetch-only",
        action="store_true",
        help="prepare the two source trees for another host without importing torch",
    )
    p.add_argument("--suite", choices=["smoke", "standard", "full"], default="standard")
    p.add_argument("--cases", type=Path, help="JSON array of case arguments, replaces --suite workload")
    p.add_argument("--samples", type=int)
    p.add_argument("--warmup", type=int)
    p.add_argument("--diagnostic-samples", type=int)
    p.add_argument("--blocks", type=int, default=1, help="number of independent ABBA blocks")
    p.add_argument("--aa-runs", type=int, help="additional A runs before ABBA")
    p.add_argument("--max-aiv", type=int, choices=(32, 48, 64), default=64, help="limit the Notify sweep")
    p.add_argument("--first-device", type=int, default=0)
    p.add_argument("--huge-pages", action="store_true")
    p.add_argument("--no-flush-l2", action="store_true")
    p.add_argument("--keep-traces", action="store_true", help="keep bulky CANN exports after parsing")
    p.add_argument("--explicit-global-clos", action="store_true", help="skip auto topology detection")
    p.add_argument(
        "--timeout", type=int, default=1800, help="per-case watchdog seconds including profiler export"
    )
    p.add_argument("--output", type=Path, help="new directory")
    p.add_argument("--report-only", type=Path, help="recompute from retained results, no NPU access")
    p.add_argument("--plan-only", action="store_true", help="print the plan, optionally write it via --output")
    p.add_argument("--self-test", action="store_true", help="offline contract and report tests")
    return p.parse_args(argv)


def build_plan(a):
    smoke = a.suite == "smoke"

    def option(n, small, standard):
        return n if n is not None else small if smoke else standard

    items = [case(**row) for row in load(a.cases)] if a.cases else matrix(a.suite, a.max_aiv)
    require(items and len(set(c["id"] for c in items)) == len(items), "duplicate or empty case matrix")
    require(any(supported(c, "A", "fresh") for c in items), "include a comparable main case, e.g. V1 d=n=8")
    cfg = dict(
        format=1,
        suite="custom" if a.cases else a.suite,
        revisions=REVS,
        shmem=PINS,
        samples=option(a.samples, 5, 50),
        warmup=option(a.warmup, 2, 10),
        diagnostic_samples=option(a.diagnostic_samples, 3, 10),
        first_device=a.first_device,
        flush_l2=not a.no_flush_l2,
        huge_pages=a.huge_pages,
        timeout=a.timeout,
        keep_traces=a.keep_traces,
        explicit=a.explicit_global_clos,
        cases=items,
        harness=harness_hash(),
        runs=schedule(option(a.aa_runs, 0, 2), a.blocks),
    )
    require(
        min(cfg[k] for k in ("samples", "diagnostic_samples", "warmup", "timeout")) >= 1
        and a.first_device >= 0,
        "positive sample counts, warmup and timeout required",
    )
    return cfg


def run_cmd(cmd, cwd, env, log=None, timeout=1800):
    print("+", *map(str, cmd), flush=True)
    if log is None:
        subprocess.run(cmd, check=True, cwd=cwd, env=env, timeout=timeout)
    else:
        with log.open("w", encoding="utf-8") as fp:
            subprocess.run(
                cmd, check=True, cwd=cwd, env=env, stdout=fp, stderr=subprocess.STDOUT, timeout=timeout
            )


def checkout_source(arm, root):
    """Use the two commits already in the test branch, without modifying its worktree."""
    dest = root / ("source_" + arm)
    dest.mkdir()
    rev = REVS[arm]
    upstream = "https://github.com/shaoxunli/Ascend-DeepEP.git"
    repo = HERE.parents[2]
    if (repo / ".git").exists() and subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", rev + "^{commit}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0:
        upstream = str(repo)
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"

    def git(*args):
        run_cmd(["git", *args], dest, env)

    git("init", "--quiet")
    git("fetch", "--no-tags", upstream, rev)
    git("checkout", "--quiet", "--detach", rev)
    gitlink = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD:third-party/shmem"], text=True
    ).strip()
    require(gitlink == PINS[arm], "unexpected SHMEM revision in source")
    modules = ["third-party/shmem", "third-party/deep_jit", "third-party/fmt"]
    if env.get("DEEPEP_BUILD_MEGAMOE") == "ON":
        modules.append("third-party/catlass")
    git("submodule", "update", "--init", "--recursive", "--", *modules)
    for path in modules:
        expected = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD:" + path], text=True)
        actual = subprocess.check_output(["git", "-C", str(dest / path), "rev-parse", "HEAD"], text=True)
        require(expected.strip() == actual.strip(), f"{arm} mismatch in {path}")
    return dest


def prepare(arm, src, root):
    """Only install into new per-run directories. No uninstall or modification of a shared Python."""
    area = root / ("install_" + arm)
    area.mkdir()
    src = Path(os.path.abspath(os.path.expanduser(str(src))))
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONHASHSEED="0",
    )
    for key in (
        "PYTHON_EXEC",
        "EP4_PACKAGE_ROOT",
        "DEEPEP_TRACE_DIR",
        "DEEPEP_CLOS_DISPATCH_HOST_TIMING",
        "DEEPEP_CLOS_TUNING_SESSION",
        "TRMT_LOG_ENABLE",
    ):
        env.pop(key, None)
    py = Path(sys.executable)
    origin = dict(input=str(src))
    if (src / "setup.py").exists() and (src / "deep_ep").is_dir():

        def git(*args):
            return subprocess.check_output(["git", "-C", str(src), *args], text=True).strip()

        require(git("rev-parse", "HEAD") == REVS[arm], f"{arm} checkout HEAD mismatch")
        require(git("rev-parse", "HEAD:third-party/shmem") == PINS[arm], "unexpected SHMEM gitlink")
        require(
            git("-C", "third-party/shmem", "rev-parse", "HEAD") == PINS[arm],
            "initialize the pinned SHMEM submodule first",
        )
        require(
            not git("status", "--porcelain", "--untracked-files=no"), "source tree has tracked modifications"
        )
        # Require offline-ready submodules and build dependencies, just as the repository does.
        for k in ("SHMEM_ROOT", "CATLASS_ROOT"):
            env.pop(k, None)
        env.setdefault("DEEPEP_NPU_ARCH", "Ascend950")
        run_cmd([py, "scripts/build_shmem.py"], src, env, area / "build_shmem.log", 7200)
        run_cmd(
            [
                py,
                "-m",
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "--no-index",
                "--no-cache-dir",
                "-w",
                area,
                ".",
            ],
            src,
            env,
            area / "build_wheel.log",
            7200,
        )
        src = area
    if src.is_dir() and (src / "bin/python").exists():
        src = src / "bin/python"
    if src.is_dir():
        wheels = list(src.glob("*.whl"))
        require(len(wheels) == 1, f"{src}: specify one wheel, Python executable or prepared checkout")
        src = wheels[0]
    require(src.is_file(), f"missing {src}. Put one .whl in each of main/ and pr/ or use --main and --pr")
    if src.suffix == ".whl":
        target = area / "packages"
        origin.update(wheel=str(src), sha256=file_sha(src))
        run_cmd(
            [py, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--target", target, src],
            area,
            env,
            area / "install.log",
        )
        env["EP4_PACKAGE_ROOT"] = str(target)
        env["PYTHONPATH"] = os.pathsep.join([str(target), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    else:
        require(os.access(src, os.X_OK), "Python executable is not executable")
        py = src
    probe = area / "probe.json"
    run_cmd([py, "-B", HERE / "worker.py", "--arm", arm, "--probe", probe], area, env)
    save(area / "origin.json", origin)
    return py, env, load(probe)


def matched(info, first):
    a, b = info["A"], info["B"]
    require(a["sources"] != b["sources"], "both installations are the same")
    for key in (
        "machine",
        "python",
        "torch",
        "torch_npu",
        "idx_bytes",
        "harness",
        "jit",
        "visible",
        "device_count",
        "arch",
        "build_aiv_limit",
        "settings",
    ):
        require(a[key] == b[key], f"unmatched runtime {key}: {a[key]} vs {b[key]}")
    require(first + WORLD <= a["device_count"], "four consecutive visible NPUs are required")


def stop_group(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def launch(plan, root, run, cfg, installation):
    name, arm = run["name"], run["arm"]
    py, env, _ = installation
    folder = root / name
    folder.mkdir()
    if shutil.which("npu-smi"):
        try:
            run_cmd(["npu-smi", "info"], folder, env, folder / "npu-smi.txt", 30)
        except (OSError, subprocess.SubprocessError) as exc:
            print("npu-smi unavailable:", exc)
    cmd = [
        str(py),
        "-B",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=4",
        "--max-restarts=0",
        str(HERE / "worker.py"),
        "--arm",
        arm,
        "--plan",
        str(plan),
        "--folder",
        str(folder),
    ]
    start = time.time()
    print(f"[{name}] log {folder / 'run.log'}", flush=True)
    status = {"started": start, "argv": cmd}
    try:
        with (folder / "run.log").open("w", encoding="utf-8") as fp:
            proc = subprocess.Popen(
                cmd, cwd=folder, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True
            )
            last_state, deadline = "", time.monotonic() + cfg["timeout"]
            try:
                while proc.poll() is None:
                    track = folder / "state0.json"
                    if track.exists():
                        state = load(track)
                        if state["case"] != last_state:
                            last_state = state["case"]
                            print(f"[{name} {state['index'] + 1}/{len(cfg['cases'])}] {last_state}", flush=True)
                            deadline = time.monotonic() + cfg["timeout"]
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"{name}/{last_state}: per-case timeout")
                    time.sleep(1)
            finally:
                stop_group(proc)
        status["code"] = proc.returncode
        require(proc.returncode == 0, f"{name}: torchrun exited {proc.returncode}. See {folder / 'run.log'}")
    except BaseException as exc:
        status.update(code=1, error=str(exc))
        raise
    finally:
        save(folder / "exit.json", dict(status, ended=time.time()))


def main():
    import json
    from report import generate

    args = arguments()
    if args.self_test:
        from selftest import test

        test()
        return 0
    if args.report_only:
        return generate(args.report_only.resolve())
    cfg = build_plan(args)
    name = dt.datetime.now().strftime("EP4_AB_%Y%m%d_%H%M%S")
    root = (args.output or Path(name)).resolve()
    if args.from_git or args.fetch_only:
        require(not args.main and not args.pr, "choose Git or explicit --main and --pr inputs")
    if args.plan_only:
        if args.output:
            root.mkdir(parents=True, exist_ok=False)
            save(root / "draft.json", cfg)
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return 0
    if args.fetch_only:
        root.mkdir(parents=True, exist_ok=False)
        for arm in ("A", "B"):
            print(f"Ready: {checkout_source(arm, root)}")
        return 0
    require(sys.platform.startswith("linux"), "NPU runs require Linux; use --self-test or --plan-only offline")
    import fcntl

    lock = (Path(tempfile.gettempdir()) / f"deepep_ep4_ab_{os.getuid()}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    root.mkdir(parents=True, exist_ok=False)
    print(f"EP4: {len(cfg['cases'])} cases, {len(cfg['runs'])} runs. Output: {root}", flush=True)
    save(root / "draft.json", cfg)
    try:
        if args.from_git:
            args.main = checkout_source("A", root)
            args.pr = checkout_source("B", root)
        installs = {
            "A": prepare("A", args.main or HERE / "main", root),
            "B": prepare("B", args.pr or HERE / "pr", root),
        }
        cfg["identities"] = {k: v[2] for k, v in installs.items()}
        matched(cfg["identities"], args.first_device)
        require(
            max(max(c["num_channels"], c["num_aiv"]) for c in cfg["cases"])
            <= cfg["identities"]["A"]["build_aiv_limit"],
            "case exceeds build AIV limit, see --max-aiv",
        )
        cfg["plan_hash"] = digest(cfg)
        path = root / "plan.json"
        save(path, cfg)
        for run in cfg["runs"]:
            launch(path, root, run, cfg, installs[run["arm"]])
    except BaseException as exc:
        save(root / "failure.json", {"error": str(exc), "traceback": __import__("traceback").format_exc()})
        if (root / "plan.json").exists():
            generate(root)
        raise
    return generate(root)


if __name__ == "__main__":
    sys.exit(main())
