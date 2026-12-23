"""Host-side benchmark orchestrator (stdlib only; run with the host python3 from the repo root).

One invocation = one (engine, kind) configuration, N repetitions. Each repetition:
  0. `docker ps` recorded; the rep is REFUSED if any container is running (e.g. one left behind by a killed tmux)
  1. host metadata snapshot (bench/sysinfo.py), nvpmodel mode asserted (never changed here); host activity (load
     average, top 10 processes by CPU and RSS, VS Code server / node-claude agent presence) at rep start and end
  2. tegrastats sampler started (host)
  3. IDLE window: nothing launched, --idle-s seconds
  4. worker launched in the container (docker/run.sh): bench/worker_trtexec.py, bench/worker_e2e.py or
     bench/worker_nstream.py (v2, N cameras; --rep k gives the seed of the random phases); it warms up, then measures
     >= --duration-s s and >= --min-iters images (not nstream), and reports its steady-state window in unix time
     nstream only, --decode-streams N: bench/decode_load.py decodes N H.265 streams next to it, from before the worker
     starts until after it ends; the run is invalid if the decoder did not keep up (protocol, A24)
  5. tegrastats stopped; power over the idle and steady-state windows, mJ/image total and incremental vs idle
Outputs: results/bench/<run_id>/rep<k>.{json,power.csv.gz} (+ the worker's own files) and run.json.

Changing power mode is NOT automated: `sudo nvpmodel -m <id>` may require a reboot and needs the user's OK.

Example:
  python3 -m bench.run --kind e2e --engine data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine --expect-mode 25W \
    --expect-clocks on --input-hw 1080x1920
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bench import decode_load, sysinfo, tegrastats  # noqa: E402
from bench.worker_nstream import headline  # noqa: E402

IMAGE = "jmc:r39.2-trt10.16-torch2.14.1"  # measurement tag; smoke tests build jmc:smoke-* (scripts/smoke_clone.sh)
PRECISION_LABEL = {"fp32": "FP32 (TF32)", "fp16": "FP16", "int8": "INT8 (Q/DQ, rest FP16)",
                   "fp16st": "FP16 (strongly typed)"}
WORKER = {"trtexec": "bench/worker_trtexec.py", "e2e": "bench/worker_e2e.py", "nstream": "bench/worker_nstream.py"}
INVALID_RC = 3  # nstream: the run finished and is recorded, but a validity check failed (a camera not served is valid)


def engine_record(engine: Path, rec_path: Path | None = None, label: str | None = None) -> dict:
    rec_path = REPO / (rec_path or Path("results/engines") / f"{engine.stem}.json")
    rec = json.loads(rec_path.read_text())
    sha = hashlib.sha256((REPO / engine).read_bytes()).hexdigest()
    if sha != rec["engine_sha256"]:
        raise SystemExit(f"{engine}: sha256 {sha[:12]} != build record {rec['engine_sha256'][:12]} ({rec_path})")
    return {"record": str(rec_path.relative_to(REPO)), "precision": rec["precision"],
            "label": label or PRECISION_LABEL[rec["precision"]], "engine_sha256": sha, "onnx": rec["onnx"],
            "trtexec_version": rec["trtexec_version"]}


def wait_cool(max_tj: float | None, timeout_s: float) -> dict:
    t0 = time.time()
    tj = sysinfo.temperatures_c().get("tj-thermal")
    while max_tj is not None and tj is not None and tj > max_tj and time.time() - t0 < timeout_s:
        time.sleep(5)
        tj = sysinfo.temperatures_c().get("tj-thermal")
    return {"max_tj_C": max_tj, "waited_s": round(time.time() - t0, 1), "tj_C": tj}


def check_clocks(expect: str, state: dict, when: str) -> None:
    """--expect-clocks on|off: fail the run if the jetson_clocks state (bench/sysinfo.py) does not match."""
    if expect == "any":
        return
    active = state.get("inferred_active")
    if active is None and "raw" in state:  # root: jetson_clocks --show available, not parsed -> refuse to guess
        raise SystemExit("jetson_clocks state not inferable; run without root or use --expect-clocks any")
    if active != (expect == "on"):
        raise SystemExit(f"jetson_clocks expected {expect} but inferred_active={active} at rep {when}: {state}")


def check_no_container(when: str) -> dict:
    """Refuse to measure while any container runs (killing a tmux session does NOT stop a container it launched).
    Called before each rep, before the idle window: at that point none of ours may run either."""
    ps = sysinfo.docker_ps()
    if not ps["ok"]:
        raise SystemExit(f"docker ps failed ({when}): {ps['error']}")
    if ps["n_running"]:
        lines = "; ".join(f"{c['id']} {c['image']} ({c['names']}, {c['status']})" for c in ps["containers"])
        raise SystemExit(f"{ps['n_running']} container(s) running at {when}, refusing to measure: {lines}. "
                         f"Stop them (docker stop <id>) if they are leftovers.")
    return ps


def check_image_env() -> None:
    """docker/run.sh honours JMC_IMAGE (smoke tests); measurements always use the measurement tag."""
    if os.environ.get("JMC_IMAGE", IMAGE) != IMAGE:
        raise SystemExit(f"JMC_IMAGE={os.environ['JMC_IMAGE']} set: measurements use {IMAGE} only (unset JMC_IMAGE)")


def start_decoder(prefix: Path, streams: int) -> subprocess.Popen:
    """Returns once every stream has given 2 s of frames. Python and GStreamer messages go to <prefix>.decode.log."""
    with open(f"{prefix}.decode.log", "w") as log:
        p = subprocess.Popen([sys.executable, "bench/decode_load.py", "--streams", str(streams), "--out", str(prefix.relative_to(REPO))],
                             cwd=REPO, stdout=subprocess.PIPE, stderr=log, text=True)
    for line in p.stdout:  # it gives up by itself after 20 s
        if line.strip() == "ready":
            return p
    raise SystemExit(f"decoder failed rc={p.wait()}, see {prefix}.decode.log")


def stop_decoder(p: subprocess.Popen) -> None:
    p.terminate()
    p.stdout.read()
    if p.wait(timeout=30) != 0:
        raise SystemExit(f"decoder ended with rc={p.returncode}")


def run_rep(args, run_dir: Path, k: int, worker_extra: list[str]) -> dict:
    cool = wait_cool(args.cooldown_max_tj, args.cooldown_timeout_s)
    meta0 = sysinfo.host_metadata(REPO, IMAGE)
    check_image_env()
    if meta0["docker_image"]["id"] is None:
        raise SystemExit(f"image {IMAGE} not found")
    meta0["docker_ps"] = check_no_container(f"rep {k} start")
    meta0["host_activity"] = sysinfo.host_activity()  # before tegrastats/idle: background load at rep start
    if meta0["nvpmodel"]["mode"] != args.expect_mode:
        raise SystemExit(f"power mode is {meta0['nvpmodel']['mode']}, expected {args.expect_mode}: not changing it")
    check_clocks(args.expect_clocks, meta0["jetson_clocks"], "start")
    prefix = run_dir / f"rep{k}"
    decoder = None
    ts = tegrastats.TegraStats(args.tegrastats_ms, raw_log=Path(f"{prefix}.tegrastats.log.gz")).start()
    try:
        idle_a = time.time()
        time.sleep(args.idle_s)
        idle_b = time.time()
        # relative docker/run.sh (cwd=REPO): no absolute path in the recorded command
        cmd = ["./docker/run.sh", "python3", WORKER[args.kind], "--engine", args.engine,
               "--warmup-s", str(args.warmup_s), "--duration-s", str(args.duration_s),
               *(["--rep", str(k)] if args.kind == "nstream" else ["--min-iters", str(args.min_iters)]),
               "--out", str(prefix.relative_to(REPO)), *worker_extra]
        if args.decode_streams:
            decoder = start_decoder(prefix, args.decode_streams)
        nvdec0 = decode_load.nvdec_state()["active_ms"] if args.kind == "nstream" else None
        t_launch = time.time()
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        t_exit = time.time()
        nvdec_ms = decode_load.nvdec_state()["active_ms"] - nvdec0 if args.kind == "nstream" else None
        if decoder:
            stop_decoder(decoder)
        Path(f"{prefix}.worker.log").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            raise SystemExit(f"worker failed rc={p.returncode}, see {prefix}.worker.log")
        time.sleep(1.0)
    finally:
        samples = ts.stop()
        if decoder and decoder.poll() is None:
            decoder.kill()
    tegrastats.write_csv_gz(samples, Path(f"{prefix}.power.csv.gz"))
    w = json.loads(Path(f"{prefix}.json").read_text())
    win = (w["window_start_unix"], w["window_end_unix"])
    power = tegrastats.power_report(samples, (idle_a, idle_b), win, w["n_images"])
    decode = decode_load.report(prefix, win) if decoder else None
    meta1 = {"time_unix": time.time(), "temperatures_c": sysinfo.temperatures_c(), **sysinfo.clocks_snapshot(),
             "nvpmodel": sysinfo.nvpmodel(), "host_activity": sysinfo.host_activity(),
             "docker_ps": sysinfo.docker_ps(), "docker_image": sysinfo.docker_image(IMAGE)}
    check_clocks(args.expect_clocks, meta1["jetson_clocks"], "end")
    checks = {
        "expect_clocks": args.expect_clocks,
        "jetson_clocks_inferred_active_start_end": [meta0["jetson_clocks"].get("inferred_active"),
                                                    meta1["jetson_clocks"].get("inferred_active")],
        "steady_window_s": w["window_s"],
        "steady_window_ge_required": w["window_s"] >= args.duration_s,
        # an overloaded N finishes few frames and is still a valid run: the worker has its own validity checks
        **({"nstream_run_valid": w["valid"]["ok"]} if args.kind == "nstream" else
           {"n_images_ge_min_iters": w["n_images"] >= args.min_iters}),
        **({"decoder_kept_up": decode["ok"]} if decode else {"nvdec_not_used": nvdec_ms == 0} if args.kind == "nstream" else {}),
        "power_mode_unchanged": meta1["nvpmodel"]["mode"] == args.expect_mode,
        "image_id_unchanged": meta1["docker_image"]["id"] == meta0["docker_image"]["id"],
        "no_oc_events_in_window": not any(power["run_stats"].get("oc_event_cnt_delta", {}).values()),
        "gpu_freq_constant_in_window": (power["run_stats"]["gpu_hz"]["min"] == power["run_stats"]["gpu_hz"]["max"]),
        "tegrastats_max_gap_s": power["run_stats"]["sample_period_s"]["max"],
    }
    rep = {
        "rep": k,
        "cooldown": cool,
        "host_metadata_start": meta0,
        "host_metadata_end": meta1,
        "timeline_unix": {"idle_start": idle_a, "idle_end": idle_b, "worker_launch": t_launch,
                          "steady_start": win[0], "steady_end": win[1], "worker_exit": t_exit},
        "worker_cmd": " ".join(cmd),
        "worker": w,
        "power": power,
        **({"decode": decode} if decode else {}),
        "checks": checks,
    }
    Path(f"{prefix}.json").write_text(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=WORKER)
    ap.add_argument("--engine", required=True, help="repo-relative path to a data/engines/*.engine")
    ap.add_argument("--expect-mode", required=True, help="nvpmodel mode name that must be active, e.g. 25W")
    ap.add_argument("--expect-clocks", required=True, choices=["on", "off", "any"],
                    help="required jetson_clocks state (checked at the start and end of every rep)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--first-rep", type=int, default=0, help="number of the first repetition (nstream: seed of its phases)")
    ap.add_argument("--idle-s", type=float, default=30)
    ap.add_argument("--warmup-s", type=float, default=10)
    ap.add_argument("--duration-s", type=float, default=60, help="minimum steady-state measurement window")
    ap.add_argument("--min-iters", type=int, default=1000)
    ap.add_argument("--tegrastats-ms", type=int, default=100)
    ap.add_argument("--cooldown-max-tj", type=float, default=None, help="wait until tj <= this before each rep")
    ap.add_argument("--cooldown-timeout-s", type=float, default=600)
    ap.add_argument("--decode-streams", type=int, default=0, help="nstream: H.265 streams decoded by NVDEC next to the pipeline")
    ap.add_argument("--tag", default="", help="free suffix for the run id")
    ap.add_argument("--engine-record", default=None, help="build record JSON (default results/engines/<stem>.json)")
    ap.add_argument("--label", default=None, help="table label (default from the precision)")
    ap.add_argument("--out-root", default="results/bench")
    args, worker_extra = ap.parse_known_args()
    if args.decode_streams and args.kind != "nstream":
        ap.error("--decode-streams: --kind nstream only")

    eng = engine_record(Path(args.engine), Path(args.engine_record) if args.engine_record else None, args.label)
    mode = sysinfo.nvpmodel()["mode"]
    if mode != args.expect_mode:
        raise SystemExit(f"power mode is {mode}, expected {args.expect_mode}: not changing it")
    check_clocks(args.expect_clocks, sysinfo.clocks_snapshot()["jetson_clocks"], "launch")
    check_image_env()
    check_no_container("launch")
    clk = {"on": "jc", "off": "dvfs", "any": "anyclk"}[args.expect_clocks]
    run_id = "_".join(x for x in (time.strftime("%Y%m%d-%H%M%S"), args.expect_mode, clk, eng["precision"],
                                  args.kind, args.tag) if x)
    run_dir = REPO / args.out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"[bench] {run_id}: {eng['label']} {args.kind}, {args.reps} reps -> {run_dir.relative_to(REPO)}", flush=True)
    reps, all_ok = [], True
    for k in range(args.first_rep, args.first_rep + args.reps):
        r = run_rep(args, run_dir, k, worker_extra)
        reps.append(f"rep{k}.json")
        if args.kind == "nstream":
            rs, failed = r["power"]["run_stats"], [c for c, v in r["checks"].items() if v is False]
            all_ok &= not failed
            print(f"[bench] rep{k}: {headline(r['worker'])}  GR3D {rs['gr3d_pct']['mean']:.0f} %  CPU per core (%) "
                  f"{rs['cpu_core_mean_pct']}" + (f"  decode {r['decode']['streams']} streams, p99 {r['decode']['worst_decode_p99_ms']:.0f} ms" if "decode" in r else "") + (f"  FAILED CHECKS {failed}" if failed else ""), flush=True)
            continue
        lat = r["worker"].get("latency_ms", {}).get("total") or r["worker"]["gpu_compute_ms"]
        vin = r["power"]["rails"]["VDD_IN"]
        print(f"[bench] rep{k}: n={r['worker']['n_images']} window={r['worker']['window_s']:.1f}s "
              f"p50={lat['p50']:.3f} p99={lat['p99']:.3f} ms  VDD_IN {vin['run_mean_mW']:.0f} mW "
              f"(idle {vin['idle_mean_mW']:.0f})  {vin['mJ_per_image_total']:.1f} mJ/img total, "
              f"{vin['mJ_per_image_incremental']:.1f} incremental  checks={r['checks']}", flush=True)
    run = {"run_id": run_id, "kind": args.kind, "engine": args.engine, "engine_info": eng,
           "power_mode": args.expect_mode, "clocks": clk, "args": vars(args), "worker_extra_args": worker_extra, "reps": reps}
    (run_dir / "run.json").write_text(json.dumps(run, indent=2))
    print(f"[bench] done: {run_dir.relative_to(REPO)}", flush=True)
    if not all_ok:
        sys.exit(INVALID_RC)


if __name__ == "__main__":
    main()
