"""Render docs/v2_protocol.md from docs/v2_protocol.md.in and the v1 result files (stdlib only).

Same rule as docs/render_v1.py: every measured number comes from results/, an unknown placeholder fails the render.
Usage: python3 docs/render_v2.py
"""

from __future__ import annotations

import random
import re
import statistics
import sys
from pathlib import Path

from render_v1 import REPO, f, md_table, rcsv, rjson

sys.path.insert(0, str(REPO))
from bench.core_stalls import UEVENT_PHASE_S  # noqa: E402
from bench.v2_step0 import GATE_PCT, TAG, V1_RUNS, v1_baselines  # noqa: E402  (same baselines as the step 0 verdicts)

SRC, DST = REPO / "docs/v2_protocol.md.in", REPO / "docs/v2_protocol.md"
FPS = 15.0
N_MAX = 8


def worst_latency_random(seed: int, n: int, service_ms: float) -> float:
    """Worst camera's latency for a periodic FIFO server with constant service time (load < 1), phases of `seed`."""
    rng = random.Random(seed)
    phases = [rng.random() * 1000 / FPS for _ in range(N_MAX)][:n]
    free, worst = 0.0, 0.0
    for k in range(20):  # periodic from the second period on
        worst = 0.0
        for p in sorted(phases):
            due = p + k * 1000 / FPS
            free = max(free, due) + service_ms
            worst = max(worst, free - due)
    return worst


def bounds() -> dict:
    """Numbers behind section 5, from v1: throughput bound (img/s) and time per frame (ms) of each configuration."""
    b = v1_baselines()
    e2e = V1_RUNS["fp16"][1]
    row = next(r for r in rcsv("results/bench/summary.csv") if r["run_id"] == e2e)
    serial, e2e_ms = float(row["throughput_img_s_median"]), float(row["lat_p50_ms_median"])
    jitter = float(row["lat_p99_ms_median"]) - e2e_ms
    pre = rjson("results/preprocess/variants.json")["latency_ms"]
    gain = 1 - pre["float_resize"]["p50"] / pre["current"]["p50"]
    gpu_ms = b["fp16"]["pre_p50_ms"] + b["fp16"]["infer_p50_ms"]
    fr_ms = b["fp16"]["pre_p50_ms"] * (1 - gain) + b["fp16"]["infer_p50_ms"]
    cpu_ms = e2e_ms - gpu_ms  # copy, D2H, post and the residual: once per frame, outside the GPU
    return {"b": b, "e2e_ms": e2e_ms, "jitter": jitter, "gain": gain, "gpu_ms": gpu_ms, "fr_ms": fr_ms, "cpu_ms": cpu_ms,
            "ips": {"serial": serial, "overlap": 1000 / gpu_ms, "fr": 1000 / fr_ms}}


def predicted_ms(B: dict, config: str, n: int, seed: int | None = None) -> float | None:
    """Section 5: latency of the worst camera; None = break (load >= 1). seed None: synchronized phases. Random phases were
    predicted in series only."""
    if n * FPS >= B["ips"][config]:
        return None
    if seed is not None:
        if config != "serial":
            raise ValueError("no prediction for random phases outside series")
        return worst_latency_random(seed, n, B["e2e_ms"])
    return {"serial": n * B["e2e_ms"], "overlap": B["cpu_ms"] + n * B["gpu_ms"], "fr": B["cpu_ms"] + n * B["fr_ms"]}[config]


def merge(V: dict, new: dict) -> None:
    """An amendment may not redefine a value of an earlier section: those are frozen."""
    if both := {k for k in V.keys() & new.keys() if V[k] != new[k]}:
        raise SystemExit(f"placeholders defined twice with different values: {sorted(both)}")
    V.update(new)


def values() -> dict[str, str]:
    B = bounds()
    b, e2e_ms, jitter, gain, gpu_ms, fr_ms, cpu_ms = (B[k] for k in ("b", "e2e_ms", "jitter", "gain", "gpu_ms", "fr_ms", "cpu_ms"))
    serial = B["ips"]["serial"]
    V = {"serial_ips": f(serial, 1), "overlap_ips": f(1000 / gpu_ms, 1), "fr_ips": f(1000 / fr_ms, 1),
         "gpu_ms": f(gpu_ms), "fr_gain": f(100 * gain, 0), "period": f(1000 / FPS, 1)}
    for k, ips, n in (("serial", serial, 5), ("overlap", 1000 / gpu_ms, 6), ("fr", 1000 / fr_ms, 7)):
        V[f"{k}_n"], V[f"{k}_load"] = f(ips / FPS, 2), f(100 * n * FPS / ips, 0)
    for p in ("fp16", "int8"):
        V[f"{p}_graph"], V[f"{p}_infer"] = f(b[p]["graph_p50_ms"]), f(b[p]["infer_p50_ms"])
        V[f"{p}_gap"] = f(b[p]["infer_p50_ms"] - b[p]["graph_p50_ms"])
        V[f"fus_{p}"] = str(b[p]["layers"]["fusion"])

    def cell(k: str, n: int) -> str:
        p = predicted_ms(B, k, n)
        return f"break (load {f(100 * n * FPS / B['ips'][k], 0)} %)" if p is None else f(p, 0)

    def rnd(n: int) -> str:
        p = [predicted_ms(B, "serial", n, s) for s in (0, 1, 2)]
        return "break" if None in p else " / ".join(f(x, 0) for x in p)

    V["table_p99"] = md_table(["N", "Serial, synchronized", "Serial, random phases (seeds 0 / 1 / 2)",
                               "Overlap, synchronized", "Overlap + `float_resize`, synchronized"],
                              [[n, cell("serial", n), rnd(n), cell("overlap", n), cell("fr", n)]
                               for n in range(1, N_MAX + 1)])
    V.update({"e2e": f(e2e_ms, 1), "cpu_ms": f(cpu_ms, 1), "fr_ms": f(fr_ms), "jitter": f(jitter, 1),
              "jitter5": f(5 * jitter, 1), "sync1": f(e2e_ms, 0), "sync5": f(5 * e2e_ms, 0)})
    st = rjson(f"results/v2/engines/{TAG}_fp16st_trt10.16.json")["layers"]["by_layer_type_and_output_dtype"]
    V["fus_st"], V["ref_st"] = (str(sum(n for k, n in st.items() if k.startswith(t + "|"))) for t in ("fusion", "Reformat"))
    g = b["fp16"]["graph_p50_ms"]
    merge(V, amendments(b, cpu_ms, fr_ms))
    V["gate_share"] = f(100 * GATE_PCT / 100 * g / (b["fp16"]["infer_p50_ms"] - g), 0)
    return V


def amendments(b: dict, cpu_ms: float, fr_ms: float) -> dict[str, str]:
    """Section 7: same bounds as section 5, with the inference stage at its CUDA graph p50."""
    g = b["fp16"]["graph_p50_ms"]
    rows, V = [], {}
    for name, ms in (("Overlap + CUDA graph", b["fp16"]["pre_p50_ms"] + g),
                     ("Overlap + `float_resize` + CUDA graph", fr_ms - b["fp16"]["infer_p50_ms"] + g)):
        n = int(1000 / ms / FPS)
        rows.append([name, f"{1000 / ms:.1f} [D]", f(1000 / ms / FPS), f"**{n}**", f"{100 * n * FPS * ms / 1000:.0f} %",
                     f(cpu_ms + n * ms, 0), f"N = {n + 1} (load {100 * (n + 1) * FPS * ms / 1000:.0f} %)"])
        V["fr_graph_n"], V["fr_graph_next"] = str(n), str(n + 1)
    rows[-1][3] += ", ceiling"
    V["table_graph"] = md_table(["Configuration", "Throughput bound (img/s)", "Bound / 15", "Predicted N", "GPU load at that N",
                                 "Worst camera at that N, synchronized (ms)", "Break"], rows)
    post = {r["quantity"]: r["value"] for r in rcsv("results/v2/step0/posthoc.csv")}
    V["int8_vs_st"] = f(post["INT8 vs strongly typed FP16"], 1)
    V["fus_lost"] = str(b["fp16"]["layers"]["fusion"] - b["int8"]["layers"]["fusion"])
    V["gate"] = f(GATE_PCT, 0)
    row = next(r for r in rcsv("results/bench/summary.csv") if r["run_id"] == V1_RUNS["fp16"][1])
    V["e2e2"] = f(row["lat_p50_ms_median"])
    closed = [rjson(str(p.relative_to(REPO)))["worker"]["processed_frames_ms"] for p in
              sorted((REPO / "results/v2/nstream").glob("*_nstream_n1_closed/rep?.json"))]
    V["slot_cpu"] = f(sum(statistics.median(r[k]["p50"] for r in closed) for k in ("post", "copy", "launch")), 1)
    merge(V, after_rows_1_2(b, V))
    return V


def revised(b: dict) -> dict:
    """A15: time per frame of the base from rows 1 and 2; savings from the v1 micro-benchmark and from trtexec."""
    cap = [r for r in rcsv("results/v2/rows_1_2/capacity.csv") if (r["mode"], r["n"], r["valid"]) == ("overlap", "8", "True")]
    ms, pre = (statistics.median(float(r[k]) for r in cap) for k in ("ms_per_img", "pre_ms_mean"))
    row = next(r for r in rcsv("results/v2/rows_1_2/curves.csv") if (r["mode"], r["phases"], r["n"]) == ("overlap", "sync", "1"))
    p1 = statistics.median(float(row[f"worst_p99_ms_rep{i}"]) for i in range(3))
    v = rjson("results/preprocess/variants.json")["latency_ms"]
    fr = pre * (1 - v["float_resize"]["p50"] / v["current"]["p50"])
    graph = b["fp16"]["infer_p50_ms"] - b["fp16"]["graph_p50_ms"]
    return {"ms": ms, "pre": pre, "p1": p1, "rates": [float(r["img_per_s"]) for r in cap],
            "saving": {"base": 0.0, "fr": fr, "graph": graph, "fr_graph": fr + graph}}


def revised_ms(R: dict, config: str, n: int) -> float | None:
    """A15, synchronized phases: worst camera at N; None = break."""
    s = R["saving"][config]
    return None if n * FPS * (R["ms"] - s) >= 1000 else R["p1"] + (n - 1) * R["ms"] - n * s


def after_rows_1_2(b: dict, V: dict) -> dict[str, str]:
    """A11 to A17."""
    d = "results/v2/rows_1_2/"
    R, brk = revised(b), {(r["mode"], r["phases"]): r for r in rcsv(d + "breaks.csv")}
    cont, late = rcsv(d + "contention.csv"), rcsv(d + "generator_late.csv")
    n7 = next(r for r in cont if (r["phases"], r["n"]) == ("sync", "7"))
    stalls, var = rjson("results/v2/generator/core_stalls.json"), rjson("results/preprocess/variants.json")
    reps = rcsv(d + "reps.csv")
    out = {"r12_serial": brk["serial", "sync"]["largest_served_n_below_it"], "r12_overlap": brk["overlap", "sync"]["largest_served_n_below_it"],
           "copy_pct_max": f(max(float(r["copy_change_pct"]) for r in cont), 0),
           "copy_ms": f(float(n7["copy_overlap_ms"]) - float(n7["copy_serial_ms"])),
           "slot_worst": f(max(float(r["avoidable_idle_pct_worst_rep"]) for r in rcsv(d + "slots.csv") if r["mode"] == "overlap")),
           "late_invalid": str(sum(r["valid"] == "False" for r in reps)), "late_runs": str(len(reps)), "late_n": str(len(late)),
           "late_uevent": str(sum(r["at_tj_thermal_uevent"] == "True" for r in late)), "stall_s": f(stalls["duration_s"], 0),
           "stall_normal_max": f(max(p["max_late_ms"] for p in stalls["probes"] if p["priority"] == "normal"), 1),
           "stall_rt_max": f(max(p["max_late_ms"] for p in stalls["probes"] if p["priority"] != "normal"), 1),
           "stall_udev": f(max(v for p in stalls["probes"] for e in p["late"] if UEVENT_PHASE_S[0] <= e["phase_in_1.024_s"] <= UEVENT_PHASE_S[1]
                               for c, v in e.get("cpu_ms_by_thread_since_last_look", {}).items() if "udev" in c), 1),
           "stall_normal": str(stalls["n_late_total"]["normal"]), "stall_rt": str(stalls["n_late_total"]["real_time"]),
           "fr_maxdiff": f"{var['max_abs_diff_vs_current']['float_resize']:.1e}",
           "ap_v1": f(100 * rjson("results/map/rfdetr-nano_fp16_trt10.16_deploy.json")["coco_stats"]["AP"]),
           "rev_cost": f(R["ms"]), "rev_pre": f(R["pre"]), "rev_p1": f(R["p1"]), "rev_p6": f(revised_ms(R, "base", 6), 0),
           "cap_min": f(min(R["rates"])), "cap_max": f(max(R["rates"])),
           "rev_ips": f(1000 / R["ms"], 1), "rev_fr_ips": f(1000 / (R["ms"] - R["saving"]["fr"]), 1),
           "cap_short": f(100 * (1 - min(R["rates"]) / (7 * FPS)), 1), "cap_queue": f(600 * (1 - min(R["rates"]) / (7 * FPS)), 1),
           "fr_kernels": f(var["cuda_ops"]["float_resize"]["kernels_per_call"], 0),
           "cur_kernels": f(var["cuda_ops"]["current"]["kernels_per_call"], 0), "t1_n8": f(float(brk["overlap", "sync"]["at_break_t1_cpu_pct"]), 0)}
    rows = []
    for k, name in (("base", "Overlap (base)"), ("fr", "+ `float_resize`"), ("graph", "+ CUDA graph"), ("fr_graph", "+ both")):
        ms = R["ms"] - R["saving"][k]
        n = int(1000 / ms / FPS)
        rows.append([name, f"{ms:.2f} {'[M]' if k == 'base' else '[D]'}", f(1000 / ms, 1), f(1000 / ms / FPS), f"**{n}**" + (", measured" if k == "base" else ""),
                     f"{100 * n * FPS * ms / 1000:.1f} %", f(revised_ms(R, k, n), 0), f"N = {n + 1} (load {100 * (n + 1) * FPS * ms / 1000:.0f} %)"])
    chk = rjson("results/v2/float_resize/acceptance.json")["detections"]["images"]
    noise = {r["against_v1"]: r for r in rjson("results/v2/float_resize/noise_sensitivity.json")["runs"]}
    out |= {"chk_ok": str(sum(r["ok"] for r in chk)), "chk_n": str(sum(r["n_paired"] for r in chk)),
            "chk_score": f(max(r["max_score_diff"] for r in chk), 3), "chk_box": f(max(r["max_box_diff_px"] for r in chk), 1),
            **{f"noise{e}_ok": " and ".join(str(noise[f"v1 + noise 1e-0{e}, seed {s}"]["images_within_tolerance"]) for s in (0, 1)) for e in (6, 7)},
            "ap_v1_eval": f(100 * rjson("results/map/rfdetr-nano_fp16_trt10.16_eval.json")["coco_stats"]["AP"])}
    merge(out, after_rows_3_5(b))
    out["table_revised"] = md_table(["Configuration", "Time per frame (ms)", "Throughput bound (img/s)", "Bound / 15", "Revised N", "Load at that N",
                                     "Worst camera at that N, synchronized (ms)", "Break"], rows)
    return out


def full_queue(config: str, n: str, col: str = "ms_per_img") -> float:
    """Synchronized, queue never empty: median of the valid 60 s repetitions. config: its name in rows_3_5, or "overlap" (rows 1 and 2)."""
    base = config == "overlap"
    rows = [r for r in rcsv(f"results/v2/{'rows_1_2' if base else 'rows_3_5'}/capacity.csv") if (r["phases"], r["n"], r["valid"]) == ("sync", n, "True")
            and (r["mode"] if base else r["config"]) == config and "_10min" not in r["source"]]
    return statistics.median(float(r[col]) for r in rows)


def after_rows_3_5(b: dict) -> dict[str, str]:
    """A21 to A28."""
    rows = []
    for name, cfg, n, k in (("Overlap", "overlap", 8, "infer"), ("+ `float_resize`", "overlap + float_resize", 8, "infer"),
                            ("+ CUDA graph", "overlap + CUDA graph", 8, "graph"), ("+ both", "overlap + both", 9, "graph")):
        ms, more = full_queue(cfg, str(n)), b["int8"][f"{k}_p50_ms"] - b["fp16"][f"{k}_p50_ms"]
        rows.append([name, n, f(1000 / FPS / n), f"{ms:.2f} [M]", f"{ms + more:.2f} [D]", f"{n * FPS * ms / 10:.0f} %", f"{n * FPS * (ms + more) / 10:.0f} %"])
    first = "results/v2/decode/first_clip/"  # A24 and A25 were written with it; A28 replaces it
    clip, alone = rjson(first + "clip.json"), rjson(first + "decoder_alone.json")
    ms, budget, need = full_queue("overlap + both", "9"), 1000 / FPS / 8, 8 * FPS
    mb = clip["width"] * clip["height"] * 1.5 / 1e6
    gbs = 3 * mb * need / 1e3
    n8 = next(r for r in rcsv("results/v2/rows_3_5/curves.csv") if (r["config"], r["phases"], r["n"]) == ("overlap + both", "sync", "8"))
    p99 = max(float(n8[f"worst_p99_ms_rep{i}"]) for i in range(3))
    ser = [r for r in rcsv("results/v2/rows_1_2/capacity.csv") if (r["mode"], r["phases"], r["n"], r["valid"]) == ("serial", "sync", "6", "True")]
    n5 = next(r for r in rcsv("results/v2/rows_1_2/curves.csv") if (r["mode"], r["phases"], r["n"]) == ("serial", "sync", "5"))
    ips = statistics.median(float(r["img_per_s"]) for r in ser)
    c2, alone2 = rjson("results/v2/decode/clip.json"), rjson("results/v2/decode/decoder_alone.json")
    between = lambda c: [x for i, x in enumerate(c["frame_bytes"]) if i % c["gop_frames"]]  # noqa: E731
    size, p2 = c2["frame_bytes_by_type"], between(c2)
    base, fr = (lambda c: full_queue("overlap", "8", c)), (lambda c: full_queue("overlap + float_resize", "8", c))
    return {"table_int8": md_table(["Configuration", "N where FP16 fails", "Time available per frame (ms)", "FP16 (ms)", "INT8 (ms)", "FP16 load", "INT8 load"], rows),
            "int8_pre": f(b["int8"]["pre_p50_ms"]), "fp16_pre": f(b["fp16"]["pre_p50_ms"]),
            "sat_pre": f(base("pre_ms_mean") - fr("pre_ms_mean")), "sat_ms": f(base("ms_per_img") - fr("ms_per_img")),
            "sat_base_ips": f(base("img_per_s"), 1), "sat_fr_ips": f(fr("img_per_s"), 1),
            "clip_kbps": f(clip["kbps_measured"] / 1000, 1), "dec_budget": f(budget), "dec_ms": f(ms), "dec_margin": f(budget - ms),
            "dec_margin_pct": f(100 * (budget - ms) / ms, 1), "dec_alone": f(alone["decoded_fps"], 0), "dec_need": f(need, 0),
            "dec_gr3d_max": f(alone["gr3d_pct_max"], 0),
            "dec_load": f(100 * need / alone["decoded_fps"], 0), "dec_mb": f(mb, 1), "dec_gbs": f(gbs, 1), "dec_bw_pct": f(gbs / 1.024, 1),
            "dec_cost": f(ms * gbs / 102.4), "dec_p99": f(p99 + 8 * ms * gbs / 102.4, 1), "dec_p99_now": f(p99, 1),
            "clip1_p": f(statistics.median(between(clip)) / 1000, 1), "clip2_z0": f(c2["zoom"][0]), "clip2_z1": f(c2["zoom"][1]),
            "clip2_x": f(c2["pan_px_per_frame"][0], 1), "clip2_y": f(c2["pan_px_per_frame"][1], 1), "clip2_noise": f(c2["noise_sd"], 0),
            "clip2_preset": re.search(r"preset (\w+)", c2["encoder"])[1], "clip2_target": f(c2["kbps_target"] / 1000, 0), "clip2_mbps": f(c2["kbps_measured"] / 1000, 1),
            "clip2_idr": f(size["idr"]["median"] / 1000, 0), "clip2_p": f(size["between_idr"]["median"] / 1000, 0),
            "clip2_small": str(sum(x < 5000 for x in p2)), "clip2_np": str(len(p2)), "dec2_alone": f(alone2["decoded_fps"], 0),
            "dec2_load": f(100 * need / alone2["decoded_fps"], 0), "ser_p99": f(statistics.median(float(n5[f"worst_p99_ms_rep{i}"]) for i in range(3)), 0), "ser_ips": f(ips, 1), "ser_load": f(100 * 5 * FPS / ips, 0)}


def render() -> str:
    V, text = values(), SRC.read_text()
    missing = sorted(set(re.findall(r"\{\{([a-z0-9_]+)\}\}", text)) - V.keys())
    if missing:
        raise SystemExit(f"unknown placeholders: {missing}")
    text = re.sub(r"\{\{([a-z0-9_]+)\}\}", lambda m: V[m.group(1)], text)
    return "<!-- GENERATED by docs/render_v2.py from docs/v2_protocol.md.in and results/: do not edit by hand. -->\n\n" + text


def main() -> None:
    DST.write_text(render())
    print(f"wrote {DST.relative_to(REPO)}")


if __name__ == "__main__":
    main()
