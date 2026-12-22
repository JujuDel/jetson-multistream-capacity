"""Render docs/v2_protocol.md from docs/v2_protocol.md.in and the v1 result files (stdlib only).

Same rule as docs/render_v1.py: every measured number comes from results/, an unknown placeholder fails the render.
Usage: python3 docs/render_v2.py
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

from render_v1 import REPO, f, md_table, rcsv, rjson

sys.path.insert(0, str(REPO))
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


def values() -> dict[str, str]:
    b = v1_baselines()
    e2e = V1_RUNS["fp16"][1]
    row = next(r for r in rcsv("results/bench/summary.csv") if r["run_id"] == e2e)
    serial, e2e_ms = float(row["throughput_img_s_median"]), float(row["lat_p50_ms_median"])
    jitter = float(row["lat_p99_ms_median"]) - e2e_ms
    pre = rjson("results/preprocess/variants.json")["latency_ms"]
    gain = 1 - pre["float_resize"]["p50"] / pre["current"]["p50"]
    gpu_ms = b["fp16"]["pre_p50_ms"] + b["fp16"]["infer_p50_ms"]
    fr_ms = b["fp16"]["pre_p50_ms"] * (1 - gain) + b["fp16"]["infer_p50_ms"]
    V = {"serial_ips": f(serial, 1), "overlap_ips": f(1000 / gpu_ms, 1), "fr_ips": f(1000 / fr_ms, 1),
         "gpu_ms": f(gpu_ms), "fr_gain": f(100 * gain, 0), "period": f(1000 / FPS, 1)}
    for k, ips, n in (("serial", serial, 5), ("overlap", 1000 / gpu_ms, 6), ("fr", 1000 / fr_ms, 7)):
        V[f"{k}_n"], V[f"{k}_load"] = f(ips / FPS, 2), f(100 * n * FPS / ips, 0)
    for p in ("fp16", "int8"):
        V[f"{p}_graph"], V[f"{p}_infer"] = f(b[p]["graph_p50_ms"]), f(b[p]["infer_p50_ms"])
        V[f"{p}_gap"] = f(b[p]["infer_p50_ms"] - b[p]["graph_p50_ms"])
        V[f"fus_{p}"] = str(b[p]["layers"]["fusion"])
    cpu_ms = e2e_ms - gpu_ms  # copy, D2H, post and the residual: once per frame, outside the GPU
    cols = {"serial": lambda n: n * e2e_ms, "overlap": lambda n: cpu_ms + n * gpu_ms, "fr": lambda n: cpu_ms + n * fr_ms}
    ips = {"serial": serial, "overlap": 1000 / gpu_ms, "fr": 1000 / fr_ms}

    def cell(k: str, n: int) -> str:
        load = n * FPS / ips[k]
        return f(cols[k](n), 0) if load < 1 else f"break (load {f(100 * load, 0)} %)"

    def rnd(n: int) -> str:
        return " / ".join(f(worst_latency_random(s, n, e2e_ms), 0) for s in (0, 1, 2)) if n * FPS < serial else "break"

    V["table_p99"] = md_table(["N", "Serial, synchronized", "Serial, random phases (seeds 0 / 1 / 2)",
                               "Overlap, synchronized", "Overlap + `float_resize`, synchronized"],
                              [[n, cell("serial", n), rnd(n), cell("overlap", n), cell("fr", n)]
                               for n in range(1, N_MAX + 1)])
    V.update({"e2e": f(e2e_ms, 1), "cpu_ms": f(cpu_ms, 1), "fr_ms": f(fr_ms), "jitter": f(jitter, 1),
              "jitter5": f(5 * jitter, 1), "sync1": f(e2e_ms, 0), "sync5": f(5 * e2e_ms, 0)})
    st = rjson(f"results/v2/engines/{TAG}_fp16st_trt10.16.json")["layers"]["by_layer_type_and_output_dtype"]
    V["fus_st"], V["ref_st"] = (str(sum(n for k, n in st.items() if k.startswith(t + "|"))) for t in ("fusion", "Reformat"))
    g = b["fp16"]["graph_p50_ms"]
    V.update(amendments(b, cpu_ms, fr_ms))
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
    return V


def main() -> None:
    V, text = values(), SRC.read_text()
    missing = sorted(set(re.findall(r"\{\{([a-z0-9_]+)\}\}", text)) - V.keys())
    if missing:
        raise SystemExit(f"unknown placeholders: {missing}")
    text = re.sub(r"\{\{([a-z0-9_]+)\}\}", lambda m: V[m.group(1)], text)
    DST.write_text("<!-- GENERATED by docs/render_v2.py from docs/v2_protocol.md.in and results/: do not edit by hand. "
                   "-->\n\n" + text)
    print(f"wrote {DST.relative_to(REPO)} ({len(V)} values)")


if __name__ == "__main__":
    main()
