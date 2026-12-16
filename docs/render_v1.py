"""Render docs/v1_single_stream.md from docs/v1_single_stream.md.in and the result files (stdlib only).

Every number in the note comes from results/ through this script: {{name}} is a scalar computed below,
{{table:name}} a Markdown table. Unknown or missing values fail the render instead of leaving a hole.
Usage: python3 docs/render_v1.py
"""

from __future__ import annotations

import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC, DST = REPO / "docs/v1_single_stream.md.in", REPO / "docs/v1_single_stream.md"
PREC = ["FP32 (TF32)", "FP16", "INT8 (Q/DQ, rest FP16)"]
SHORT = {"FP32 (TF32)": "fp32", "FP16": "fp16", "INT8 (Q/DQ, rest FP16)": "int8"}


def rcsv(p: str) -> list[dict]:
    return list(csv.DictReader(open(REPO / p)))


def rjson(p: str) -> dict:
    return json.loads((REPO / p).read_text())


def f(v, nd=2) -> str:
    return "n/a" if v in (None, "") else f"{float(v):.{nd}f}"


def pct(a: float, b: float) -> float:
    return 100.0 * (b - a) / a


def md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# --- figure: E2E stage breakdown (static SVG, light surface) ---------------------------------------------------
# Categorical slots 1-5 of the dataviz reference palette, fixed order (validated for adjacent pairs / stacks).
STAGE_COLORS = [("copy", "#257de0"), ("pre", "#f47230"), ("infer", "#00b894"), ("d2h", "#f2a600"),
                ("post", "#ee7fac")]
STAGE_NAMES = {"copy": "copy to pinned (CPU)", "pre": "preprocess (GPU)", "infer": "inference (TensorRT)",
               "d2h": "D2H", "post": "postprocess (CPU)", "other": "unattributed (total p50 - sum of stage p50s)"}
OTHER_COLOR = "#b4b4b4"  # neutral: residual, not a stage


def _ink(hexcol: str) -> str:
    """White or near-black label ink inside a fill, by relative luminance."""
    r, g, b = (int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    near_black_lum = 0.0097  # #191919
    c_white = 1.05 / (lum + 0.05)
    c_black = (lum + 0.05) / (near_black_lum + 0.05)
    return "#ffffff" if c_white >= c_black else "#191919"


def stacked_svg(rows: list[tuple[str, dict]], path: Path) -> None:
    W, left, right, bar_h, gap_y = 900, 190, 70, 34, 22
    segs_of = []
    for _, st in rows:  # stages + residual so that the bar length is the measured total p50
        resid = st["total"] - sum(st[k] for k, _ in STAGE_COLORS)
        segs_of.append([(k, c, st[k]) for k, c in STAGE_COLORS] + ([("other", OTHER_COLOR, resid)] if resid > 0 else []))
    xmax = max(st["total"] for _, st in rows)
    tick = 5 if xmax <= 40 else 10
    xmax_axis = tick * (int(xmax // tick) + 1)
    sx = (W - left - right) / xmax_axis
    legend = [(k, c) for k, c in STAGE_COLORS] + [("other", OTHER_COLOR)]
    hidden = {k for k, _ in STAGE_COLORS if all(st[k] * (W - left - right) / xmax < 1 for _, st in rows)}
    items, lx, ly = [], left, 36
    for k, col in legend:  # legend rows above the plot, fixed order, wrapped to the plot width
        name = STAGE_NAMES[k] + (" (not visible at this scale)" if k in hidden else "")
        w_item = 17 + 7.6 * len(name) + 22
        if lx + w_item > W - 10 and lx > left:
            lx, ly = left, ly + 20
        items.append((lx, ly, col, name))
        lx += w_item
    top = ly + 34
    H = top + len(rows) * (bar_h + gap_y) + 50
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="13" role="img" '
         f'aria-label="End-to-end latency per frame, p50 by stage, per precision">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{left}" y="22" fill="#191919" font-size="15" font-weight="600">'
         f'End-to-end latency per frame by stage (p50, ms; bar end = measured E2E p50)</text>']
    for lx, ly, col, name in items:
        o.append(f'<rect x="{lx:.1f}" y="{ly}" width="12" height="12" rx="2" fill="{col}"/>')
        o.append(f'<text x="{lx + 17:.1f}" y="{ly + 10}" fill="#666666">{name}</text>')
    for t in range(0, xmax_axis + 1, tick):  # recessive grid + axis labels
        x = left + t * sx
        o.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{H - 40}" stroke="#e5e5e5" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{H - 22}" fill="#666666" text-anchor="middle">{t}</text>')
    o.append(f'<text x="{left + (W - left - right) / 2:.0f}" y="{H - 4}" fill="#666666" text-anchor="middle">ms</text>')
    for i, ((label, st), all_segs) in enumerate(zip(rows, segs_of)):
        y = top + i * (bar_h + gap_y)
        o.append(f'<text x="{left - 10}" y="{y + bar_h / 2 + 5:.1f}" fill="#191919" text-anchor="end">{label}</text>')
        x = left
        segs = [(k, col, v) for k, col, v in all_segs if v * sx >= 0.5]
        for j, (k, col, v) in enumerate(segs):
            w = v * sx
            last = j == len(segs) - 1
            draw_w = max(w - (0 if last else 2), 0.5)  # 2px surface gap between segments
            if last:  # 4px rounded data end, square at the baseline side
                o.append(f'<path d="M{x:.1f},{y} h{max(draw_w - 4, 0):.1f} q4,0 4,4 v{bar_h - 8} q0,4 -4,4 '
                         f'h-{max(draw_w - 4, 0):.1f} z" fill="{col}"><title>{STAGE_NAMES[k]}: {v:.2f} ms</title></path>')
            else:
                o.append(f'<rect x="{x:.1f}" y="{y}" width="{draw_w:.1f}" height="{bar_h}" fill="{col}">'
                         f'<title>{STAGE_NAMES[k]}: {v:.2f} ms</title></rect>')
            txt = f"{v:.1f}"
            if draw_w >= 7.5 * len(txt) + 10:  # inline label only when it fits with padding
                o.append(f'<text x="{x + 6:.1f}" y="{y + bar_h / 2 + 5:.1f}" fill="{_ink(col)}">{txt}</text>')
            x += w
        total = st["total"]  # measured E2E p50 (median over reps), not the sum of stage p50s
        o.append(f'<text x="{x + 8:.1f}" y="{y + bar_h / 2 + 5:.1f}" fill="#191919" font-weight="600">'
                 f'{total:.1f}</text>')
    o.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(o) + "\n")


def main() -> None:
    runs = rcsv("results/bench/summary.csv")
    CONTROL_SUFFIXES = ("_headless", "_rebuilt")  # control runs, not part of the main matrix
    step5 = [r for r in runs if not r["run_id"].endswith(CONTROL_SUFFIXES)]

    def run(prec: str, kind: str, clocks: str = "jc") -> dict:
        m = [r for r in step5 if r["precision"] == prec and r["kind"] == kind and r["clocks"] == clocks]
        if len(m) != 1:
            raise SystemExit(f"expected 1 run for {prec}/{kind}/{clocks}, got {len(m)}")
        return m[0]

    def stages(run_id: str) -> dict:
        reps = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(REPO / f"results/bench/{run_id}/rep*.json")))]
        return {k: statistics.median(r["worker"]["latency_ms"][k]["p50"] for r in reps)
                for k in reps[0]["worker"]["latency_ms"]}

    amap = {(SHORT[p], prep): rjson(f"results/map/rfdetr-nano_{SHORT[p]}_trt10.16_{prep}.json")["AP_pct"]
            for p in PREC for prep in ("eval", "deploy")}
    V: dict[str, str] = {}
    T: dict[str, str] = {}

    # --- setup (from the first step-5 rep) ---
    rep0 = rjson(f"results/bench/{run(PREC[1], 'e2e')['run_id']}/rep0.json")
    h, c = rep0["host_metadata_start"], rep0["worker"]["container"]
    V.update(l4t=h["l4t"]["l4t"], jetpack=h["jetpack_pkg"], kernel=h["kernel"], nvpmodel=h["nvpmodel"]["mode"],
             tensorrt=c["tensorrt"], cuda=c["cuda_toolkit"], driver=c["nvidia_driver"], torch=c["torch"],
             gpu_max_mhz=f(h["gpu_devfreq"]["max_freq"] / 1e6, 0), model=h["model"],
             e2e_input=",".join(rep0["worker"]["inputs"]["shapes_hw"]),
             e2e_n_images=str(rep0["worker"]["inputs"]["n_images"]),
             window_s=f(min(float(r["min_window_s"]) for r in step5), 1),
             n_reps=str(min(int(r["n_reps"]) for r in step5)))
    ref = rjson("results/map/reference_roboflow.json")
    gate = rjson("results/map/gate_fp32.json")
    V.update(ap_ref=f(ref["AP50_95_pct"], 1), ap_gap_fp32=f(gate["gap_pts"]))

    # --- table v1 ---
    rows = []
    for p in PREC:
        g, e = run(p, "trtexec"), run(p, "e2e")
        rows.append([p, f(g["lat_p50_ms_median"]), f(g["lat_p99_ms_median"]), f(g["throughput_img_s_median"], 1),
                     f(g["VDD_IN_mJ_per_img_total_median"], 1), f(e["lat_p50_ms_median"]),
                     f(e["lat_p99_ms_median"]), f(e["throughput_img_s_median"], 1),
                     f(e["VDD_IN_mJ_per_img_total_median"], 1),
                     f(amap[(SHORT[p], "eval")]), f(amap[(SHORT[p], "deploy")])])
    T["v1"] = md_table(["Precision", "GPU-only p50 (ms)", "GPU-only p99 (ms)", "GPU-only img/s",
                        "GPU-only mJ/img (VDD_IN)", "E2E p50 (ms)", "E2E p99 (ms)", "E2E img/s",
                        "E2E mJ/img total (VDD_IN)", "AP eval (%)", "AP deploy (%)"], rows)

    # --- FP16 vs FP32, INT8 vs FP16 ---
    g32, g16, g8 = (float(run(p, "trtexec")["lat_p50_ms_median"]) for p in PREC)
    e32, e16, e8 = (float(run(p, "e2e")["lat_p50_ms_median"]) for p in PREC)
    V.update(fp32_over_fp16_gpu=f(g32 / g16), fp32_over_fp16_e2e=f(e32 / e16),
             dap_fp16_vs_fp32_eval=f(amap[("fp16", "eval")] - amap[("fp32", "eval")]),
             int8_vs_fp16_gpu_pct=f(pct(g16, g8), 1), int8_vs_fp16_e2e_pct=f(pct(e16, e8), 1),
             dap_int8_vs_fp16_eval=f(amap[("int8", "eval")] - amap[("fp16", "eval")]),
             dap_int8_vs_fp16_deploy=f(amap[("int8", "deploy")] - amap[("fp16", "deploy")]))

    # --- e2e stage breakdown ---
    rows, fig_rows = [], []
    for p in PREC:
        rid = run(p, "e2e")["run_id"]
        s = stages(rid)
        fig_rows.append((p, s))
        gpu = float(run(p, "trtexec")["lat_p50_ms_median"])
        non_inf = 100 * (1 - s["infer"] / s["total"])
        not_gpu_only = 100 * (1 - gpu / s["total"])
        rows.append([p, f(s["copy"]), f(s["pre"]), f(s["infer"]), f(s["d2h"]), f(s["post"]), f(s["total"]),
                     f(non_inf, 1), f(not_gpu_only, 1)])
        if p == "FP16":
            V.update(fp16_e2e_total_ms=f(s["total"]), fp16_d2h_ms=f(s["d2h"]))
            V.update(fp16_non_infer_stage_pct=f(non_inf, 1), fp16_not_gpu_only_pct=f(not_gpu_only, 1),
                     fp16_infer_stage_ms=f(s["infer"]), fp16_gpu_only_ms=f(gpu),
                     fp16_graph_gap_ms=f(s["infer"] - gpu), fp16_pre_ms=f(s["pre"]), fp16_post_ms=f(s["post"]),
                     fp16_copy_ms=f(s["copy"]))
        if p.startswith("INT8"):
            V.update(int8_infer_stage_ms=f(s["infer"]))
    stacked_svg(fig_rows, REPO / "docs/figures/v1_e2e_stages.svg")
    T["stages"] = md_table(["Precision", "copy", "pre (GPU)", "infer", "d2h", "post (CPU)", "total",
                            "outside infer stage (%)", "not seen by GPU-only bench (%)"], rows)

    # --- eval vs deploy preprocessing ---
    rows = [[p, f(amap[(SHORT[p], "eval")]), f(amap[(SHORT[p], "deploy")]),
             f(amap[(SHORT[p], "deploy")] - amap[(SHORT[p], "eval")])] for p in PREC]
    T["eval_deploy"] = md_table(["Precision", "AP eval preprocessing (%)", "AP deploy preprocessing (%)",
                                 "deploy - eval (pts)"], rows)
    V.update(dap_deploy_minus_eval_fp16=f(amap[("fp16", "deploy")] - amap[("fp16", "eval")]))

    # --- jetson_clocks vs default DVFS ---
    rows = []
    for p in PREC[1:]:
        a, b = run(p, "e2e", "jc"), run(p, "e2e", "dvfs")
        for k, lab in (("lat_p50_ms_median", "E2E p50 (ms)"), ("lat_p99_ms_median", "E2E p99 (ms)"),
                       ("VDD_IN_idle_mW_median", "VDD_IN idle (mW)"), ("VDD_IN_run_mW_median", "VDD_IN run (mW)"),
                       ("VDD_IN_mJ_per_img_total_median", "mJ/img total"),
                       ("VDD_IN_mJ_per_img_incr_median", "mJ/img incremental")):
            rows.append([p, lab, f(a[k]), f(b[k]), f(pct(float(a[k]), float(b[k])), 1)])
    T["clocks"] = md_table(["Precision", "Metric", "jetson_clocks", "default DVFS", "delta (%)"], rows)
    a, b = run("FP16", "e2e", "jc"), run("FP16", "e2e", "dvfs")
    V.update(jc_dvfs_p50_pct=f(pct(float(a["lat_p50_ms_median"]), float(b["lat_p50_ms_median"])), 1),
             jc_dvfs_total_mj_pct=f(pct(float(a["VDD_IN_mJ_per_img_total_median"]),
                                        float(b["VDD_IN_mJ_per_img_total_median"])), 1),
             jc_dvfs_idle_pct=f(pct(float(a["VDD_IN_idle_mW_median"]), float(b["VDD_IN_idle_mW_median"])), 1))

    def clk_state(run_id: str) -> dict:
        r = rjson(f"results/bench/{run_id}/rep0.json")
        h, pw = r["host_metadata_start"], r["power"]
        return {"gov": h["gpu_devfreq"]["governor"], "run_gpu": pw["run_stats"]["gpu_hz"]["min"] / 1e6,
                "run_gpu_max": pw["run_stats"]["gpu_hz"]["max"] / 1e6,
                "idle_emc": pw["idle_stats"]["emc_hz"]["mean"] / 1e6, "run_emc": pw["run_stats"]["emc_hz"]["mean"] / 1e6}
    cj, cd = clk_state(a["run_id"]), clk_state(b["run_id"])
    gpu_rng = (f"{f(cd['run_gpu'], 0)} MHz (min = max)" if round(cd["run_gpu"]) == round(cd["run_gpu_max"])
               else f"{f(cd['run_gpu'], 0)}-{f(cd['run_gpu_max'], 0)} MHz")
    V.update(dvfs_gpu_governor=cd["gov"], dvfs_run_gpu_range=gpu_rng,
             dvfs_idle_emc_mhz=f(cd["idle_emc"], 0), dvfs_run_emc_mhz=f(cd["run_emc"], 0),
             jc_idle_emc_mhz=f(cj["idle_emc"], 0))

    # --- energy: total first, incremental second ---
    def opt_run(prec: str, kind: str, clocks: str) -> dict | None:
        m = [r for r in step5 if r["precision"] == prec and r["kind"] == kind and r["clocks"] == clocks]
        return m[0] if m else None

    rows, rows_i = [], []
    for p in PREC:
        g, ej, ed = run(p, "trtexec"), run(p, "e2e"), opt_run(p, "e2e", "dvfs")
        rows.append([p, f(g["VDD_IN_mJ_per_img_total_median"], 1), f(ej["VDD_IN_mJ_per_img_total_median"], 1),
                     f(ed["VDD_IN_mJ_per_img_total_median"], 1) if ed else "not measured",
                     f(ej["VDD_IN_run_mW_median"], 0), f(ej["throughput_img_s_median"], 1)])
        rows_i.append([p, f(ej["VDD_IN_idle_mW_median"], 0), f(ej["VDD_IN_mJ_per_img_incr_median"], 1),
                       f(ed["VDD_IN_idle_mW_median"], 0) if ed else "not measured",
                       f(ed["VDD_IN_mJ_per_img_incr_median"], 1) if ed else "not measured"])
    T["energy"] = md_table(["Precision", "GPU-only mJ/img (jetson_clocks)", "E2E mJ/img (jetson_clocks)",
                            "E2E mJ/img (default DVFS)", "E2E VDD_IN run (mW)", "E2E img/s"], rows)
    T["energy_incr"] = md_table(["Precision", "idle mW (jetson_clocks)", "E2E incr. mJ/img (jetson_clocks)",
                                 "idle mW (default DVFS)", "E2E incr. mJ/img (default DVFS)"], rows_i)
    a16, b16 = run("FP16", "e2e", "jc"), run("FP16", "e2e", "dvfs")
    V.update(fp16_e2e_mj_total=f(a16["VDD_IN_mJ_per_img_total_median"], 1),
             fp16_e2e_mj_total_dvfs=f(b16["VDD_IN_mJ_per_img_total_median"], 1),
             jc_dvfs_incr_mj_pct=f(pct(float(a16["VDD_IN_mJ_per_img_incr_median"]),
                                       float(b16["VDD_IN_mJ_per_img_incr_median"])), 1))

    # --- control without IDE ---
    ctl = rcsv("results/bench/control_headless_vs_step5.csv")
    gated = [r for r in ctl if r["verdict"] in ("ok", "EXCEEDS")]
    T["control"] = md_table(["Kind", "Metric", "Main matrix", "Headless", "delta (%)", "verdict (2 %)"],
                            [[r["kind"], r["metric"], f(r["reference"]), f(r["control"]), f(r["delta_pct"]),
                              r["verdict"]] for r in ctl])
    V.update(control_max_abs_pct=f(max(abs(float(r["delta_pct"])) for r in gated)),
             control_threshold_pct=f(float(gated[0]["threshold_pct"]), 0))

    # --- control on the rebuilt image (same pinned base + lock file); pending until the run exists ---
    main_img = rjson(f"results/bench/{run('FP16', 'e2e')['run_id']}/rep0.json")["host_metadata_start"]["docker_image"]["id"]
    lk = rjson("results/env/image_lock_check.json")
    lock_txt = (f"all {lk['n_pinned_in_lock']} pinned package versions of the lock file match the rebuilt image"
                if lk["all_pins_match"] else f"{len(lk['mismatches'])} of {lk['n_pinned_in_lock']} pins differ")
    V["main_image_id"] = main_img.split(":")[-1][:12]
    rb = REPO / "results/bench/control_rebuilt_vs_main.csv"
    if rb.exists():
        ctl_rb = rcsv(str(rb.relative_to(REPO)))
        g_rb = [r for r in ctl_rb if r["verdict"] in ("ok", "EXCEEDS")]
        rb_imgs = {rjson(f"results/bench/{r['control_run']}/rep{k}.json")["host_metadata_start"]["docker_image"]["id"]
                   for r in ctl_rb for k in range(3)}
        if len(rb_imgs) != 1 or main_img in rb_imgs:
            raise SystemExit(f"rebuilt-image control: expected one image id different from {main_img}, got {rb_imgs}")
        rb_max = f(max(abs(float(r["delta_pct"])) for r in g_rb))
        n_exc = sum(r["verdict"] == "EXCEEDS" for r in g_rb)
        V["rebuilt_image_id"] = rb_imgs.pop().split(":")[-1][:12]
        V["rebuilt_control_sentence"] = (
            f"[M] The container image was later rebuilt from the same pinned base and lock file (id "
            f"`{V['rebuilt_image_id']}` vs `{V['main_image_id']}` for the main matrix; {lock_txt}, "
            f"`results/env/image_lock_check.json`). An FP16 control run on the rebuilt image (GPU-only trtexec and E2E, same "
            f"protocol) stays within {rb_max} % of the main matrix on every gated metric"
            + (f" ({n_exc} metric(s) above the threshold)" if n_exc else "")
            + f" (threshold {f(float(g_rb[0]['threshold_pct']), 0)} %, temperatures excluded, Appendix A). "
            f"Scope: FP16 only; FP32, INT8 and mAP were not re-run on the rebuilt image.")
        V["rebuilt_limit_sentence"] = (
            f"- Image rebuilt from the same pinned base and lock file after the main matrix; control run on the rebuilt "
            f"image within {rb_max} % of the main matrix (2.4), for FP16 only (GPU-only and E2E); FP32, INT8 and mAP "
            f"not re-run on the rebuilt image.")
        T["control_rebuilt"] = md_table(["Kind", "Metric", "Main matrix", "Rebuilt image", "delta (%)", "verdict (2 %)"],
                                        [[r["kind"], r["metric"], f(r["reference"]), f(r["control"]), f(r["delta_pct"]),
                                          r["verdict"]] for r in ctl_rb])
    else:
        V["rebuilt_image_id"] = "n/a"
        V["rebuilt_control_sentence"] = (
            f"[H] The container image was later rebuilt from the same pinned base and lock file (the main-matrix image "
            f"`{V['main_image_id']}` is no longer available; {lock_txt}, `results/env/image_lock_check.json`). "
            f"Pending: an FP16 control run on the rebuilt image.")
        V["rebuilt_limit_sentence"] = ("- Image rebuilt from the same pinned base and lock file after the main matrix; "
                                       "control run on the rebuilt image pending.")
        T["control_rebuilt"] = "*Pending: `scripts/control_headless.sh rebuilt`.*"

    # --- INT8 profile ---
    pr = rcsv("results/profile/fp16_vs_int8.csv")
    keep = [r for r in pr if r["dimension"] in ("category", "total")
            or (r["dimension"] == "layer_type" and r["group"] in ("Reformat", "fusion", "kgen", "gemm"))]
    T["profile"] = md_table(["Dimension", "Group", "FP16 n", "FP16 ms", "INT8 n", "INT8 ms", "delta ms"],
                            [[r["dimension"], r["group"], r["fp16_n"], f(r["fp16_ms"], 3), r["int8_n"],
                              f(r["int8_ms"], 3), f(r["delta_ms"], 3)] for r in keep])
    by = {(r["dimension"], r["group"]): r for r in pr}
    V.update(prof_reformat_fp16_n=by[("layer_type", "Reformat")]["fp16_n"],
             prof_reformat_int8_n=by[("layer_type", "Reformat")]["int8_n"],
             prof_fusion_fp16_n=by[("layer_type", "fusion")]["fp16_n"],
             prof_fusion_int8_n=by[("layer_type", "fusion")]["int8_n"],
             prof_layers_fp16=by[("total", "TOTAL profiled run (sum of layers)")]["fp16_n"],
             prof_layers_int8=by[("total", "TOTAL profiled run (sum of layers)")]["int8_n"],
             prof_timed_delta_ms=f(by[("total", "TOTAL timed run (CUDA graph, GPU compute mean)")]["delta_ms"]),
             prof_profiled_delta_ms=f(by[("total", "TOTAL profiled run (sum of layers)")]["delta_ms"]),
             prof_reformat_delta_ms=f(by[("layer_type", "Reformat")]["delta_ms"]),
             prof_myelin_delta_ms=f(by[("category", "myelin")]["delta_ms"]))

    # --- TL;DR: capacity overestimate of trtexec for one stream ---
    g16r, e16r = run("FP16", "trtexec"), run("FP16", "e2e")
    V.update(fp16_gpu_img_s=f(g16r["throughput_img_s_median"], 1), fp16_e2e_img_s=f(e16r["throughput_img_s_median"], 1),
             trtexec_overestimate_x=f(float(g16r["throughput_img_s_median"]) / float(e16r["throughput_img_s_median"])))

    # --- sustained regime: temperatures reached in the main matrix ---
    main_jc = [r for r in step5 if r["clocks"] == "jc"]
    V.update(tj_end_max_c=f(max(float(r["tj_end_C_median"]) for r in main_jc), 1))

    # --- preprocessing micro-benchmark ---
    pv = rjson("results/preprocess/variants.json")
    lat, ops = pv["latency_ms"], pv["cuda_ops"]
    hh, ww = pv["input_hw"]
    V.update(pre_mb_input=f(hh * ww * 3 / 1e6, 1), pre_mb_float=f(hh * ww * 3 * 4 / 1e6, 1),
             pre_bench_iters=str(pv["iters_per_variant"]),
             pre_cur_p50=f(lat["current"]["p50"]), pre_cur_p99=f(lat["current"]["p99"]),
             pre_fr_p50=f(lat["float_resize"]["p50"]), pre_u8_p50=f(lat["uint8_resize"]["p50"]),
             pre_fr_pct=f(100 * (pv["p50_ratio_vs_current"]["float_resize"] - 1), 0),
             pre_u8_pct=f(100 * (pv["p50_ratio_vs_current"]["uint8_resize"] - 1), 0),
             pre_cur_kernels=f(ops["current"]["kernels_per_call"], 0),
             pre_fr_kernels=f(ops["float_resize"]["kernels_per_call"], 0),
             pre_u8_kernels=f(ops["uint8_resize"]["kernels_per_call"], 0),
             pre_h2d_ms=f(ops["current"]["h2d_us_per_call"] / 1e3),
             pre_fr_maxdiff=f"{pv['max_abs_diff_vs_current']['float_resize']:.0e}",
             pre_u8_maxdiff=f(pv["max_abs_diff_vs_current"]["uint8_resize"], 4),
             pre_clocks=("jetson_clocks on, asserted at start and end"
                         if pv.get("expect_clocks") == "on" and all(pv["jetson_clocks_inferred_active_start_end"])
                         else "jetson_clocks state not asserted"))
    T["preprocess"] = md_table(
        ["Variant", "Order of operations", "CUDA kernels / frame", "p50 (ms)", "p99 (ms)", "vs current (%)",
         "max abs diff vs current"],
        [[n, pv["variants"][n].replace("|", "\\|"), f(ops[n]["kernels_per_call"], 0), f(lat[n]["p50"]),
          f(lat[n]["p99"]), f(100 * (pv["p50_ratio_vs_current"][n] - 1), 1),
          f"{pv['max_abs_diff_vs_current'][n]:.1e}"] for n in ("current", "float_resize", "uint8_resize")])

    # --- how to reproduce: durations observed on this board, from result files and tracked logs ---
    def span_min(run_id: str) -> float:
        reps = [rjson(str(Path(p).relative_to(REPO)))
                for p in sorted(glob.glob(str(REPO / f"results/bench/{run_id}/rep*.json")))]
        return (reps[-1]["timeline_unix"]["worker_exit"] - reps[0]["timeline_unix"]["idle_start"]) / 60

    def log_span_min(path: str, start_re: str, end_re: str | None = None) -> float:
        """Wall time between the last line matching start_re and the next line matching end_re (default: last line)."""
        ts = [m for m in re.findall(r"^\[\w+ (\d\d):(\d\d):(\d\d)\] (.*)$", (REPO / path).read_text(), re.M)]
        sec = [int(h) * 3600 + int(mi) * 60 + int(se) for h, mi, se, _ in ts]
        i0 = max(i for i, t in enumerate(ts) if re.search(start_re, t[3]))  # last (re)start
        i1 = len(ts) - 1 if end_re is None else min(i for i, t in enumerate(ts) if i > i0 and re.search(end_re, t[3]))
        return (sec[i1] - sec[i0]) / 60

    builds = [rjson(f"results/engines/rfdetr-nano_b1_op17_{s_}_trt10.16.json")["build_seconds_wall"]
              for s_ in ("fp32", "fp16", "int8")]
    V.update(dur_builds_min=f(sum(builds) / 60, 0),
             dur_matrix_jc_min=f(sum(span_min(r["run_id"]) for r in main_jc), 0),
             dur_matrix_dvfs_min=f(sum(span_min(r["run_id"]) for r in step5 if r["clocks"] == "dvfs"), 0),
             dur_map_min=f(log_span_min("results/bench/step5_single_stream.log", r"phase B", r"phase C"), 0),
             dur_ablation_min=f(log_span_min("results/int8_ablation/run.log", r"reference sha256"), 0),
             dur_bisect_min=f(log_span_min("results/int8_ablation/run_bisect.log", r"reference sha256"), 0),
             dur_control_min=f(sum(span_min(r["run_id"]) for r in runs if r["run_id"].endswith("_headless")), 0),
             dur_preprocess_s=f(pv["duration_s"], 0))

    # --- INT8 ablation / bisection ---
    ab = rcsv("results/int8_ablation/summary.csv")
    T["ablation"] = md_table(
        ["Variant", "Label", "Calib.", "Excluded (requested)", "+ModelOpt auto", "AP eval", "dAP eval vs FP16",
         "dAP deploy vs FP16", "GPU-only p50 (ms)", "INT8 boundary layers"],
        [[r["variant"], r["label"], r["calibration"] or "", (r["nodes_to_exclude_requested"] or "").replace("|", "\\|"),
          r["n_auto_excluded_by_modelopt"] or "", f(r["AP_eval_pct"]), f(r["dAP_eval_vs_fp16_pts"]),
          f(r["dAP_deploy_vs_fp16_pts"]), f(r["trtexec_gpu_p50_ms"], 3), r["profile_int8_boundary_n"] or ""]
         for r in ab])
    V["ablation_variants"] = ", ".join(r["variant"] for r in ab if not r["variant"].startswith("ref_"))
    abv = {r["variant"]: r for r in ab}
    for v in ("A", "B", "C", "D", "ref_int8"):
        if v in abv:
            V[f"dap_{v.lower()}_eval"] = f(abv[v]["dAP_eval_vs_fp16_pts"])
            V[f"dap_{v.lower()}_deploy"] = f(abv[v]["dAP_deploy_vs_fp16_pts"])
            V[f"gpu_p50_{v.lower()}"] = f(abv[v]["trtexec_gpu_p50_ms"], 3)
            V[f"boundaries_{v.lower()}"] = abv[v]["profile_int8_boundary_n"]
    if "C" in abv and "D" in abv:
        V["dap_c_plus_d_eval"] = f(float(abv["C"]["dAP_eval_vs_fp16_pts"]) + float(abv["D"]["dAP_eval_vs_fp16_pts"]))
    V["gpu_p50_fp16_ref"] = f(abv["ref_fp16"]["trtexec_gpu_p50_ms"], 3)

    text = SRC.read_text()
    missing = sorted({m for m in re.findall(r"\{\{(table:)?([a-z0-9_]+)\}\}", text)
                      if (m[1] not in T if m[0] else m[1] not in V)}, key=str)
    if missing:
        raise SystemExit(f"unknown placeholders: {missing}")
    text = re.sub(r"\{\{table:([a-z0-9_]+)\}\}", lambda m: T[m.group(1)], text)
    text = re.sub(r"\{\{([a-z0-9_]+)\}\}", lambda m: str(V[m.group(1)]), text)
    header = ("<!-- GENERATED by docs/render_v1.py from docs/v1_single_stream.md.in and results/: do not edit by hand. "
              "-->\n\n")
    DST.write_text(header + text)
    print(f"wrote {DST.relative_to(REPO)} ({len(V)} values, {len(T)} tables)")


if __name__ == "__main__":
    main()
