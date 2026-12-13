# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark of the decode KV-cache write of the Ergo global layers, write only.

What it times: one compiled graph that does the cache write of L global layers (default 16,
sharing one slot mapping, as the layers of one KV cache group do) for one decode step, and
nothing else: no attention kernel, no MoE, no model. It answers how much of a decode step the
write costs and which write variant is cheapest, with the real ``ErgoAttention._decode_write``
code and the real switches:

    noop                 the same graph without any write (launch and sync floor)
    bf16                 BF16 cache: two index_put_ (what the BF16 layers do)
    fp8_current          FP8 cache, one-pass K write + decode clamp (what the FP8 server runs)
    fp8_clamp_narrow     + VLLM_NEURON_ERGO_FP8_DECODE_CLAMP_NARROW=1
    fp8_hoist_index      + VLLM_NEURON_ERGO_FP8_DECODE_HOIST_INDEX=1
    fp8_lane_scatter     + VLLM_NEURON_ERGO_FP8_DECODE_LANE_SCATTER=1
    fp8_all_three        all three switches together

at N cache blocks (default 1024 and 7200) and decode batch B (default 1, 8, 32), 200 timed
iterations after the warm-up (the warm-up includes the compile). It prints a table and writes
JSON.

Run on one NeuronCore (needs a trn2 box; this path has not been run, see the notes below):

    NEURON_RT_VISIBLE_CORES=0 python contrib/models/ergo/tools/fp8_write_bench.py --json out.json

Dry run on CPU (no device; the numbers are CPU eager timings, not device numbers):

    python contrib/models/ergo/tools/fp8_write_bench.py --cpu --blocks 1024 --batch 1 8 --iters 20

Notes:
 - Every number is wall time per step of the whole graph launch, host overhead and device sync
   included. The ``noop`` row is that overhead; subtract it to get the write.
 - One KV head per core (the decode path assumes it), head dim 128, block size 32.
 - ``--cache plain_fp8`` (default) is the separate_fp8 binding (a plain FP8 cache);
   ``--cache u8`` is the uint8 carrier. BF16 is always a plain BF16 cache.
 - Each FP8 variant is checked once on fresh caches: its written bytes (blocks above 0) must
   equal the fp8_current bytes. Block 0 is excluded (the lane scatter writes zeros there).
 - On a device the compile of each variant is a separate graph and takes minutes; the table
   reports it as compile_s. ``--cpu-compile`` traces the same functions under dynamo fullgraph
   (aot_eager) on CPU, to check the graph builds.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn

FP8 = torch.float8_e4m3fn
D, BS = 128, 32  # head dim and block size of the global layers (one KV head per core)
FP8_FLAG_NAMES = {
    "clamp": "_FP8_DECODE_CLAMP",
    "one_pass": "_FP8_DECODE_ONE_PASS",
    "narrow": "_FP8_DECODE_CLAMP_NARROW",
    "hoist": "_FP8_DECODE_HOIST_INDEX",
    "lane": "_FP8_DECODE_LANE_SCATTER",
}


def _fp8_flags(narrow=False, hoist=False, lane=False):
    return {"clamp": True, "one_pass": True, "narrow": narrow, "hoist": hoist, "lane": lane}


VARIANTS = {
    "noop": {"kind": "noop"},
    "bf16": {"kind": "bf16"},
    "fp8_current": {"kind": "fp8", "flags": _fp8_flags()},
    "fp8_clamp_narrow": {"kind": "fp8", "flags": _fp8_flags(narrow=True)},
    "fp8_hoist_index": {"kind": "fp8", "flags": _fp8_flags(hoist=True)},
    "fp8_lane_scatter": {"kind": "fp8", "flags": _fp8_flags(lane=True)},
    "fp8_all_three": {"kind": "fp8", "flags": _fp8_flags(narrow=True, hoist=True, lane=True)},
}


def _load_ergo():
    """Import the Ergo model as ``ergo_neuron`` (the name the tests use), from the source tree if needed."""
    try:
        return importlib.import_module("ergo_neuron.model")
    except ImportError:
        pass
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    spec = importlib.util.spec_from_file_location(
        "ergo_neuron", os.path.join(src, "__init__.py"), submodule_search_locations=[src]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ergo_neuron"] = mod
    spec.loader.exec_module(mod)
    return importlib.import_module("ergo_neuron.model")


def make_layer(M, kind, num_blocks, device, cache):
    """An ErgoAttention carrying only what the decode write reads: a global layer with its caches."""
    a = M.ErgoAttention.__new__(M.ErgoAttention)
    nn.Module.__init__(a)
    a.num_kv_heads_per_rank, a.head_dim = 1, D
    a.sliding_window = None
    a._kv_view = None
    a.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
    a.v_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
    if kind == "bf16":
        a.k_cache = torch.zeros(num_blocks, 1, BS, D, dtype=torch.bfloat16, device=device)
        a.v_cache = torch.zeros(num_blocks, 1, BS, D, dtype=torch.bfloat16, device=device)
        a.fp8_packed = False
    elif cache == "plain_fp8":
        a.k_cache = torch.zeros(num_blocks, 1, BS // 2, D, 2, dtype=FP8, device=device)
        a.v_cache = torch.zeros(num_blocks, 1, BS, D, dtype=FP8, device=device)
        a.fp8_packed = True
    else:  # uint8 carrier: caches are uint8 graph inputs, rows are bitcast onto them
        a._k_store = torch.zeros(num_blocks, 1, BS // 2, D, 2, dtype=torch.uint8, device=device)
        a._v_store = torch.zeros(num_blocks, 1, BS, D, dtype=torch.uint8, device=device)
        a.k_cache, a.v_cache = a._k_store, a._v_store
        a._kv_view = (FP8, True)
        a.fp8_packed = True
    return a


def cache_bytes(a):
    k = a._k_store if getattr(a, "_kv_view", None) is not None else a.k_cache
    v = a._v_store if getattr(a, "_kv_view", None) is not None else a.v_cache
    to_u8 = lambda t: t.view(torch.uint8) if t.dtype != torch.bfloat16 else t.view(torch.int16)
    return to_u8(k).clone(), to_u8(v).clone()


def make_slot_pool(n_blocks, batch, pool, seed):
    """Per step: one live row per request, each in its own block above 0, any position (odd and even)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(pool):
        blocks = torch.randperm(n_blocks - 1, generator=g)[:batch] + 1
        out.append(blocks * BS + torch.randint(0, BS, (batch,), generator=g))
    return out


def step_fn(layers, k, v, slots, fp8_kv, noop):
    """The graph under test: the write section of one decode step for every layer of one group."""
    if not noop:
        md = {"slot_mapping": slots, "block_size": BS}
        for a in layers:
            a._decode_write(k, v, md, slots, BS, 1, fp8_kv)
    return k.sum()  # small output the host can wait on


def _sync(device, out):
    if device.type == "cpu":
        return
    out.cpu()  # one graph launch is in order: the output is ready when the whole graph, writes included, is


class flags:
    """Set the module-level switches of ergo_neuron.model for one variant, restore on exit."""

    def __init__(self, M, spec):
        self.M, self.spec, self.saved = M, spec, {}

    def __enter__(self):
        for key, name in FP8_FLAG_NAMES.items():
            self.saved[name] = getattr(self.M, name)
            if self.spec["kind"] == "fp8":
                setattr(self.M, name, self.spec["flags"][key])
            else:
                setattr(self.M, name, False if key in ("narrow", "hoist", "lane") else self.saved[name])
        return self

    def __exit__(self, *exc):
        for name, val in self.saved.items():
            setattr(self.M, name, val)


def run_variant(M, name, spec, n_blocks, batch, args, device, backend, ref_bytes=None):
    kind = spec["kind"]
    torch.manual_seed(0)
    layers = [make_layer(M, kind, n_blocks, device, args.cache) for _ in range(args.layers)]
    fp8_kv = kind == "fp8"
    noop = kind == "noop"
    pool = [s.to(device) for s in make_slot_pool(n_blocks, batch, args.pool, seed=n_blocks * 131 + batch)]
    k = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)  # some rows above 240 and 448
    v = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)
    result = {"variant": name, "blocks": n_blocks, "batch": batch, "layers": args.layers}
    with flags(M, spec):
        if backend is None:
            fn = step_fn
        else:
            torch._dynamo.reset()
            fn = torch.compile(step_fn, backend=backend, fullgraph=True)
        t0 = time.perf_counter()
        out = fn(layers, k, v, pool[0], fp8_kv, noop)  # first call: compile (device) and one step
        _sync(device, out)
        result["compile_s"] = round(time.perf_counter() - t0, 3)
        if fp8_kv and ref_bytes is not None:  # bytes of one step on fresh caches, blocks above 0
            chk = [make_layer(M, kind, n_blocks, device, args.cache) for _ in range(2)]
            _sync(device, fn(chk, k, v, pool[0], fp8_kv, noop))
            got = [t[1:] for t in cache_bytes(chk[0])]
            result["bytes_equal_to_fp8_current"] = all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(got, ref_bytes))
        for i in range(args.warmup):
            _sync(device, fn(layers, k, v, pool[i % len(pool)], fp8_kv, noop))
        times = []
        for i in range(args.iters):
            s = pool[i % len(pool)]
            t = time.perf_counter()
            out = fn(layers, k, v, s, fp8_kv, noop)
            _sync(device, out)
            times.append((time.perf_counter() - t) * 1e3)
    times.sort()
    pct = lambda p: times[min(len(times) - 1, int(p * len(times)))]
    result.update(
        iters=len(times),
        median_ms=round(statistics.median(times), 4),
        mean_ms=round(statistics.fmean(times), 4),
        p10_ms=round(pct(0.10), 4),
        p90_ms=round(pct(0.90), 4),
        min_ms=round(times[0], 4),
        per_layer_us=round(statistics.median(times) * 1e3 / args.layers, 2),
    )
    return result


def fp8_reference_bytes(M, n_blocks, batch, args, device):
    """Bytes (blocks above 0) that the fp8_current write leaves on fresh caches after one step."""
    spec = VARIANTS["fp8_current"]
    pool = make_slot_pool(n_blocks, batch, args.pool, seed=n_blocks * 131 + batch)
    torch.manual_seed(0)
    layer = make_layer(M, "fp8", n_blocks, device, args.cache)
    torch.manual_seed(0)
    k = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)
    v = (torch.randn(1, batch, D) * 100).to(torch.bfloat16).to(device)
    with flags(M, spec):
        step_fn([layer, layer], k, v, pool[0].to(device), True, False)
    return [t[1:].cpu() for t in cache_bytes(layer)]


def print_table(results, measured_on):
    print(f"\nDecode KV-write microbench, measured on: {measured_on}")
    print("median ms per step (L layers in one graph); 'minus noop' is the write alone; 'vs current' compares fp8 rows\n")
    hdr = f"{'variant':<18}{'blocks':>7}{'batch':>6}{'median':>10}{'p10':>9}{'p90':>9}{'minus noop':>12}{'per layer us':>14}{'vs current':>12}{'bytes ok':>10}{'compile s':>11}"
    print(hdr)
    print("-" * len(hdr))
    base = {(r["blocks"], r["batch"]): r["median_ms"] for r in results if r["variant"] == "noop"}
    cur = {(r["blocks"], r["batch"]): r["median_ms"] for r in results if r["variant"] == "fp8_current"}
    for r in results:
        key = (r["blocks"], r["batch"])
        net = r["median_ms"] - base[key] if key in base else float("nan")
        vs = f"{(r['median_ms'] - cur[key]) / cur[key] * 100:+.1f}%" if key in cur and r["variant"].startswith("fp8") else "-"
        ok = {True: "yes", False: "NO"}.get(r.get("bytes_equal_to_fp8_current"), "-")
        print(f"{r['variant']:<18}{r['blocks']:>7}{r['batch']:>6}{r['median_ms']:>10.3f}{r['p10_ms']:>9.3f}{r['p90_ms']:>9.3f}"
              f"{net:>12.3f}{r['per_layer_us']:>14.1f}{vs:>12}{ok:>10}{r['compile_s']:>11.1f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cpu", action="store_true", help="dry run on CPU (eager); numbers are not device numbers")
    p.add_argument("--cpu-compile", action="store_true", help="with --cpu: trace under dynamo fullgraph (aot_eager)")
    p.add_argument("--blocks", type=int, nargs="+", default=[1024, 7200], help="cache size N in blocks")
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--layers", type=int, default=16, help="global layers written in one graph")
    p.add_argument("--iters", type=int, default=200, help="timed iterations")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--pool", type=int, default=8, help="distinct slot mappings cycled through")
    p.add_argument("--cache", choices=["plain_fp8", "u8"], default="plain_fp8")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--json", default=None, help="write the results here")
    args = p.parse_args(argv)

    os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1" if args.cpu else "0")
    M = _load_ergo()
    if args.cpu:
        device, backend = torch.device("cpu"), ("aot_eager" if args.cpu_compile else None)
        measured_on = "CPU, DRY RUN (eager, not a device measurement)" + (" with dynamo aot_eager" if args.cpu_compile else "")
    else:
        from vllm_neuron import envs

        device = torch.device("neuron:0")
        backend = envs.get_compile_backend_name()
        measured_on = "one NeuronCore (neuron:0), backend " + backend
    names = [n for n in args.variants if n != "noop"]
    names = (["noop"] if "noop" in args.variants else []) + names
    results = []
    for n_blocks in args.blocks:
        for batch in args.batch:
            ref = fp8_reference_bytes(M, n_blocks, batch, args, device)
            for name in names:
                r = run_variant(M, name, VARIANTS[name], n_blocks, batch, args, device, backend, ref)
                results.append(r)
                print(f"done {name} N={n_blocks} B={batch}: median {r['median_ms']:.3f} ms", file=sys.stderr, flush=True)
    print_table(results, measured_on)
    if args.json:
        meta = {
            "measured_on": measured_on,
            "device_numbers": not args.cpu,
            "torch": torch.__version__,
            "args": {k: v for k, v in vars(args).items() if k != "json"},
            "note": "wall time per graph launch incl. host overhead and sync; subtract the noop row",
            "device_numbers_status": "to be measured" if args.cpu else "measured",
        }
        with open(args.json, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=1)
        print(f"wrote {args.json}")
    return results


if __name__ == "__main__":
    main()
