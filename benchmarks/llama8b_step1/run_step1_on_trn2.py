#!/usr/bin/env python3
"""End-to-end Trn2 orchestrator for Llama-3.1-8B Step 1 (Phase 1A gate + Phase 1B serving)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

EXPECTED_STOCK_COMMIT = "e16d424681c7ac6afa2d834b2255cbb12309ecaa"
EXPECTED_NKI_OLD_COMMIT = "726c50120dbf03eed3202e541501d851b2ebd156"
EXPECTED_MODEL_REPO = "unsloth/Llama-3.1-8B-Instruct"
EXPECTED_MODEL_REV = "4699cc75b550f9c6f3173fb80f4703b62d946aa5"

BOUNDARY_PROMPT_LENGTHS = [
    1,
    31,
    32,
    33,
    128,
    512,
    1024,
    2048,
    2049,
    4096,
    4097,
    8190,
    8192,
    8193,
    12288,
    12289,
]

NATURAL_PROMPTS = [
    f"Write a short factual paragraph about topic number {i}: {topic}"
    for i, topic in enumerate(
        [
            "the water cycle",
            "binary search",
            "the French Revolution",
            "photosynthesis",
            "TCP handshakes",
            "black holes",
            "compound interest",
            "the Pythagorean theorem",
            "volcanoes",
            "public-key cryptography",
            "the immune system",
            "supply and demand",
            "plate tectonics",
            "neural networks",
            "the printing press",
            "ocean tides",
            "DNA replication",
            "the speed of light",
            "hash tables",
            "the Roman Empire",
        ]
    )
]


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _uptime_seconds() -> float:
    return float(Path("/proc/uptime").read_text().split()[0])


def _clean_neuron_env(
    *,
    python_path_entries: list[Path],
    cache_dir: Path,
    cores: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("COVEX_")
        and k
        not in (
            "NKILIB_FORCE_BUNDLED_LIBRARY",
            "NEURON_LIBTORCH_REMOTE_CACHE",
            "PYTHONPATH",
            "NEURON_VISIBLE_DEVICES",
            "NEURON_RT_VISIBLE_CORES",
        )
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
            "NEURON_SKIP_EFA_AFFINITY": "1",
            "VLLM_NEURON_COMPILATION_TIMEOUT": "3600",
            "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1200",
            "NEURON_LIBTORCH_CACHE_ROOT": str(cache_dir),
            "VLLM_CACHE_ROOT": str(cache_dir / "vllm"),
            "TORCH_NEURONX_NEFF_CACHE_DIR": str(cache_dir / "neff"),
            "PYTHONPATH": os.pathsep.join(str(p.resolve()) for p in python_path_entries),
        }
    )
    if cores is not None:
        env["NEURON_VISIBLE_DEVICES"] = cores
    if extra_env:
        env.update(extra_env)
    return env


def verify_provenance(
    *,
    out_dir: Path,
    step1_dir: Path,
    stock_py: Path,
    covex_py: Path,
    stock_repo: Path,
    covex_repo: Path,
    nki_old: Path,
    nki_fixed: Path,
    manifest_path: Path | None,
) -> dict[str, Any]:
    """Verify commits, file hashes, vllm_neuron/nkilib import paths, and the add-1 kernel fix."""
    stock_head = _git_head(stock_repo)
    covex_head = _git_head(covex_repo)
    nki_old_head = _git_head(nki_old)
    nki_fixed_head = _git_head(nki_fixed)

    if stock_head != EXPECTED_STOCK_COMMIT:
        raise RuntimeError(f"Expected stock vllm-neuron {EXPECTED_STOCK_COMMIT}, got {stock_head}")
    if nki_old_head != EXPECTED_NKI_OLD_COMMIT:
        raise RuntimeError(f"Expected old nki-library {EXPECTED_NKI_OLD_COMMIT}, got {nki_old_head}")

    step1_hashes = {
        p.name: _sha256(p)
        for p in sorted(step1_dir.iterdir())
        if p.is_file() and p.suffix in (".py", ".md")
    }
    if manifest_path and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        expected_hashes = manifest.get("step1_file_sha256", {})
        for fname, digest in expected_hashes.items():
            if step1_hashes.get(fname) != digest:
                raise RuntimeError(
                    f"step1 file hash mismatch for {fname}: got {step1_hashes.get(fname)}, expected {digest}"
                )
        if manifest.get("covex_commit") and manifest["covex_commit"] != covex_head:
            raise RuntimeError(f"covex-repo HEAD {covex_head} != manifest {manifest['covex_commit']}")
        if manifest.get("nki_fixed_commit") and manifest["nki_fixed_commit"] != nki_fixed_head:
            raise RuntimeError(f"nki-fixed HEAD {nki_fixed_head} != manifest {manifest['nki_fixed_commit']}")

    def _probe_arm(
        label: str,
        py_bin: Path,
        vllm_repo: Path,
        nki_repo: Path,
        expect_add1: bool,
        fa_tile_env: str | None = None,
    ) -> dict[str, Any]:
        env = _clean_neuron_env(
            python_path_entries=[nki_repo / "src" / "nkilib_src", nki_repo / "src", vllm_repo],
            cache_dir=Path(f"/tmp/cache_step1/probe_{label}"),
            extra_env=(
                {"COVEX_NKILIB_FA_TILE_SIZE": fa_tile_env} if fa_tile_env is not None else None
            ),
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import json, pathlib, sys; "
            "import vllm_neuron, nkilib; "
            "from nkilib.core.attention import attention_tkg, attention_tkg_utils; "
            "src = pathlib.Path(attention_tkg.__file__).read_text(); "
            "idx = src.find('if atp.interleaved_fa_tiles:'); "
            "snip = src[idx:idx+450] if idx != -1 else ''; "
            "has_add1 = ('op0=nl.add, operand0=1' in snip and 'op0=nl.right_shift, operand0=1' in snip); "
            "print(json.dumps({"
            "'vllm_neuron': str(pathlib.Path(vllm_neuron.__file__).resolve()), "
            "'nkilib': str(pathlib.Path(nkilib.__file__).resolve()), "
            "'attention_tkg': str(pathlib.Path(attention_tkg.__file__).resolve()), "
            "'fa_tile_size': int(attention_tkg_utils._FA_TILE_SIZE), "
            "'has_add1': bool(has_add1)"
            "}))"
        )
        proc = subprocess.run(
            [str(py_bin), "-B", "-c", code],
            env=env,
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        if not info["vllm_neuron"].startswith(str(vllm_repo.resolve())):
            raise RuntimeError(f"{label}: wrong vllm_neuron import {info['vllm_neuron']} vs {vllm_repo}")
        if not info["nkilib"].startswith(str((nki_repo / "src" / "nkilib_src").resolve())):
            raise RuntimeError(f"{label}: wrong nkilib import {info['nkilib']} vs {nki_repo}")
        if info["has_add1"] is not expect_add1:
            raise RuntimeError(f"{label}: expected has_add1={expect_add1}, got {info['has_add1']}")
        if fa_tile_env is not None and info["fa_tile_size"] != int(fa_tile_env):
            raise RuntimeError(f"{label}: expected _FA_TILE_SIZE={fa_tile_env}, got {info['fa_tile_size']}")
        return info

    prov = {
        "commits": {
            "stock_vllm_neuron": stock_head,
            "covex_neuron": covex_head,
            "nki_old": nki_old_head,
            "nki_fixed": nki_fixed_head,
        },
        "step1_file_sha256": step1_hashes,
        "arms": {
            "stock": _probe_arm("stock", stock_py, stock_repo, nki_old, expect_add1=False),
            "covex_fixed_2048": _probe_arm(
                "covex_fixed_2048", covex_py, covex_repo, nki_fixed, expect_add1=True, fa_tile_env="2048"
            ),
            "covex_vs_nki_old_check": _probe_arm(
                "covex_vs_nki_old_check", covex_py, covex_repo, nki_old, expect_add1=False
            ),
        },
    }
    _write_json(out_dir / "provenance.json", prov)
    print(f"[provenance] verified commits stock={stock_head[:7]} covex={covex_head[:7]} "
          f"nki_old={nki_old_head[:7]} nki_fixed={nki_fixed_head[:7]}", flush=True)
    return prov


def run_boundary_proof(
    *,
    out_dir: Path,
    covex_py: Path,
    covex_repo: Path,
    nki_old: Path,
    nki_fixed: Path,
) -> dict[str, Any]:
    """Run on-device Trn2 boundary proof: fail on old 726c501 (--compare-old) and pass on fixed."""
    test_script = nki_fixed / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    log_dir = out_dir / "boundary_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def _run_case(
        name: str,
        nki_repo: Path,
        tile: str,
        s_ctx: int,
        batch: int,
        compare_old: bool,
        core_idx: int,
        smoke_only: bool = False,
    ) -> dict[str, Any]:
        cache = Path(f"/tmp/cache_step1/boundary_{name}")
        extra = {
            "NEURON_RT_VISIBLE_CORES": str(core_idx),
            "NEURON_RT_NUM_CORES": "1",
            "NEURON_LOGICAL_NC_CONFIG": "2",
            "NEURON_RT_ROOT_COMM_ID": f"127.0.0.1:{61500 + core_idx}",
            "COVEX_NKILIB_FA_TILE_SIZE": tile,
        }
        env = _clean_neuron_env(
            python_path_entries=[nki_repo / "src" / "nkilib_src", nki_repo / "src", covex_repo],
            cache_dir=cache,
            extra_env=extra,
        )
        if smoke_only:
            cmd = [str(covex_py), str(test_script), "--smoke-inputs-only"]
        else:
            cmd = [str(covex_py), str(test_script), "--s-ctx", str(s_ctx), "--batch", str(batch)]
            if compare_old:
                cmd.append("--compare-old")
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, cwd="/tmp", capture_output=True, text=True, timeout=600)
        dt = round(time.monotonic() - t0, 2)
        combined = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
        log_path = log_dir / f"{name}.log"
        log_path.write_text(combined)
        print(f"[boundary] {name} (core={core_idx}): rc={proc.returncode} ({dt}s)", flush=True)
        return {
            "name": name,
            "tile": int(tile),
            "s_ctx": s_ctx,
            "batch": batch,
            "compare_old": compare_old,
            "smoke_only": smoke_only,
            "core": core_idx,
            "returncode": proc.returncode,
            "elapsed_s": dt,
            "passed": proc.returncode == 0,
            "log_path": str(log_path),
            "log_tail": "\n".join(combined.splitlines()[-40:]),
        }

    def _run_stage(stage_name: str, specs: list[tuple[str, Path, str, int, int, bool, int, bool]]) -> list[dict[str, Any]]:
        if len(specs) == 1:
            stage_results = [_run_case(*specs[0])]
        else:
            with ThreadPoolExecutor(max_workers=len(specs)) as pool:
                futs = [pool.submit(_run_case, *spec) for spec in specs]
                stage_results = [f.result() for f in futs]
        failures = [r for r in stage_results if not r["passed"]]
        if failures:
            details = "; ".join(f"{r['name']} rc={r['returncode']} ({r['log_path']})" for r in failures)
            first_tail = failures[0]["log_tail"]
            raise RuntimeError(f"Boundary stage {stage_name} failed: {details}\n{first_tail}")
        for r in stage_results:
            r.pop("log_tail", None)
        return stage_results

    results: list[dict[str, Any]] = []
    # Stage 0: fast H2D/device input-transfer smoke check before parallel compiles.
    results.extend(_run_stage("stage0_smoke", [("smoke_inputs_only", nki_fixed, "8192", 32768, 8, False, 0, True)]))
    # Stage A: fail-fast negative control vs baseline 8192 fixed proof in parallel.
    results.extend(
        _run_stage(
            "stageA_control",
            [
                ("old_726c501_t8192_32k_b8_compare_old", nki_old, "8192", 32768, 8, True, 0, False),
                ("fixed_t8192_32k_b8", nki_fixed, "8192", 32768, 8, False, 1, False),
            ],
        )
    )
    # Stage B: remaining 5 fixed tile/context/batch cases in parallel on cores 2..6.
    results.extend(
        _run_stage(
            "stageB_matrix",
            [
                ("fixed_t2048_16k_b8", nki_fixed, "2048", 16384, 8, False, 2, False),
                ("fixed_t2048_16k_b32", nki_fixed, "2048", 16384, 32, False, 3, False),
                ("fixed_t2048_32k_b8", nki_fixed, "2048", 32768, 8, False, 4, False),
                ("fixed_t4096_16k_b8", nki_fixed, "4096", 16384, 8, False, 5, False),
                ("fixed_t4096_16k_b32", nki_fixed, "4096", 16384, 32, False, 6, False),
            ],
        )
    )
    return {"all_passed": True, "cases": results}


class ServerHandle:
    def __init__(self, name: str, proc: subprocess.Popen, port: int, cwd: Path, log_path: Path):
        self.name = name
        self.proc = proc
        self.port = port
        self.cwd = cwd
        self.log_path = log_path

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            self.proc.wait()


def _http_post_json(url: str, payload: dict[str, Any] | None, timeout: int = 120) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _wait_ready(handle: ServerHandle, deadline_s: int = 1800) -> None:
    until = time.monotonic() + deadline_s
    while handle.proc.poll() is None and time.monotonic() < until:
        try:
            with urllib.request.urlopen(f"{handle.url()}/health", timeout=2) as resp:
                if resp.status == 200:
                    break
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(2)
    if handle.proc.poll() is not None or time.monotonic() >= until:
        tail = handle.log_path.read_text(errors="replace")[-2000:] if handle.log_path.is_file() else ""
        raise RuntimeError(f"Server {handle.name} failed readiness:\n{tail}")
    smoke = _http_post_json(
        f"{handle.url()}/v1/completions",
        {"model": "m", "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0.0},
        timeout=max(10, int(until - time.monotonic())),
    )
    if not smoke.get("choices") or not smoke["choices"][0].get("text"):
        raise RuntimeError(f"Server {handle.name} smoke completion returned empty response: {smoke}")
    print(f"[server] {handle.name} ready on port {handle.port}", flush=True)


def _start_server(
    *,
    name: str,
    py_bin: Path,
    vllm_repo: Path,
    nki_repo: Path,
    model_dir: Path,
    cwd: Path,
    port: int,
    cores: str,
    cpus: str,
    max_num_seqs: int,
    num_seqs_buckets: list[int],
    extra_env: dict[str, str] | None = None,
    profile: bool = False,
) -> ServerHandle:
    cwd.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(f"/tmp/cache_step1/{name}")
    env = _clean_neuron_env(
        python_path_entries=[nki_repo / "src" / "nkilib_src", nki_repo / "src", vllm_repo],
        cache_dir=cache_dir,
        cores=cores,
        extra_env=extra_env,
    )
    neuron_cfg: dict[str, Any] = {
        "num_batched_tokens_buckets": [1024, 8192],
        "num_seqs_buckets": num_seqs_buckets,
        "on_device_sampling_config": {"all_greedy": True},
    }
    cmd = [
        "taskset",
        "-c",
        cpus,
        str(py_bin),
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(model_dir),
        "--served-model-name",
        "m",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "8",
        "--max-model-len",
        "16384",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        str(max_num_seqs),
        "--no-enable-prefix-caching",
        "--port",
        str(port),
    ]
    if profile:
        prof_dir = cwd / "profiles" / name
        prof_dir.mkdir(parents=True, exist_ok=True)
        neuron_cfg["neuron_profiler"] = {
            "activities": ["system_profile", "device_profile"],
            "neuron_cores": list(range(8)),
            "output_dir": str(prof_dir),
        }
        cmd.extend(["--profiler-config", json.dumps({"profiler": "cuda"})])
    cmd.extend(["--additional-config", json.dumps({"neuron_config": neuron_cfg})])

    log_path = cwd / f"{name}.server.log"
    run_tmp = cwd / "workdir"
    run_tmp.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=str(run_tmp),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()
    return ServerHandle(name=name, proc=proc, port=port, cwd=cwd, log_path=log_path)


@contextmanager
def _managed_servers(specs: list[dict[str, Any]], ready_timeout: int = 1800):
    handles: list[ServerHandle] = []
    try:
        for spec in specs:
            handles.append(_start_server(**spec))
        with ThreadPoolExecutor(max_workers=len(handles)) as pool:
            futs = [pool.submit(_wait_ready, h, ready_timeout) for h in handles]
            for f in futs:
                f.result()
        yield {h.name: h for h in handles}
    finally:
        for h in handles:
            h.stop()


def _preserve_neffs(cache_dir: Path, dest: Path) -> dict[str, Path]:
    dest.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for src in sorted(cache_dir.rglob("*.neff")):
        if not src.stat().st_size:
            continue
        rel = src.relative_to(cache_dir)
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        saved[str(rel)] = dst
    return saved


def _export_stock_profiles(handle: ServerHandle, step1_dir: Path) -> dict[str, Any]:
    prof_root = handle.cwd / "profiles" / handle.name
    log_txt = handle.log_path.read_text(errors="replace")
    pairs = set(re.findall(r"\(Worker_TP(\d+) pid=(\d+)\)", log_txt))
    pids = {int(r): int(p) for r, p in pairs}
    if set(pids) != set(range(8)):
        raise RuntimeError(f"Expected TP0..TP7 PIDs in {handle.log_path}, found {sorted(pids)}")

    backups = _preserve_neffs(Path(f"/tmp/cache_step1/{handle.name}"), handle.cwd / "saved-neffs")
    if not backups:
        backups = {str(p.name): p for p in prof_root.rglob("*.neff") if p.stat().st_size}

    extra_neffs = [
        p
        for p in prof_root.rglob("*.neff")
        if p.stat().st_size and "_pid_" not in str(p) and "processed" not in p.relative_to(prof_root).parts
    ]
    processed = prof_root / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    for rank, pid in sorted(pids.items()):
        raw_dirs = [p for p in prof_root.glob(f"*_pid_{pid}") if p.is_dir()]
        if len(raw_dirs) != 1:
            raise RuntimeError(f"Missing unique raw trace dir for TP{rank} pid={pid}: {raw_dirs}")
        raw = raw_dirs[0]
        stage = processed / f"_stage_rank{rank}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        for src in raw.rglob("*"):
            if src.is_file():
                dst = stage / src.relative_to(prof_root)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst) if dst.parent.stat().st_dev == src.stat().st_dev else shutil.copy2(src, dst)
        for src in extra_neffs:
            dst = stage / src.relative_to(prof_root)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        for rel, src in backups.items():
            dst = stage / "neffs" / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        if rank == 0:
            out_pq = processed / "rank-0"
            subprocess.run(
                ["neuron-explorer", "view", "-d", str(stage), "--output-format", "parquet", "--output-file", str(out_pq)],
                check=True,
                capture_output=True,
                text=True,
            )
        out_sum = processed / f"summary-rank-{rank}"
        subprocess.run(
            [
                "neuron-explorer",
                "view",
                "-d",
                str(stage),
                "--output-format",
                "summary-json",
                "--output-file",
                str(out_sum),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        shutil.rmtree(stage, ignore_errors=True)

    rank0_dir = processed / "rank-0"
    exec_files = list(rank0_dir.rglob("ExecutionInfo.parquet"))
    if not exec_files:
        raise RuntimeError(f"Missing ExecutionInfo.parquet under {rank0_dir}")
    session_dir = exec_files[0].parent
    analysis_out = handle.cwd / "analysis_rank0.json"
    subprocess.run(
        [sys.executable, str(step1_dir / "analyze_profile.py"), str(session_dir), "--out", str(analysis_out)],
        check=True,
    )
    return json.loads(analysis_out.read_text())


def client_subprocess_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean client env with Neuron visibility vars stripped and backend autoload disabled."""
    src = os.environ if base_env is None else base_env
    env = {k: v for k, v in src.items() if k not in ("NEURON_VISIBLE_DEVICES", "NEURON_RT_VISIBLE_CORES")}
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    return env


def run_stock_profile_phase(
    *,
    out_dir: Path,
    step1_dir: Path,
    stock_py: Path,
    stock_repo: Path,
    nki_old: Path,
    model_dir: Path,
    client_py: Path | None = None,
) -> dict[str, Any]:
    spec = {
        "name": "stock_profile",
        "py_bin": stock_py,
        "vllm_repo": stock_repo,
        "nki_repo": nki_old,
        "model_dir": model_dir,
        "cwd": out_dir / "stock_profile",
        "port": 8005,
        "cores": "0-7",
        "cpus": "0-23",
        "max_num_seqs": 8,
        "num_seqs_buckets": [1, 2, 4, 8],
        "profile": True,
    }
    bench_py = client_py or stock_py
    with _managed_servers([spec]) as servers:
        h = servers["stock_profile"]
        _preserve_neffs(Path(f"/tmp/cache_step1/{h.name}"), h.cwd / "saved-neffs")
        _http_post_json(f"{h.url()}/start_profile", None, timeout=60)
        prof_env = client_subprocess_env()
        subprocess.run(
            [
                "taskset",
                "-c",
                "24-35",
                str(bench_py),
                "-m",
                "vllm.entrypoints.cli.main",
                "bench",
                "serve",
                "--backend",
                "vllm",
                "--base-url",
                h.url(),
                "--model",
                "m",
                "--tokenizer",
                str(model_dir),
                "--dataset-name",
                "random",
                "--random-input-len",
                "1024",
                "--random-range-ratio",
                "0",
                "--random-output-len",
                "48",
                "--ignore-eos",
                "--max-concurrency",
                "8",
                "--num-prompts",
                "8",
                "--seed",
                "1",
                "--temperature",
                "0",
            ],
            cwd=str(h.cwd),
            env=prof_env,
            check=True,
        )
        _http_post_json(f"{h.url()}/stop_profile", None, timeout=300)
    analysis = _export_stock_profiles(h, step1_dir)
    print(
        f"[profile] captured stock rank0 unique_neffs={analysis.get('unique_neffs')} "
        f"total_exec={analysis.get('total_executions')}",
        flush=True,
    )
    return analysis


def _boundary_prompts() -> list[list[int]]:
    rng = random.Random(0)
    return [[rng.randrange(1000, 20000) for _ in range(n)] for n in BOUNDARY_PROMPT_LENGTHS]


def _check_live_tier1_parity(
    eval_mod,
    stock_handle: ServerHandle,
    cand_handle: ServerHandle,
    out_file: Path,
    *,
    include_natural: bool = False,
) -> dict[str, Any]:
    prompts_b = _boundary_prompts()
    s_resps = []
    c_resps = []
    for p in prompts_b:
        payload = {"model": "m", "prompt": p, "max_tokens": 32, "temperature": 0.0, "ignore_eos": True, "logprobs": 5}
        s_resps.append(_http_post_json(f"{stock_handle.url()}/v1/completions", payload))
        c_resps.append(_http_post_json(f"{cand_handle.url()}/v1/completions", payload))
    verdict_b = eval_mod.evaluate_live_completions(s_resps, c_resps)
    report: dict[str, Any] = {"boundary_16": verdict_b}

    if include_natural:
        s_nat = []
        c_nat = []
        for p in NATURAL_PROMPTS:
            payload = {"model": "m", "prompt": p, "max_tokens": 64, "temperature": 0.0, "logprobs": 5}
            s_nat.append(_http_post_json(f"{stock_handle.url()}/v1/completions", payload))
            c_nat.append(_http_post_json(f"{cand_handle.url()}/v1/completions", payload))
        report["natural_20"] = eval_mod.evaluate_live_completions(s_nat, c_nat)

    _write_json(out_file, report)
    return report


def _bench_windows(
    *,
    handle: ServerHandle,
    py_bin: Path,
    model_dir: Path,
    client_cpus: str,
    concurrency: int,
    windows: int = 3,
) -> dict[str, Any]:
    num_prompts = 8 if concurrency == 1 else 4 * concurrency
    out_files = []
    for w in ("warm", *range(1, windows + 1)):
        fname = f"c{concurrency}-w{w}.json"
        dest = handle.cwd / fname
        cmd = [
            "taskset",
            "-c",
            client_cpus,
            str(py_bin),
            "-m",
            "vllm.entrypoints.cli.main",
            "bench",
            "serve",
            "--backend",
            "vllm",
            "--base-url",
            handle.url(),
            "--model",
            "m",
            "--tokenizer",
            str(model_dir),
            "--dataset-name",
            "random",
            "--random-input-len",
            "1024",
            "--random-range-ratio",
            "0",
            "--random-output-len",
            "256",
            "--ignore-eos",
            "--max-concurrency",
            str(concurrency),
            "--num-prompts",
            str(num_prompts),
            "--seed",
            "1",
            "--temperature",
            "0",
            "--save-result",
            "--save-detailed",
            "--result-dir",
            str(handle.cwd),
            "--result-filename",
            fname,
            "--extra-body",
            '{"skip_special_tokens":false}',
        ]
        bench_env = client_subprocess_env()
        subprocess.run(cmd, cwd=str(handle.cwd), env=bench_env, check=True, timeout=600)
        if w != "warm":
            out_files.append(json.loads(dest.read_text()))

    return summarize_bench_windows(out_files, concurrency)


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a non-empty list of floats."""
    if not values:
        raise ValueError("Cannot compute percentile of empty sequence")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_bench_windows(out_files: list[dict[str, Any]], concurrency: int) -> dict[str, Any]:
    """Summarize timed vllm bench serve JSON outputs without assuming nonexistent p90_* keys."""
    if not out_files:
        raise ValueError("out_files must be non-empty")
    throughputs = [float(x["output_throughput"]) for x in out_files]

    raw_ttfts_ms = [float(v) * 1000.0 for x in out_files for v in (x.get("ttfts") or [])]
    if raw_ttfts_ms:
        p50_ttft = _percentile(raw_ttfts_ms, 50)
        p90_ttft = _percentile(raw_ttfts_ms, 90)
        p99_ttft = _percentile(raw_ttfts_ms, 99)
    else:
        p50_ttft = statistics.median(float(x["median_ttft_ms"]) for x in out_files)
        p90_ttft = statistics.median(
            float(x.get("p90_ttft_ms", x.get("p99_ttft_ms", x["median_ttft_ms"]))) for x in out_files
        )
        p99_ttft = statistics.median(float(x.get("p99_ttft_ms", x["median_ttft_ms"])) for x in out_files)

    raw_tpots_ms = [
        (sum(float(t) for t in req_itls) / len(req_itls)) * 1000.0
        for x in out_files
        for req_itls in (x.get("itls") or [])
        if req_itls
    ]
    if raw_tpots_ms:
        p50_tpot = _percentile(raw_tpots_ms, 50)
        p90_tpot = _percentile(raw_tpots_ms, 90)
        p99_tpot = _percentile(raw_tpots_ms, 99)
    else:
        p50_tpot = statistics.median(float(x["median_tpot_ms"]) for x in out_files)
        p90_tpot = statistics.median(
            float(x.get("p90_tpot_ms", x.get("p99_tpot_ms", x["median_tpot_ms"]))) for x in out_files
        )
        p99_tpot = statistics.median(float(x.get("p99_tpot_ms", x["median_tpot_ms"])) for x in out_files)

    raw_itls_ms = [float(t) * 1000.0 for x in out_files for req_itls in (x.get("itls") or []) for t in req_itls]
    if raw_itls_ms:
        median_itl: float | None = _percentile(raw_itls_ms, 50)
    elif all("median_itl_ms" in x for x in out_files):
        median_itl = statistics.median(float(x["median_itl_ms"]) for x in out_files)
    else:
        median_itl = None

    summary: dict[str, Any] = {
        "concurrency": concurrency,
        "window_output_tok_s": throughputs,
        "median_output_tok_s": round(statistics.median(throughputs), 2),
        "p50_ttft_ms": round(p50_ttft, 2),
        "p90_ttft_ms": round(p90_ttft, 2),
        "p99_ttft_ms": round(p99_ttft, 2),
        "p50_tpot_ms": round(p50_tpot, 2),
        "p90_tpot_ms": round(p90_tpot, 2),
        "p99_tpot_ms": round(p99_tpot, 2),
    }
    if median_itl is not None:
        summary["median_itl_ms"] = round(median_itl, 2)
    return summary


def _load_eval_module(step1_dir: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_accuracy_contract", step1_dir / "eval_accuracy_contract.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _arm_spec(
    *,
    name: str,
    py_bin: Path,
    vllm_repo: Path,
    nki_repo: Path,
    model_dir: Path,
    out_dir: Path,
    port: int,
    cores: str,
    cpus: str,
    max_num_seqs: int,
    num_seqs_buckets: list[int],
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "py_bin": py_bin,
        "vllm_repo": vllm_repo,
        "nki_repo": nki_repo,
        "model_dir": model_dir,
        "cwd": out_dir / name,
        "port": port,
        "cores": cores,
        "cpus": cpus,
        "max_num_seqs": max_num_seqs,
        "num_seqs_buckets": num_seqs_buckets,
        "extra_env": extra_env,
        "profile": False,
    }


def build_wave2_specs(
    *,
    stock_py: Path,
    stock_repo: Path,
    nki_old: Path,
    covex_py: Path,
    covex_repo: Path,
    nki_fixed: Path,
    model_dir: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Build Wave 2 c32 server specs with increased GMU KV budget cap (0.5) for 32x16K context."""
    kv_cap_env = {"VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION": "0.5"}
    return [
        _arm_spec(
            name="stock-c32",
            py_bin=stock_py,
            vllm_repo=stock_repo,
            nki_repo=nki_old,
            model_dir=model_dir,
            out_dir=out_dir,
            port=8020,
            cores="0-7",
            cpus="0-23",
            max_num_seqs=32,
            num_seqs_buckets=[1, 2, 4, 8, 16, 32],
            extra_env=dict(kv_cap_env),
        ),
        _arm_spec(
            name="dynfa-t2048-c32",
            py_bin=covex_py,
            vllm_repo=covex_repo,
            nki_repo=nki_fixed,
            model_dir=model_dir,
            out_dir=out_dir,
            port=8021,
            cores="8-15",
            cpus="24-47",
            max_num_seqs=32,
            num_seqs_buckets=[1, 2, 4, 8, 16, 32],
            extra_env={**kv_cap_env, "COVEX_DECODE_DYNAMIC_FA": "1", "COVEX_NKILIB_FA_TILE_SIZE": "2048"},
        ),
        _arm_spec(
            name="dynfa-t4096-c32",
            py_bin=covex_py,
            vllm_repo=covex_repo,
            nki_repo=nki_fixed,
            model_dir=model_dir,
            out_dir=out_dir,
            port=8022,
            cores="16-23",
            cpus="48-71",
            max_num_seqs=32,
            num_seqs_buckets=[1, 2, 4, 8, 16, 32],
            extra_env={**kv_cap_env, "COVEX_DECODE_DYNAMIC_FA": "1", "COVEX_NKILIB_FA_TILE_SIZE": "4096"},
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step1-dir", type=Path, required=True)
    parser.add_argument("--stock-py", type=Path, required=True)
    parser.add_argument("--covex-py", type=Path, required=True)
    parser.add_argument("--stock-repo", type=Path, required=True)
    parser.add_argument("--covex-repo", type=Path, required=True)
    parser.add_argument("--nki-old", type=Path, required=True)
    parser.add_argument("--nki-fixed", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--soft-deadline-uptime-s", type=float, default=3000.0)
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_mod = _load_eval_module(args.step1_dir)

    prov = verify_provenance(
        out_dir=out_dir,
        step1_dir=args.step1_dir,
        stock_py=args.stock_py,
        covex_py=args.covex_py,
        stock_repo=args.stock_repo,
        covex_repo=args.covex_repo,
        nki_old=args.nki_old,
        nki_fixed=args.nki_fixed,
        manifest_path=args.manifest,
    )

    # Phase 1A.1 + 1A.2: Boundary Proof + Stock Profile
    boundary = run_boundary_proof(
        out_dir=out_dir,
        covex_py=args.covex_py,
        covex_repo=args.covex_repo,
        nki_old=args.nki_old,
        nki_fixed=args.nki_fixed,
    )
    profile = run_stock_profile_phase(
        out_dir=out_dir,
        step1_dir=args.step1_dir,
        stock_py=args.stock_py,
        stock_repo=args.stock_repo,
        nki_old=args.nki_old,
        model_dir=args.model_dir,
        client_py=args.covex_py,
    )
    if not profile.get("graphs"):
        raise RuntimeError("Stock profile produced no NEFF graphs")

    phase1a: dict[str, Any] = {
        "provenance_verified": True,
        "boundary": boundary,
        "stock_profile_summary": {
            "unique_neffs": profile.get("unique_neffs"),
            "total_executions": profile.get("total_executions"),
            "graphs": profile.get("graphs"),
        },
        "flags_off_parity": None,
        "gate_passed": False,
    }
    _write_json(out_dir / "phase1a_gate.json", phase1a)

    # Phase 1A.3 + Phase 1B Wave 1 (`--max-num-seqs 8`):
    # Start stock-c8 (`0-7`) + covex-flagsoff-c8 (`8-15`) first to gate flags-off parity,
    # then stop covex-flagsoff-c8 and launch the 3 Wave 1 candidates alongside warm stock-c8.
    stock_c8_spec = _arm_spec(
        name="stock-c8",
        py_bin=args.stock_py,
        vllm_repo=args.stock_repo,
        nki_repo=args.nki_old,
        model_dir=args.model_dir,
        out_dir=out_dir,
        port=8010,
        cores="0-7",
        cpus="0-23",
        max_num_seqs=8,
        num_seqs_buckets=[1, 2, 4, 8],
    )
    flagsoff_spec = _arm_spec(
        name="covex-flagsoff-c8",
        py_bin=args.covex_py,
        vllm_repo=args.covex_repo,
        nki_repo=args.nki_fixed,
        model_dir=args.model_dir,
        out_dir=out_dir,
        port=8011,
        cores="8-15",
        cpus="24-47",
        max_num_seqs=8,
        num_seqs_buckets=[1, 2, 4, 8],
        extra_env={"COVEX_DECODE_DYNAMIC_FA": "0", "COVEX_LLAMA_FUSE_POST_ATTN_NORM": "0"},
    )

    wave1_results: dict[str, Any] = {}
    stock_h = _start_server(**stock_c8_spec)
    flagsoff_h: ServerHandle | None = None
    try:
        try:
            flagsoff_h = _start_server(**flagsoff_spec)
            with ThreadPoolExecutor(max_workers=2) as pool:
                s_fut = pool.submit(_wait_ready, stock_h, 1800)
                f_fut = pool.submit(_wait_ready, flagsoff_h, 1800)
                s_fut.result()
                f_fut.result()
            fo_report = _check_live_tier1_parity(
                eval_mod, stock_h, flagsoff_h, out_dir / "flags_off_parity.json"
            )
            phase1a["flags_off_parity"] = fo_report
            if fo_report["boundary_16"]["verdict"] != "TIER1_EXACT_PASS":
                _write_json(out_dir / "phase1a_gate.json", phase1a)
                raise RuntimeError(f"Flags-off parity failed: {fo_report}")
        finally:
            if flagsoff_h is not None:
                flagsoff_h.stop()
        phase1a["gate_passed"] = True
        _write_json(out_dir / "phase1a_gate.json", phase1a)
        print("[phase1a] ALL GATES PASSED — entering Phase 1B Wave 1", flush=True)

        wave1_cands = [
            _arm_spec(
                name="dynfa-t2048-c8",
                py_bin=args.covex_py,
                vllm_repo=args.covex_repo,
                nki_repo=args.nki_fixed,
                model_dir=args.model_dir,
                out_dir=out_dir,
                port=8011,
                cores="8-15",
                cpus="24-47",
                max_num_seqs=8,
                num_seqs_buckets=[1, 2, 4, 8],
                extra_env={"COVEX_DECODE_DYNAMIC_FA": "1", "COVEX_NKILIB_FA_TILE_SIZE": "2048"},
            ),
            _arm_spec(
                name="dynfa-t4096-c8",
                py_bin=args.covex_py,
                vllm_repo=args.covex_repo,
                nki_repo=args.nki_fixed,
                model_dir=args.model_dir,
                out_dir=out_dir,
                port=8012,
                cores="16-23",
                cpus="48-71",
                max_num_seqs=8,
                num_seqs_buckets=[1, 2, 4, 8],
                extra_env={"COVEX_DECODE_DYNAMIC_FA": "1", "COVEX_NKILIB_FA_TILE_SIZE": "4096"},
            ),
            _arm_spec(
                name="normfuse-c8",
                py_bin=args.covex_py,
                vllm_repo=args.covex_repo,
                nki_repo=args.nki_fixed,
                model_dir=args.model_dir,
                out_dir=out_dir,
                port=8013,
                cores="24-31",
                cpus="72-95",
                max_num_seqs=8,
                num_seqs_buckets=[1, 2, 4, 8],
                extra_env={"COVEX_LLAMA_FUSE_POST_ATTN_NORM": "1"},
            ),
        ]
        client_cpu_map = {
            "stock-c8": "96-107",
            "dynfa-t2048-c8": "108-119",
            "dynfa-t4096-c8": "120-131",
            "normfuse-c8": "132-143",
        }
        with _managed_servers(wave1_cands) as c_map:
            all_w1 = {"stock-c8": stock_h, **c_map}
            parity_w1 = {}
            for cname, ch in c_map.items():
                parity_w1[cname] = _check_live_tier1_parity(
                    eval_mod, stock_h, ch, out_dir / f"parity_{cname}.json", include_natural=True
                )
            bench_w1: dict[str, Any] = {name: {} for name in all_w1}
            for conc in (1, 8):
                with ThreadPoolExecutor(max_workers=len(all_w1)) as pool:
                    futs = {
                        name: pool.submit(
                            _bench_windows,
                            handle=h,
                            py_bin=args.covex_py,
                            model_dir=args.model_dir,
                            client_cpus=client_cpu_map[name],
                            concurrency=conc,
                        )
                        for name, h in all_w1.items()
                    }
                    for name, f in futs.items():
                        bench_w1[name][f"c{conc}"] = f.result()
            wave1_results = {"parity": parity_w1, "throughput": bench_w1}
    finally:
        stock_h.stop()

    # Phase 1B Wave 2 (`--max-num-seqs 32`, skip cleanly if < 12 min remain before soft deadline)
    remaining_s = args.soft_deadline_uptime_s - _uptime_seconds()
    wave2_results: dict[str, Any] = {"skipped": False}
    if remaining_s < 720:
        wave2_results = {"skipped": True, "reason": f"Only {remaining_s:.1f}s remaining before soft deadline"}
        print(f"[phase1b] Skipping Wave 2 cleanly ({remaining_s:.1f}s remaining)", flush=True)
    else:
        wave2_specs = build_wave2_specs(
            stock_py=args.stock_py,
            stock_repo=args.stock_repo,
            nki_old=args.nki_old,
            covex_py=args.covex_py,
            covex_repo=args.covex_repo,
            nki_fixed=args.nki_fixed,
            model_dir=args.model_dir,
            out_dir=out_dir,
        )
        w2_client_cpus = {"stock-c32": "96-107", "dynfa-t2048-c32": "108-119", "dynfa-t4096-c32": "120-131"}
        with _managed_servers(wave2_specs) as w2_map:
            stock32 = w2_map["stock-c32"]
            parity_w2 = {}
            for cname in ("dynfa-t2048-c32", "dynfa-t4096-c32"):
                parity_w2[cname] = _check_live_tier1_parity(
                    eval_mod, stock32, w2_map[cname], out_dir / f"parity_{cname}.json"
                )
            bench_w2: dict[str, Any] = {name: {} for name in w2_map}
            for conc in (16, 32):
                if args.soft_deadline_uptime_s - _uptime_seconds() < 300:
                    wave2_results["partial_stop"] = f"Stopped before c{conc} due to soft deadline"
                    break
                with ThreadPoolExecutor(max_workers=len(w2_map)) as pool:
                    futs = {
                        name: pool.submit(
                            _bench_windows,
                            handle=h,
                            py_bin=args.covex_py,
                            model_dir=args.model_dir,
                            client_cpus=w2_client_cpus[name],
                            concurrency=conc,
                        )
                        for name, h in w2_map.items()
                    }
                    for name, f in futs.items():
                        bench_w2[name][f"c{conc}"] = f.result()
            wave2_results = {"skipped": False, "parity": parity_w2, "throughput": bench_w2}

    summary = {
        "model": EXPECTED_MODEL_REPO,
        "checkpoint_revision": EXPECTED_MODEL_REV,
        "provenance": prov["commits"],
        "phase1a": phase1a,
        "wave1": wave1_results,
        "wave2": wave2_results,
    }
    _write_json(out_dir / "step1_summary.json", summary)

    lines = [
        "# Llama-3.1-8B-Instruct Step 1 Results",
        "",
        f"- Stock: `{prov['commits']['stock_vllm_neuron']}`, COVEX: `{prov['commits']['covex_neuron']}`",
        f"- NKI old: `{prov['commits']['nki_old']}`, NKI fixed: `{prov['commits']['nki_fixed']}`",
        f"- Phase 1A gate passed: `{phase1a['gate_passed']}`",
        "",
        "| Wave / Concurrency | Arm | Stock tok/s | Arm tok/s | Ratio | Arm p90 TTFT/TPOT (ms) | Tier 1 Boundary Verdict |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    w1_thr = wave1_results.get("throughput", {})
    w1_par = wave1_results.get("parity", {})
    for conc in ("c1", "c8"):
        st = w1_thr.get("stock-c8", {}).get(conc, {}).get("median_output_tok_s")
        for arm in ("dynfa-t2048-c8", "dynfa-t4096-c8", "normfuse-c8"):
            m = w1_thr.get(arm, {}).get(conc, {})
            val = m.get("median_output_tok_s")
            ratio = round(val / st, 4) if (st and val) else None
            lat = f"{m.get('p90_ttft_ms')}/{m.get('p90_tpot_ms')}" if m else "—"
            ver = w1_par.get(arm, {}).get("boundary_16", {}).get("verdict", "—")
            lines.append(f"| W1 / {conc} | {arm} | {st} | {val} | {ratio} | {lat} | {ver} |")

    if not wave2_results.get("skipped"):
        w2_thr = wave2_results.get("throughput", {})
        w2_par = wave2_results.get("parity", {})
        for conc in ("c16", "c32"):
            st = w2_thr.get("stock-c32", {}).get(conc, {}).get("median_output_tok_s")
            for arm in ("dynfa-t2048-c32", "dynfa-t4096-c32"):
                m = w2_thr.get(arm, {}).get(conc, {})
                val = m.get("median_output_tok_s")
                ratio = round(val / st, 4) if (st and val) else None
                lat = f"{m.get('p90_ttft_ms')}/{m.get('p90_tpot_ms')}" if m else "—"
                ver = w2_par.get(arm, {}).get("boundary_16", {}).get("verdict", "—")
                lines.append(f"| W2 / {conc} | {arm} | {st} | {val} | {ratio} | {lat} | {ver} |")

    (out_dir / "STEP1_REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[done] Wrote {out_dir / 'STEP1_REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
