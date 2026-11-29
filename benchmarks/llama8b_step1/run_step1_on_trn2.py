#!/usr/bin/env python3
"""End-to-end Trn2 orchestrator for Llama-3.1-8B Step 1 (Phase 1A gate + Phase 1B serving)."""

from __future__ import annotations

import argparse
import ast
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
import tarfile
import time
from typing import Any
import urllib.error
import urllib.request

EXPECTED_STOCK_COMMIT = "e16d424681c7ac6afa2d834b2255cbb12309ecaa"
EXPECTED_NKI_OLD_COMMIT = "726c50120dbf03eed3202e541501d851b2ebd156"
EXPECTED_NKI_OLD_RESIZE_COMMIT = "1a26d689cb071f5b15355db7dbbcfd69e296e8a6"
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
    stripped_exact = {
        "NKILIB_FORCE_BUNDLED_LIBRARY",
        "NEURON_LIBTORCH_REMOTE_CACHE",
        "PYTHONPATH",
        "NEURON_VISIBLE_DEVICES",
        "NEURON_RT_VISIBLE_CORES",
        "NKI_DISABLE_TRACE_CACHE",
        "NKI_ENABLE_TRACE_CACHE",
        "NKI_TRACE_CACHE_URL",
        "NKI_TRACE_CACHE_ROOTS",
        "NKI_TRACE_CACHE_VERBOSE",
        "NKI_TRACE_CACHE_DEBUG",
        "TORCH_NEURONX_HLO_CACHE_DIR",
        "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR",
        "TORCH_NEURONX_NEFF_CACHE_DIR",
        "TORCH_NEURONX_DEBUG_DIR",
        "TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS",
        "TORCHINDUCTOR_CACHE_DIR",
        "NEURON_COMPILE_CACHE_URL",
        "TORCH_CACHING_PRECOMPILE",
        "TMPDIR",
        "XDG_CACHE_HOME",
    }
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("COVEX_") and k not in stripped_exact
    }
    for sub in (
        "",
        "vllm",
        "neff",
        "neff_local",
        "hlo",
        "debug_dir",
        "torchinductor",
        "neuron_compile_cache",
        "nki_trace_cache",
        "tmp",
        "xdg_cache",
    ):
        (cache_dir / sub if sub else cache_dir).mkdir(parents=True, exist_ok=True)
    resolved_roots = os.pathsep.join(str(p.resolve()) for p in python_path_entries)
    env.update(
        {
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NEURON_LIBTORCH_COMPILATION_TIMEOUT": "3600",
            "NEURON_SKIP_EFA_AFFINITY": "1",
            "VLLM_NEURON_COMPILATION_TIMEOUT": "3600",
            "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "1200",
            "NEURON_LIBTORCH_CACHE_ROOT": str(cache_dir),
            "VLLM_CACHE_ROOT": str(cache_dir / "vllm"),
            "TORCH_NEURONX_NEFF_CACHE_DIR": str(cache_dir / "neff"),
            "TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR": str(cache_dir / "neff_local"),
            "TORCH_NEURONX_HLO_CACHE_DIR": str(cache_dir / "hlo"),
            "TORCH_NEURONX_DEBUG_DIR": str(cache_dir / "debug_dir"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache_dir / "torchinductor"),
            "NEURON_COMPILE_CACHE_URL": str(cache_dir / "neuron_compile_cache"),
            "NKI_TRACE_CACHE_URL": str(cache_dir / "nki_trace_cache"),
            "NKI_TRACE_CACHE_ROOTS": resolved_roots,
            "NKI_TRACE_CACHE_VERBOSE": "1",
            "NKI_TRACE_CACHE_DEBUG": "1",
            "TORCH_CACHING_PRECOMPILE": "0",
            "TMPDIR": str(cache_dir / "tmp"),
            "XDG_CACHE_HOME": str(cache_dir / "xdg_cache"),
            "PYTHONPATH": resolved_roots,
        }
    )
    if cores is not None:
        env["NEURON_VISIBLE_DEVICES"] = cores
    if extra_env:
        env.update(extra_env)
    return env


_CACHE_DIAGNOSTIC_TOKENS = (
    "[trn2-cache-env]",
    "[trn2-boundary]",
    "[trn2-path]",
    "nki_trace_cache",
    "trace cache",
    "cache hit",
    "cache miss",
    "cache store",
    "hlo_cache",
    "neff_cache",
    "untracked",
)


def extract_cache_diagnostics(log_path: Path, max_lines: int = 200) -> list[str]:
    """Extract cache hit/miss and provenance lines from a boundary job log."""
    if not log_path.is_file():
        return []
    matched: list[str] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        lowered = line.lower()
        if any(tok in lowered for tok in _CACHE_DIAGNOSTIC_TOKENS):
            matched.append(line)
            if len(matched) >= max_lines:
                break
    return matched


def collect_compiled_artifacts(cache_dir: Path, log_path: Path | None = None) -> dict[str, Any]:
    """Inventory compiled artifacts and IR files under an isolated cache root."""
    exts = {".neff", ".hlo", ".pb", ".nki", ".mlir", ".ir", ".txt", ".json"}
    ir_exts = {".hlo", ".mlir", ".ir", ".nki", ".txt"}
    files: list[dict[str, Any]] = []
    neff_hashes: set[str] = set()
    hlo_hashes: set[str] = set()
    ir_files: list[str] = []
    if cache_dir.exists():
        for path in sorted(cache_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            rel = path.relative_to(cache_dir)
            if rel.parts and rel.parts[0] == "tmp":
                continue
            size = path.stat().st_size
            digest = _sha256(path)
            ext = path.suffix.lower()
            files.append({"path": str(rel), "size": size, "sha256": digest, "ext": ext})
            if ext == ".neff" and size > 0:
                neff_hashes.add(digest)
            elif ext in {".hlo", ".pb"} and size > 0:
                hlo_hashes.add(digest)
            if ext in ir_exts and size > 0:
                ir_files.append(str(rel))
    return {
        "cache_dir": str(cache_dir),
        "neff_sha256": sorted(neff_hashes),
        "hlo_sha256": sorted(hlo_hashes),
        "ir_files": ir_files,
        "cache_diagnostics": extract_cache_diagnostics(log_path) if log_path else [],
        "files": files,
    }


def archive_compiler_ir(
    cache_dir: Path,
    dest_tar_gz: Path,
    max_file_bytes: int = 16 * 1024 * 1024,
) -> list[str]:
    """Archive small compiler IR/metadata files under `cache_dir` (excluding tmp/ and .neff)."""
    ir_exts = {".mlir", ".hlo", ".ir", ".nki", ".txt", ".json", ".pb"}
    entries: list[tuple[Path, str]] = []
    if cache_dir.exists():
        for path in sorted(cache_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in ir_exts:
                continue
            rel = path.relative_to(cache_dir)
            if rel.parts and rel.parts[0] == "tmp":
                continue
            size = path.stat().st_size
            if 0 < size <= max_file_bytes:
                entries.append((path, str(rel)))
    if not entries:
        return []
    dest_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest_tar_gz, "w:gz") as tar:
        for path, arcname in entries:
            tar.add(path, arcname=arcname)
    return [arcname for _, arcname in entries]


def _compare_stage_a_artifacts(old_art: dict[str, Any], fixed_art: dict[str, Any]) -> dict[str, Any]:
    old_neffs = set(old_art.get("neff_sha256") or [])
    fixed_neffs = set(fixed_art.get("neff_sha256") or [])
    old_hlos = set(old_art.get("hlo_sha256") or [])
    fixed_hlos = set(fixed_art.get("hlo_sha256") or [])
    return {
        "shared_neff_sha256": sorted(old_neffs & fixed_neffs),
        "old_only_neff_sha256": sorted(old_neffs - fixed_neffs),
        "fixed_only_neff_sha256": sorted(fixed_neffs - old_neffs),
        "shared_hlo_sha256": sorted(old_hlos & fixed_hlos),
        "old_only_hlo_sha256": sorted(old_hlos - fixed_hlos),
        "fixed_only_hlo_sha256": sorted(fixed_hlos - old_hlos),
    }


def verify_distinct_stage_a_artifacts(old_art: dict[str, Any], fixed_art: dict[str, Any]) -> dict[str, Any]:
    """Ensure Stage A old and fixed runs produced non-empty, distinct compiled executable hashes."""
    old_neffs = set(old_art.get("neff_sha256") or [])
    fixed_neffs = set(fixed_art.get("neff_sha256") or [])
    old_hlos = set(old_art.get("hlo_sha256") or [])
    fixed_hlos = set(fixed_art.get("hlo_sha256") or [])
    cmp_summary = _compare_stage_a_artifacts(old_art, fixed_art)
    if not (old_neffs or old_hlos):
        raise RuntimeError(f"Stage A old kernel produced no compiled artifacts under {old_art.get('cache_dir')}")
    if not (fixed_neffs or fixed_hlos):
        raise RuntimeError(f"Stage A fixed kernel produced no compiled artifacts under {fixed_art.get('cache_dir')}")
    if old_neffs and fixed_neffs:
        if old_neffs == fixed_neffs or not cmp_summary["old_only_neff_sha256"] or not cmp_summary["fixed_only_neff_sha256"]:
            raise RuntimeError(
                f"Stage A old and fixed produced identical NEFF hashes ({sorted(old_neffs)} vs {sorted(fixed_neffs)}); possible stale cache reuse"
            )
    elif old_hlos == fixed_hlos or not cmp_summary["old_only_hlo_sha256"] or not cmp_summary["fixed_only_hlo_sha256"]:
        raise RuntimeError(
            f"Stage A old and fixed produced identical HLO hashes ({sorted(old_hlos)} vs {sorted(fixed_hlos)}); possible stale cache reuse"
        )
    return cmp_summary


def inspect_attention_tkg_fixes(src_text: str) -> dict[str, bool]:
    """Structurally inspect `attention_tkg.py` AST for the add-1 and resized-block dynamic fixes."""
    tree = ast.parse(src_text)
    has_add1 = False
    has_resize_fix = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Attribute) and node.test.attr == "interleaved_fa_tiles":
            calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
            saw_add1 = any(
                any(k.arg == "op0" and isinstance(k.value, ast.Attribute) and k.value.attr == "add" for k in c.keywords)
                and any(k.arg == "operand0" and isinstance(k.value, ast.Constant) and k.value.value == 1 for k in c.keywords)
                for c in calls
            )
            saw_rshift1 = any(
                any(k.arg == "op0" and isinstance(k.value, ast.Attribute) and k.value.attr == "right_shift" for k in c.keywords)
                and any(k.arg == "operand0" and isinstance(k.value, ast.Constant) and k.value.value == 1 for k in c.keywords)
                for c in calls
            )
            if saw_add1 and saw_rshift1:
                has_add1 = True
        if isinstance(node, ast.FunctionDef) and node.name == "_load_and_reshape_active_blk_table":
            for stmt in ast.walk(node):
                if (
                    isinstance(stmt, ast.If)
                    and isinstance(stmt.test, ast.Compare)
                    and isinstance(stmt.test.left, ast.Name)
                    and stmt.test.left.id == "resize_factor"
                    and len(stmt.test.ops) == 1
                    and isinstance(stmt.test.ops[0], ast.Eq)
                    and len(stmt.test.comparators) == 1
                    and isinstance(stmt.test.comparators[0], ast.Constant)
                    and stmt.test.comparators[0].value == 1
                ):
                    orelse_mod = ast.Module(body=stmt.orelse, type_ignores=[])
                    calls = [n for n in ast.walk(orelse_mod) if isinstance(n, ast.Call)]
                    saw_offset_mul = any(
                        isinstance(c.func, ast.Attribute)
                        and c.func.attr == "tensor_scalar"
                        and any(k.arg == "dst" and isinstance(k.value, ast.Name) and k.value.id == "dynamic_orig_blk_offset" for k in c.keywords)
                        and any(k.arg == "op0" and isinstance(k.value, ast.Attribute) and k.value.attr == "multiply" for k in c.keywords)
                        for c in calls
                    )
                    saw_ap_dim1 = any(
                        isinstance(c.func, ast.Attribute)
                        and c.func.attr == "ap"
                        and any(k.arg == "scalar_offset" and isinstance(k.value, ast.Name) and k.value.id == "dynamic_orig_blk_offset" for k in c.keywords)
                        and any(k.arg == "indirect_dim" and isinstance(k.value, ast.Constant) and k.value.value == 1 for k in c.keywords)
                        for c in calls
                    )
                    if saw_offset_mul and saw_ap_dim1:
                        has_resize_fix = True
    return {"has_add1": has_add1, "has_dynamic_resize_fix": has_resize_fix}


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
    nki_old_resize: Path | None = None,
) -> dict[str, Any]:
    """Verify commits, file hashes, vllm_neuron/nkilib import paths, and kernel fixes."""
    stock_head = _git_head(stock_repo)
    covex_head = _git_head(covex_repo)
    nki_old_head = _git_head(nki_old)
    nki_old_resize_head = _git_head(nki_old_resize) if nki_old_resize is not None else None
    nki_fixed_head = _git_head(nki_fixed)

    if stock_head != EXPECTED_STOCK_COMMIT:
        raise RuntimeError(f"Expected stock vllm-neuron {EXPECTED_STOCK_COMMIT}, got {stock_head}")
    if nki_old_head != EXPECTED_NKI_OLD_COMMIT:
        raise RuntimeError(f"Expected old nki-library {EXPECTED_NKI_OLD_COMMIT}, got {nki_old_head}")
    if nki_old_resize_head is not None and nki_old_resize_head != EXPECTED_NKI_OLD_RESIZE_COMMIT:
        raise RuntimeError(
            f"Expected old-resize nki-library {EXPECTED_NKI_OLD_RESIZE_COMMIT}, got {nki_old_resize_head}"
        )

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
        if (
            nki_old_resize_head is not None
            and manifest.get("nki_old_resize_commit")
            and manifest["nki_old_resize_commit"] != nki_old_resize_head
        ):
            raise RuntimeError(
                f"nki-old-resize HEAD {nki_old_resize_head} != manifest {manifest['nki_old_resize_commit']}"
            )

    def _probe_arm(
        label: str,
        py_bin: Path,
        vllm_repo: Path,
        nki_repo: Path,
        expect_add1: bool,
        expect_resize_fix: bool | None = None,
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
            "import json, pathlib; "
            "import vllm_neuron, nkilib; "
            "from nkilib.core.attention import attention_tkg, attention_tkg_utils; "
            "print(json.dumps({"
            "'vllm_neuron': str(pathlib.Path(vllm_neuron.__file__).resolve()), "
            "'nkilib': str(pathlib.Path(nkilib.__file__).resolve()), "
            "'attention_tkg': str(pathlib.Path(attention_tkg.__file__).resolve()), "
            "'fa_tile_size': int(attention_tkg_utils._FA_TILE_SIZE)"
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
        info.update(inspect_attention_tkg_fixes(Path(info["attention_tkg"]).read_text()))
        if not info["vllm_neuron"].startswith(str(vllm_repo.resolve())):
            raise RuntimeError(f"{label}: wrong vllm_neuron import {info['vllm_neuron']} vs {vllm_repo}")
        if not info["nkilib"].startswith(str((nki_repo / "src" / "nkilib_src").resolve())):
            raise RuntimeError(f"{label}: wrong nkilib import {info['nkilib']} vs {nki_repo}")
        if info["has_add1"] is not expect_add1:
            raise RuntimeError(f"{label}: expected has_add1={expect_add1}, got {info['has_add1']}")
        if expect_resize_fix is not None and info["has_dynamic_resize_fix"] is not expect_resize_fix:
            raise RuntimeError(
                f"{label}: expected has_dynamic_resize_fix={expect_resize_fix}, got {info['has_dynamic_resize_fix']}"
            )
        if fa_tile_env is not None and info["fa_tile_size"] != int(fa_tile_env):
            raise RuntimeError(f"{label}: expected _FA_TILE_SIZE={fa_tile_env}, got {info['fa_tile_size']}")
        return info

    arms: dict[str, Any] = {
        "stock": _probe_arm("stock", stock_py, stock_repo, nki_old, expect_add1=False, expect_resize_fix=False),
        "covex_fixed_2048": _probe_arm(
            "covex_fixed_2048",
            covex_py,
            covex_repo,
            nki_fixed,
            expect_add1=True,
            expect_resize_fix=True,
            fa_tile_env="2048",
        ),
        "covex_vs_nki_old_check": _probe_arm(
            "covex_vs_nki_old_check", covex_py, covex_repo, nki_old, expect_add1=False, expect_resize_fix=False
        ),
    }
    if nki_old_resize is not None:
        arms["nki_old_resize_check"] = _probe_arm(
            "nki_old_resize_check",
            covex_py,
            covex_repo,
            nki_old_resize,
            expect_add1=True,
            expect_resize_fix=False,
            fa_tile_env="2048",
        )

    prov = {
        "commits": {
            "stock_vllm_neuron": stock_head,
            "covex_neuron": covex_head,
            "nki_old": nki_old_head,
            "nki_old_resize": nki_old_resize_head,
            "nki_fixed": nki_fixed_head,
        },
        "step1_file_sha256": step1_hashes,
        "arms": arms,
    }
    _write_json(out_dir / "provenance.json", prov)
    print(f"[provenance] verified commits stock={stock_head[:7]} covex={covex_head[:7]} "
          f"nki_old={nki_old_head[:7]} nki_fixed={nki_fixed_head[:7]}", flush=True)
    return prov


def _pgroup_alive(pgid: int) -> bool:
    """Return True if any process in `pgid` still exists."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_process_group(proc: subprocess.Popen, grace_s: float = 5.0, pgid: int | None = None) -> None:
    """Terminate a process group and any surviving descendants cleanly with SIGTERM then SIGKILL fallback."""
    if pgid is not None:
        target_pgid = pgid
    elif proc.poll() is None:
        try:
            target_pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, OSError):
            target_pgid = proc.pid
    else:
        target_pgid = proc.pid

    if proc.poll() is not None and not _pgroup_alive(target_pgid):
        return

    try:
        try:
            os.killpg(target_pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass

        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _pgroup_alive(target_pgid):
                return
            time.sleep(0.05)

        if proc.poll() is None or _pgroup_alive(target_pgid):
            try:
                os.killpg(target_pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            kill_deadline = time.monotonic() + 2.0
            while time.monotonic() < kill_deadline:
                if proc.poll() is not None and not _pgroup_alive(target_pgid):
                    break
                time.sleep(0.05)
    finally:
        if proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass


def _log_tail(log_path: Path, max_lines: int = 40) -> str:
    if not log_path.is_file():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def run_boundary_stage(
    stage_name: str,
    jobs: list[dict[str, Any]],
    log_dir: Path,
    *,
    timeout_s: float = 600.0,
    poll_interval_s: float = 0.25,
) -> list[dict[str, Any]]:
    """Run boundary subprocesses concurrently with immediate fail-fast sibling termination and preserved timeout logs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    active: list[dict[str, Any]] = []
    finished: dict[int, dict[str, Any]] = {}

    try:
        for idx, job in enumerate(jobs):
            name = str(job["name"])
            log_path = log_dir / f"{name}.log"
            log_fh = log_path.open("w", buffering=1, encoding="utf-8", errors="replace")
            env = dict(job.get("env") or os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            try:
                proc = subprocess.Popen(
                    job["cmd"],
                    env=env,
                    cwd=str(job.get("cwd", "/tmp")),
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception:
                log_fh.close()
                raise
            active.append(
                {
                    "idx": idx,
                    "name": name,
                    "proc": proc,
                    "pgid": proc.pid,
                    "log_path": log_path,
                    "log_fh": log_fh,
                    "t0": time.monotonic(),
                    "meta": dict(job.get("meta") or {}),
                }
            )

        def _stop_remaining(skip_idx: int | None = None) -> None:
            for item in active:
                if skip_idx is not None and item["idx"] == skip_idx:
                    continue
                _terminate_process_group(item["proc"], pgid=item["pgid"])
                if not item["log_fh"].closed:
                    item["log_fh"].flush()
                    item["log_fh"].close()

        while len(finished) < len(active):
            for item in active:
                idx = item["idx"]
                if idx in finished:
                    continue
                proc = item["proc"]
                rc = proc.poll()
                dt = round(time.monotonic() - item["t0"], 2)
                if rc is not None:
                    if not item["log_fh"].closed:
                        item["log_fh"].flush()
                        item["log_fh"].close()
                    core = item["meta"].get("core")
                    print(f"[boundary] {item['name']} (core={core}): rc={rc} ({dt}s)", flush=True)
                    if rc != 0:
                        _stop_remaining(skip_idx=idx)
                        tail = _log_tail(item["log_path"])
                        raise RuntimeError(
                            f"Boundary stage {stage_name} failed: {item['name']} rc={rc} ({item['log_path']})\n{tail}"
                        )
                    finished[idx] = {
                        "name": item["name"],
                        **item["meta"],
                        "returncode": rc,
                        "elapsed_s": dt,
                        "passed": True,
                        "log_path": str(item["log_path"]),
                    }
                elif dt >= timeout_s:
                    _stop_remaining(skip_idx=None)
                    with item["log_path"].open("a", encoding="utf-8", errors="replace") as fh:
                        fh.write(f"\n[TIMEOUT after {dt:.2f}s]\n")
                    tail = _log_tail(item["log_path"])
                    raise RuntimeError(
                        f"Boundary stage {stage_name} timed out: {item['name']} after {dt:.2f}s ({item['log_path']})\n{tail}"
                    )
            if len(finished) < len(active):
                time.sleep(poll_interval_s)
    finally:
        for item in active:
            _terminate_process_group(item["proc"], pgid=item["pgid"])
            if not item["log_fh"].closed:
                item["log_fh"].flush()
                item["log_fh"].close()

    return [finished[i] for i in range(len(jobs))]


def run_boundary_proof(
    *,
    out_dir: Path,
    covex_py: Path,
    covex_repo: Path,
    nki_old: Path,
    nki_fixed: Path,
    nki_old_resize: Path | None = None,
) -> dict[str, Any]:
    """Run on-device Trn2 boundary proof: fail on old 726c501 / 1a26d68 and pass on fixed."""
    test_script = nki_fixed / "test" / "integration" / "nkilib" / "core" / "attention" / "test_dynamic_fa_boundaries_trn2.py"
    log_dir = out_dir / "boundary_logs"

    def _make_job(
        name: str,
        nki_repo: Path,
        tile: str,
        s_ctx: int,
        batch: int,
        compare_old: bool,
        core_idx: int,
        smoke_only: bool = False,
        compare_old_resize: bool = False,
    ) -> dict[str, Any]:
        cache = Path(f"/tmp/cache_step1/boundary_{name}")
        extra = {
            "NEURON_RT_VISIBLE_CORES": str(core_idx),
            "NEURON_RT_NUM_CORES": "1",
            "NEURON_LOGICAL_NC_CONFIG": "2",
            "NEURON_RT_ROOT_COMM_ID": f"127.0.0.1:{61500 + core_idx}",
            "COVEX_NKILIB_FA_TILE_SIZE": tile,
            "NKI_DISABLE_TRACE_CACHE": "1",
            "TORCH_CACHING_PRECOMPILE": "0",
        }
        if not smoke_only:
            extra["TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS"] = "1"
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
            elif compare_old_resize:
                cmd.append("--compare-old-resize")
        return {
            "name": name,
            "cmd": cmd,
            "env": env,
            "cwd": "/tmp",
            "meta": {
                "tile": int(tile),
                "s_ctx": s_ctx,
                "batch": batch,
                "compare_old": compare_old,
                "compare_old_resize": compare_old_resize,
                "smoke_only": smoke_only,
                "core": core_idx,
                "cache_dir": str(cache),
            },
        }

    def _record_stage_artifacts(
        stage_jobs: list[dict[str, Any]],
        stage_res: list[dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        arts: dict[str, dict[str, Any]] = {}
        res_by_name = {item["name"]: item for item in (stage_res or [])}
        for job in stage_jobs:
            name = str(job["name"])
            cache_dir = Path(job["meta"]["cache_dir"])
            log_path = log_dir / f"{name}.log"
            ir_tar = log_dir / f"{name}_ir.tar.gz"
            try:
                art = collect_compiled_artifacts(cache_dir, log_path=log_path)
                archived_ir = archive_compiler_ir(cache_dir, ir_tar)
                art["ir_archive"] = ir_tar.name if archived_ir else None
                art["ir_archive_count"] = len(archived_ir)
                _write_json(log_dir / f"{name}_artifacts.json", art)
                arts[name] = art
                if name in res_by_name:
                    res_by_name[name]["neff_sha256"] = art["neff_sha256"]
                    res_by_name[name]["hlo_sha256"] = art["hlo_sha256"]
                    res_by_name[name]["artifact_count"] = len(art["files"])
                    res_by_name[name]["ir_archive_count"] = art["ir_archive_count"]
            except Exception as exc:
                print(f"[boundary] warning: failed recording artifacts for {name}: {exc}", flush=True)
        return arts

    results: list[dict[str, Any]] = []
    # Stage 0: fast H2D/device input-transfer smoke check before parallel compiles.
    results.extend(
        run_boundary_stage(
            "stage0_smoke",
            [_make_job("smoke_inputs_only", nki_fixed, "8192", 32768, 8, False, 0, True)],
            log_dir,
        )
    )
    # Stage A: fail-fast negative controls vs fixed proofs in parallel.
    stage_a_jobs = [
        _make_job("old_726c501_t8192_32k_b8_compare_old", nki_old, "8192", 32768, 8, True, 0, False),
        _make_job("fixed_t8192_32k_b8", nki_fixed, "8192", 32768, 8, False, 1, False),
    ]
    if nki_old_resize is not None:
        stage_a_jobs.extend(
            [
                _make_job(
                    "old_1a26d68_t2048_16k_b8_compare_old_resize",
                    nki_old_resize,
                    "2048",
                    16384,
                    8,
                    False,
                    2,
                    False,
                    compare_old_resize=True,
                ),
                _make_job("fixed_t2048_16k_b8", nki_fixed, "2048", 16384, 8, False, 3, False),
            ]
        )
    stage_a_res: list[dict[str, Any]] | None = None
    stage_a_arts: dict[str, dict[str, Any]] = {}
    try:
        stage_a_res = run_boundary_stage("stageA_control", stage_a_jobs, log_dir)
    finally:
        stage_a_arts = _record_stage_artifacts(stage_a_jobs, stage_a_res)
        old_art = stage_a_arts.get("old_726c501_t8192_32k_b8_compare_old")
        fixed_art = stage_a_arts.get("fixed_t8192_32k_b8")
        if old_art is not None and fixed_art is not None:
            try:
                comp = _compare_stage_a_artifacts(old_art, fixed_art)
                old_resize_art = stage_a_arts.get("old_1a26d68_t2048_16k_b8_compare_old_resize")
                fixed_resize_art = stage_a_arts.get("fixed_t2048_16k_b8")
                if old_resize_art is not None and fixed_resize_art is not None:
                    comp["resize_control"] = _compare_stage_a_artifacts(old_resize_art, fixed_resize_art)
                _write_json(log_dir / "stageA_artifact_comparison.json", comp)
            except Exception as exc:
                print(f"[boundary] warning: failed writing stageA comparison: {exc}", flush=True)
    verify_distinct_stage_a_artifacts(
        stage_a_arts["old_726c501_t8192_32k_b8_compare_old"],
        stage_a_arts["fixed_t8192_32k_b8"],
    )
    if nki_old_resize is not None:
        verify_distinct_stage_a_artifacts(
            stage_a_arts["old_1a26d68_t2048_16k_b8_compare_old_resize"],
            stage_a_arts["fixed_t2048_16k_b8"],
        )
    assert stage_a_res is not None
    results.extend(stage_a_res)
    # Stage B: remaining fixed tile/context/batch matrix (B8 & B32 across 16K and 32K) in parallel.
    stage_b_specs: list[tuple[str, str, int, int]] = []
    if nki_old_resize is None:
        stage_b_specs.append(("fixed_t2048_16k_b8", "2048", 16384, 8))
    stage_b_specs.extend(
        [
            ("fixed_t2048_16k_b32", "2048", 16384, 32),
            ("fixed_t2048_32k_b8", "2048", 32768, 8),
            ("fixed_t2048_32k_b32", "2048", 32768, 32),
            ("fixed_t4096_16k_b8", "4096", 16384, 8),
            ("fixed_t4096_16k_b32", "4096", 16384, 32),
            ("fixed_t4096_32k_b8", "4096", 32768, 8),
            ("fixed_t4096_32k_b32", "4096", 32768, 32),
        ]
    )
    stage_b_jobs = [
        _make_job(name, nki_fixed, tile, s_ctx, batch, False, idx, False)
        for idx, (name, tile, s_ctx, batch) in enumerate(stage_b_specs)
    ]
    stage_b_res: list[dict[str, Any]] | None = None
    try:
        stage_b_res = run_boundary_stage("stageB_matrix", stage_b_jobs, log_dir)
    finally:
        _record_stage_artifacts(stage_b_jobs, stage_b_res)
    assert stage_b_res is not None
    results.extend(stage_b_res)
    return {"all_passed": True, "cases": results}


class ServerHandle:
    def __init__(self, name: str, proc: subprocess.Popen, port: int, cwd: Path, log_path: Path):
        self.name = name
        self.proc = proc
        self.pgid = proc.pid
        self.port = port
        self.cwd = cwd
        self.log_path = log_path

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        _terminate_process_group(self.proc, grace_s=10.0, pgid=self.pgid)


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
    merged_extra = dict(extra_env) if extra_env else {}
    if "COVEX_NKILIB_FA_TILE_SIZE" in merged_extra and "NKI_DISABLE_TRACE_CACHE" not in merged_extra:
        # Env-selected tile sizes can bypass NKI trace cache keys when PYTHONPATH is reused.
        merged_extra["NKI_DISABLE_TRACE_CACHE"] = "1"
    env = _clean_neuron_env(
        python_path_entries=[nki_repo / "src" / "nkilib_src", nki_repo / "src", vllm_repo],
        cache_dir=cache_dir,
        cores=cores,
        extra_env=merged_extra or None,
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

    exported_ranks: list[int] = []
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
            check=True,
            capture_output=True,
            text=True,
        )
        sum_candidates = [p for p in processed.glob(f"summary-rank-{rank}*") if p.is_file()]
        if out_sum.is_dir():
            sum_candidates.extend(p for p in out_sum.rglob("*") if p.is_file())
        if not any(p.stat().st_size > 0 for p in sum_candidates):
            raise RuntimeError(f"Empty or missing summary-json export for TP{rank}: {out_sum}")
        exported_ranks.append(rank)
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
    analysis = json.loads(analysis_out.read_text())
    analysis["summary_ranks_exported"] = sorted(exported_ranks)
    analysis["neff_metadata"] = discover_neff_metadata(Path(f"/tmp/cache_step1/{handle.name}"), handle.log_path)
    return analysis


def _parse_role_and_prefill_tokens(text: str) -> tuple[str | None, int | None]:
    """Extract explicit workload role ('prefill'/'decode') and token count from a path, log line, or name."""
    norm = re.sub(r"[_\-/.,:;()\[\]{}=]+", " ", text.lower())
    prefill_hit = bool(re.search(r"\b(context encoding|prefill|cte|prompt)\b", norm))
    decode_hit = bool(re.search(r"\b(token generation|decode|tkg)\b", norm))
    if prefill_hit and decode_hit:
        return None, None
    role: str | None = "prefill" if prefill_hit else ("decode" if decode_hit else None)
    tok_match = re.search(
        r"(?:prefill[_\s:-]*tokens|seq[_\s:-]*len|sequence[_\s:-]*length|n[_\s:-]*positions|prompt[_\s:-]*len|ctx[_\s:-]*len|bucket(?:[_\s:-]*(?:len|size))?)\s*[:=_\s-]\s*(\d+)",
        text.lower(),
    )
    if not tok_match and role == "prefill":
        tok_match = re.search(r"\b(?:prefill|context_encoding|cte|prompt)[_\s:/-]*(\d+)\b", text.lower())
    prefill_tokens = int(tok_match.group(1)) if tok_match else None
    return role, prefill_tokens


def discover_neff_metadata(cache_dir: Path, log_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Collect explicit NEFF-to-workload metadata from compile cache files and server log lines."""
    collected: dict[str, dict[str, Any]] = {}

    def _record(neff_name: str, role: str | None, prefill_tokens: int | None, source: str) -> None:
        if role is None and prefill_tokens is None:
            return
        cur = collected.setdefault(
            neff_name, {"role": None, "prefill_tokens": None, "ambiguous": False, "sources": []}
        )
        cur["sources"].append(source)
        if role is not None:
            if cur["role"] is None:
                cur["role"] = role
            elif cur["role"] != role:
                cur["ambiguous"] = True
                cur["role"] = None
        if prefill_tokens is not None and not cur["ambiguous"]:
            if cur["prefill_tokens"] is None:
                cur["prefill_tokens"] = prefill_tokens
            elif cur["prefill_tokens"] != prefill_tokens:
                cur["ambiguous"] = True
                cur["role"] = None
                cur["prefill_tokens"] = None

    def _inspect_json_obj(obj: Any, fallback_neff: str | None, source: str) -> None:
        if isinstance(obj, dict):
            raw_neff = obj.get("neff_name") or obj.get("neff") or fallback_neff
            raw_role = obj.get("role") or obj.get("workload") or obj.get("phase") or obj.get("model_type") or ""
            role, tok = _parse_role_and_prefill_tokens(str(raw_role))
            for k in ("prefill_tokens", "seq_len", "sequence_length", "n_positions", "prompt_len", "bucket_tokens"):
                if obj.get(k) is not None:
                    try:
                        tok = int(obj[k])
                        break
                    except (TypeError, ValueError):
                        pass
            if isinstance(raw_neff, str) and (role is not None or tok is not None):
                _record(Path(raw_neff).name, role, tok, source)
            for k, v in obj.items():
                if isinstance(k, str) and k.endswith(".neff") and isinstance(v, dict):
                    _inspect_json_obj(v, Path(k).name, source)
                elif isinstance(v, (dict, list)):
                    _inspect_json_obj(v, fallback_neff, source)
        elif isinstance(obj, list):
            for elem in obj:
                _inspect_json_obj(elem, fallback_neff, source)

    if cache_dir.exists():
        for neff_path in sorted(cache_dir.rglob("*.neff")):
            rel = str(neff_path.relative_to(cache_dir))
            role, tok = _parse_role_and_prefill_tokens(rel)
            _record(neff_path.name, role, tok, f"cache_path:{rel}")
            for sib in sorted(neff_path.parent.glob("*.json")):
                if sib.stat().st_size < 2_000_000:
                    try:
                        _inspect_json_obj(json.loads(sib.read_text(errors="replace")), neff_path.name, f"meta_json:{sib.name}")
                    except (OSError, json.JSONDecodeError):
                        pass
        for meta_json in sorted(cache_dir.rglob("*.json")):
            if meta_json.stat().st_size < 2_000_000:
                try:
                    _inspect_json_obj(
                        json.loads(meta_json.read_text(errors="replace")), None, f"cache_json:{meta_json.name}"
                    )
                except (OSError, json.JSONDecodeError):
                    pass

    if log_path is not None and log_path.is_file():
        for line in log_path.read_text(errors="replace").splitlines():
            neffs = re.findall(r"[^\s/\"']+\.neff", line)
            if not neffs:
                continue
            role, tok = _parse_role_and_prefill_tokens(line)
            if role is not None or tok is not None:
                for neff_name in neffs:
                    _record(neff_name, role, tok, "server_log")

    return {
        k: {
            "role": None if v["ambiguous"] else v["role"],
            "prefill_tokens": None if v["ambiguous"] else v["prefill_tokens"],
            "ambiguous": v["ambiguous"],
            "source": ",".join(sorted(set(v["sources"]))),
        }
        for k, v in collected.items()
    }


def validate_stock_profile_gate(
    profile: dict[str, Any],
    *,
    expected_prefill_tokens: int = 1024,
    min_decode_execs: int = 20,
    min_prefill_execs: int = 1,
    strict: bool = True,
) -> dict[str, Any]:
    """Require all 8 rank summaries plus explicit decode and exact-shape prefill NEFF attribution."""

    def _fail(reason: str) -> dict[str, Any]:
        if strict:
            raise RuntimeError(f"INCONCLUSIVE stock profile gate: {reason}")
        return {"passed": False, "status": "INCONCLUSIVE", "reason": reason}

    ranks = profile.get("summary_ranks_exported")
    if ranks != list(range(8)):
        return _fail(f"summary ranks incomplete: {ranks!r} != {list(range(8))}")
    graphs = profile.get("graphs") or []
    if len(graphs) < 2:
        return _fail(f"must capture both decode and prefill NEFFs, found {len(graphs)} graph(s)")

    neff_meta = profile.get("neff_metadata") or {}
    decode_set = set(profile.get("decode_neffs") or [])
    prefill_set = set(profile.get("prefill_1024_neffs") or [])

    attributed: list[dict[str, Any]] = []
    for g in graphs:
        name = str(g.get("neff_name", ""))
        m = neff_meta.get(name) or {}
        if m.get("ambiguous"):
            continue
        role: str | None = m.get("role") or g.get("role")
        prefill_tokens: int | None = m.get("prefill_tokens") if m.get("prefill_tokens") is not None else g.get("prefill_tokens")
        source = m.get("source") or ("graph_metadata" if g.get("role") else "")

        if role is None:
            if name in prefill_set and name not in decode_set:
                role = "prefill"
                prefill_tokens = expected_prefill_tokens
                source = "separate_prefill_capture"
            elif name in decode_set and name not in prefill_set:
                role = "decode"
                source = "separate_decode_capture"
            else:
                parsed_role, parsed_tok = _parse_role_and_prefill_tokens(name)
                if parsed_role is not None:
                    role = parsed_role
                    source = "neff_name"
                    if prefill_tokens is None:
                        prefill_tokens = parsed_tok
        elif role == "prefill" and prefill_tokens is None:
            _, parsed_tok = _parse_role_and_prefill_tokens(name)
            prefill_tokens = parsed_tok

        if role is not None:
            attributed.append(
                {
                    "graph": g,
                    "role": role,
                    "prefill_tokens": prefill_tokens,
                    "source": source or "explicit",
                }
            )

    decode_cands = [a for a in attributed if a["role"] == "decode" and int(a["graph"].get("executions", 0)) >= min_decode_execs]
    if not decode_cands:
        return _fail(f"no explicitly attributed decode NEFF with >= {min_decode_execs} executions: {graphs}")
    decode_choice = max(decode_cands, key=lambda a: int(a["graph"].get("executions", 0)))
    decode_graph = decode_choice["graph"]

    prefill_cands = [
        a
        for a in attributed
        if a["role"] == "prefill"
        and a["graph"] is not decode_graph
        and int(a["graph"].get("executions", 0)) >= min_prefill_execs
        and a["prefill_tokens"] == expected_prefill_tokens
    ]
    if not prefill_cands:
        return _fail(
            f"no explicitly attributed {expected_prefill_tokens}-token prefill NEFF "
            f"(refusing heuristic guess by duration/count): graphs={graphs}, neff_metadata={neff_meta}"
        )
    prefill_choice = max(prefill_cands, key=lambda a: float(a["graph"].get("median_duration_ms", 0.0)))
    prefill_graph = prefill_choice["graph"]

    return {
        "passed": True,
        "status": "PASS",
        "unique_neffs": len(graphs),
        "total_executions": profile.get("total_executions"),
        "decode_graph": decode_graph["neff_name"],
        "decode_median_ms": decode_graph["median_duration_ms"],
        "decode_executions": decode_graph["executions"],
        "decode_attribution_source": decode_choice["source"],
        "prefill_graph": prefill_graph["neff_name"],
        "prefill_median_ms": prefill_graph["median_duration_ms"],
        "prefill_executions": prefill_graph["executions"],
        "prefill_tokens": expected_prefill_tokens,
        "prefill_attribution_source": prefill_choice["source"],
        "summary_ranks_exported": ranks,
    }


def validate_flags_off_speed(
    stock_c8: dict[str, Any],
    flagsoff_c8: dict[str, Any],
    *,
    max_abs_diff_pct: float = 3.0,
) -> dict[str, Any]:
    """Verify COVEX with flags disabled matches stock c8 throughput within +/- max_abs_diff_pct."""
    raw_stock = stock_c8.get("median_output_tok_s")
    raw_flagsoff = flagsoff_c8.get("median_output_tok_s")
    if raw_stock is None or raw_flagsoff is None:
        raise RuntimeError(f"Missing median_output_tok_s in flags-off speed comparison: {stock_c8} vs {flagsoff_c8}")
    stock_tok_s = float(raw_stock)
    flagsoff_tok_s = float(raw_flagsoff)
    if not (math.isfinite(stock_tok_s) and stock_tok_s > 0 and math.isfinite(flagsoff_tok_s) and flagsoff_tok_s > 0):
        raise RuntimeError(f"Invalid throughput in flags-off speed comparison: stock={stock_tok_s}, flagsoff={flagsoff_tok_s}")
    ratio = flagsoff_tok_s / stock_tok_s
    diff_pct = (ratio - 1.0) * 100.0
    passed = abs(diff_pct) <= max_abs_diff_pct
    return {
        "passed": passed,
        "stock_c8_tok_s": stock_tok_s,
        "flagsoff_c8_tok_s": flagsoff_tok_s,
        "ratio": round(ratio, 4),
        "diff_pct": round(diff_pct, 2),
        "max_abs_diff_pct": max_abs_diff_pct,
    }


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
    result_subdir: str | None = None,
) -> dict[str, Any]:
    num_prompts = 8 if concurrency == 1 else 4 * concurrency
    res_dir = handle.cwd / result_subdir if result_subdir else handle.cwd
    res_dir.mkdir(parents=True, exist_ok=True)
    out_files = []
    for w in ("warm", *range(1, windows + 1)):
        fname = f"c{concurrency}-w{w}.json"
        dest = res_dir / fname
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
            str(res_dir),
            "--result-filename",
            fname,
            "--extra-body",
            '{"skip_special_tokens":false}',
        ]
        bench_env = client_subprocess_env()
        subprocess.run(cmd, cwd=str(handle.cwd), env=bench_env, check=True, timeout=600)
        data = json.loads(dest.read_text())
        validate_bench_window(
            data,
            expected_num_prompts=num_prompts,
            expected_output_len=256,
            expected_input_len=1024,
            require_raw_latencies=True,
            window_label=f"{handle.name}:{result_subdir or '.'}/{fname}",
        )
        if w != "warm":
            out_files.append(data)

    summary = summarize_bench_windows(out_files, concurrency)
    summary["result_dir"] = str(res_dir)
    return summary


def validate_bench_window(
    data: dict[str, Any],
    *,
    expected_num_prompts: int,
    expected_output_len: int = 256,
    expected_input_len: int = 1024,
    require_raw_latencies: bool = True,
    window_label: str = "",
) -> None:
    """Validate that a single vllm bench serve JSON window completed all prompts with full lengths and zero errors."""
    prefix = f"[{window_label}] " if window_label else ""
    completed = data.get("completed")
    if isinstance(completed, bool) or not isinstance(completed, int) or completed != expected_num_prompts:
        raise RuntimeError(f"{prefix}Incomplete window: completed={completed!r} != {expected_num_prompts}")
    if "failed" in data:
        failed = data["failed"]
        if isinstance(failed, bool) or not isinstance(failed, int) or failed != 0:
            raise RuntimeError(f"{prefix}Window reported failed requests: failed={failed!r}")

    errors = data.get("errors")
    if not isinstance(errors, list) or len(errors) != expected_num_prompts:
        raise RuntimeError(
            f"{prefix}Missing or mismatched errors list: len={len(errors) if isinstance(errors, list) else type(errors).__name__} != {expected_num_prompts}"
        )
    non_empty_errors = [(i, e) for i, e in enumerate(errors) if e]
    if non_empty_errors:
        raise RuntimeError(f"{prefix}Window had request errors (first={non_empty_errors[0]!r})")

    output_lens = data.get("output_lens")
    if not isinstance(output_lens, list) or len(output_lens) != expected_num_prompts:
        raise RuntimeError(
            f"{prefix}Missing or mismatched output_lens: len={len(output_lens) if isinstance(output_lens, list) else type(output_lens).__name__} != {expected_num_prompts}"
        )
    bad_out = [(i, v) for i, v in enumerate(output_lens) if isinstance(v, bool) or v != expected_output_len]
    if bad_out:
        raise RuntimeError(f"{prefix}Unexpected output_lens != {expected_output_len} (first={bad_out[0]!r})")

    if "total_output_tokens" in data:
        expected_total_out = expected_num_prompts * expected_output_len
        if isinstance(data["total_output_tokens"], bool) or data["total_output_tokens"] != expected_total_out:
            raise RuntimeError(
                f"{prefix}Mismatched total_output_tokens={data['total_output_tokens']!r} != {expected_total_out}"
            )

    if "input_lens" in data:
        input_lens = data["input_lens"]
        if not isinstance(input_lens, list) or len(input_lens) != expected_num_prompts:
            raise RuntimeError(
                f"{prefix}Mismatched input_lens length: {len(input_lens) if isinstance(input_lens, list) else type(input_lens).__name__} != {expected_num_prompts}"
            )
        bad_in = [(i, v) for i, v in enumerate(input_lens) if isinstance(v, bool) or v != expected_input_len]
        if bad_in:
            raise RuntimeError(f"{prefix}Unexpected input_lens != {expected_input_len} (first={bad_in[0]!r})")

    raw_thr = data.get("output_throughput")
    if raw_thr is None or isinstance(raw_thr, bool) or not math.isfinite(float(raw_thr)) or float(raw_thr) <= 0:
        raise RuntimeError(f"{prefix}Invalid output_throughput={raw_thr!r}")

    if require_raw_latencies:
        ttfts = data.get("ttfts")
        if not isinstance(ttfts, list) or len(ttfts) != expected_num_prompts:
            raise RuntimeError(
                f"{prefix}Missing or mismatched raw ttfts: len={len(ttfts) if isinstance(ttfts, list) else type(ttfts).__name__} != {expected_num_prompts}"
            )
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in ttfts):
            raise RuntimeError(f"{prefix}Invalid non-finite entry in raw ttfts")

        itls = data.get("itls")
        if not isinstance(itls, list) or len(itls) != expected_num_prompts:
            raise RuntimeError(
                f"{prefix}Missing or mismatched raw itls: len={len(itls) if isinstance(itls, list) else type(itls).__name__} != {expected_num_prompts}"
            )
        for idx, req_itls in enumerate(itls):
            if not isinstance(req_itls, list):
                raise RuntimeError(f"{prefix}Expected list at itls[{idx}], got {type(req_itls).__name__}")
            if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)) for t in req_itls):
                raise RuntimeError(f"{prefix}Invalid non-finite entry in itls[{idx}]")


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


def _window_request_tpots_ms(x: dict[str, Any]) -> list[float] | None:
    """Extract per-request TPOT (ms) via exact vLLM formula (latency - TTFT) / (output_tokens - 1)."""
    out_lens = x.get("output_lens")
    if not isinstance(out_lens, list) or not out_lens:
        return None
    ttfts = x.get("ttfts")
    for lat_key in ("latencies", "request_latencies", "e2els"):
        lats = x.get(lat_key)
        if isinstance(lats, list) and isinstance(ttfts, list) and len(lats) == len(ttfts) == len(out_lens):
            vals = [
                ((float(lat) - float(ttft)) / (int(olen) - 1)) * 1000.0
                for lat, ttft, olen in zip(lats, ttfts, out_lens)
                if int(olen) > 1
            ]
            return vals if vals and len(vals) == sum(1 for o in out_lens if int(o) > 1) else None
    itls = x.get("itls")
    if isinstance(itls, list) and len(itls) == len(out_lens):
        eligible = [(req_itls, int(olen)) for req_itls, olen in zip(itls, out_lens) if int(olen) > 1]
        if not eligible:
            return None
        if not all(isinstance(req_itls, list) and len(req_itls) > 0 for req_itls, _ in eligible):
            return None
        return [(sum(float(t) for t in req_itls) / (olen - 1)) * 1000.0 for req_itls, olen in eligible]
    return None


def summarize_bench_windows(out_files: list[dict[str, Any]], concurrency: int) -> dict[str, Any]:
    """Summarize timed vllm bench serve JSON outputs with true pooled latencies and explicit None when unavailable."""
    if not out_files:
        raise ValueError("out_files must be non-empty")
    throughputs = [float(x["output_throughput"]) for x in out_files]

    if all(isinstance(x.get("ttfts"), list) and len(x["ttfts"]) > 0 for x in out_files):
        raw_ttfts_ms = [float(v) * 1000.0 for x in out_files for v in x["ttfts"]]
        p50_ttft: float | None = round(_percentile(raw_ttfts_ms, 50), 2)
        p90_ttft: float | None = round(_percentile(raw_ttfts_ms, 90), 2)
        p99_ttft: float | None = round(_percentile(raw_ttfts_ms, 99), 2)
    else:
        raw_ttfts_ms = []
        p50_ttft = None
        p90_ttft = None
        p99_ttft = None

    per_window_tpots = [_window_request_tpots_ms(x) for x in out_files]
    if all(vals is not None and len(vals) > 0 for vals in per_window_tpots):
        raw_tpots_ms = [v for vals in per_window_tpots if vals is not None for v in vals]
        p50_tpot: float | None = round(_percentile(raw_tpots_ms, 50), 2)
        p90_tpot: float | None = round(_percentile(raw_tpots_ms, 90), 2)
        p99_tpot: float | None = round(_percentile(raw_tpots_ms, 99), 2)
    else:
        raw_tpots_ms = []
        p50_tpot = None
        p90_tpot = None
        p99_tpot = None

    if all(isinstance(x.get("itls"), list) and any(isinstance(r, list) and len(r) > 0 for r in x["itls"]) for x in out_files):
        raw_itls_ms = [float(t) * 1000.0 for x in out_files for req_itls in x["itls"] for t in req_itls]
        median_itl: float | None = round(_percentile(raw_itls_ms, 50), 2)
    else:
        median_itl = None

    return {
        "concurrency": concurrency,
        "window_output_tok_s": throughputs,
        "median_output_tok_s": round(statistics.median(throughputs), 2),
        "p50_ttft_ms": p50_ttft,
        "p90_ttft_ms": p90_ttft,
        "p99_ttft_ms": p99_ttft,
        "p50_tpot_ms": p50_tpot,
        "p90_tpot_ms": p90_tpot,
        "p99_tpot_ms": p99_tpot,
        "median_itl_ms": median_itl,
        "pooled_ttft_samples": len(raw_ttfts_ms),
        "pooled_tpot_samples": len(raw_tpots_ms),
    }


def evaluate_parity_gate(parity_report: dict[str, Any], *, require_natural: bool = False) -> dict[str, Any]:
    """Require TIER1_EXACT_PASS across boundary_16, natural_20 (when required/present), and any verdict sub-checks."""
    failed_suites: list[str] = []
    b_entry = parity_report.get("boundary_16")
    b_verdict = b_entry.get("verdict") if isinstance(b_entry, dict) else None
    if b_verdict != "TIER1_EXACT_PASS":
        failed_suites.append("boundary_16")

    n_entry = parity_report.get("natural_20")
    n_verdict = n_entry.get("verdict") if isinstance(n_entry, dict) else None
    if require_natural or n_entry is not None:
        if n_verdict != "TIER1_EXACT_PASS":
            failed_suites.append("natural_20")

    for key, val in sorted(parity_report.items()):
        if key in ("boundary_16", "natural_20", "gate"):
            continue
        if isinstance(val, dict) and "verdict" in val and val.get("verdict") != "TIER1_EXACT_PASS":
            failed_suites.append(key)

    passed = len(failed_suites) == 0
    return {
        "passed": passed,
        "verdict": "TIER1_EXACT_PASS" if passed else "TIER1_FAIL",
        "failed_suites": failed_suites,
        "boundary_16_verdict": b_verdict,
        "natural_20_verdict": n_verdict,
    }


def _fmt_latency_pair(metrics: dict[str, Any]) -> str:
    if not metrics or metrics.get("skipped"):
        return "—"
    ttft = metrics.get("p90_ttft_ms")
    tpot = metrics.get("p90_tpot_ms")
    ttft_s = f"{ttft}" if ttft is not None else "N/A"
    tpot_s = f"{tpot}" if tpot is not None else "N/A"
    return f"{ttft_s}/{tpot_s}"


def render_step1_report(summary: dict[str, Any]) -> str:
    """Render STEP1_REPORT.md ensuring failed parity arms never display eligible speedups or TIER1_EXACT_PASS."""
    commits = summary.get("provenance") or {}
    phase1a = summary.get("phase1a") or {}
    wave1 = summary.get("wave1") or {}
    wave2 = summary.get("wave2") or {}

    lines = [
        "# Llama-3.1-8B-Instruct Step 1 Results",
        "",
        f"- Stock: `{commits.get('stock_vllm_neuron')}`, COVEX: `{commits.get('covex_neuron')}`",
        f"- NKI old: `{commits.get('nki_old')}`, NKI fixed: `{commits.get('nki_fixed')}`",
        f"- Phase 1A gate passed: `{phase1a.get('gate_passed')}`",
        "",
        "| Wave / Concurrency | Arm | Stock tok/s | Arm tok/s | Eligible Speedup | Arm p90 TTFT/TPOT (ms) | Boundary / Natural | Gate Verdict |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]

    def _append_rows(wave_label: str, thr: dict[str, Any], par: dict[str, Any], stock_arm: str, concs: tuple[str, ...], arms: tuple[str, ...]) -> None:
        for conc in concs:
            stock_entry = thr.get(stock_arm, {}).get(conc, {})
            st = None if stock_entry.get("skipped") else stock_entry.get("median_output_tok_s")
            for arm in arms:
                m = thr.get(arm, {}).get(conc, {})
                val = None if m.get("skipped") else m.get("median_output_tok_s")
                arm_par = par.get(arm) or {}
                gate = evaluate_parity_gate(arm_par, require_natural=True)
                if gate["passed"] and st and val:
                    speedup = str(round(val / st, 4))
                elif not gate["passed"]:
                    speedup = "INELIGIBLE"
                else:
                    speedup = "—"
                b_ver = gate["boundary_16_verdict"] or "—"
                n_ver = gate["natural_20_verdict"] or "—"
                sub_ver = f"{b_ver} / {n_ver}"
                gate_ver = gate["verdict"] if gate["passed"] else f"TIER1_FAIL ({','.join(gate['failed_suites'])})"
                lines.append(
                    f"| {wave_label} / {conc} | {arm} | {st if st is not None else '—'} | "
                    f"{val if val is not None else '—'} | {speedup} | {_fmt_latency_pair(m)} | {sub_ver} | {gate_ver} |"
                )

    _append_rows(
        "W1",
        wave1.get("throughput") or {},
        wave1.get("parity") or {},
        "stock-c8",
        ("c1", "c8"),
        ("dynfa-t2048-c8", "dynfa-t4096-c8", "normfuse-c8"),
    )
    if not wave2.get("skipped"):
        _append_rows(
            "W2",
            wave2.get("throughput") or {},
            wave2.get("parity") or {},
            "stock-c32",
            ("c16", "c32"),
            ("dynfa-t2048-c32", "dynfa-t4096-c32"),
        )
    return "\n".join(lines) + "\n"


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
    parser.add_argument("--nki-old-resize", type=Path, default=None)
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
        nki_old_resize=args.nki_old_resize,
    )

    # Phase 1A.1 + 1A.2: Boundary Proof + Stock Profile
    boundary = run_boundary_proof(
        out_dir=out_dir,
        covex_py=args.covex_py,
        covex_repo=args.covex_repo,
        nki_old=args.nki_old,
        nki_fixed=args.nki_fixed,
        nki_old_resize=args.nki_old_resize,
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
    profile_gate = validate_stock_profile_gate(profile)

    phase1a: dict[str, Any] = {
        "provenance_verified": True,
        "boundary": boundary,
        "stock_profile_summary": {
            "unique_neffs": profile.get("unique_neffs"),
            "total_executions": profile.get("total_executions"),
            "graphs": profile.get("graphs"),
            "summary_ranks_exported": profile.get("summary_ranks_exported"),
        },
        "stock_profile_gate": profile_gate,
        "flags_off_parity": None,
        "flags_off_speed": None,
        "gate_passed": False,
    }
    _write_json(out_dir / "phase1a_gate.json", phase1a)

    # Phase 1A.3 + Phase 1B Wave 1 (`--max-num-seqs 8`):
    # Start stock-c8 (`0-7`) + covex-flagsoff-c8 (`8-15`) first to gate flags-off parity and matched speed,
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

    def _gate_and_bench_wave(
        *,
        stock_arm: str,
        stock_handle: ServerHandle,
        cand_handles: dict[str, ServerHandle],
        client_cpus: dict[str, str],
        concs: tuple[int, ...],
        result_subdir: str,
        soft_deadline_s: float | None = None,
    ) -> dict[str, Any]:
        parity_map: dict[str, Any] = {}
        eligible: dict[str, ServerHandle] = {}
        bench_map: dict[str, Any] = {stock_arm: {}}
        for cname, ch in cand_handles.items():
            rep = _check_live_tier1_parity(
                eval_mod, stock_handle, ch, out_dir / f"parity_{cname}.json", include_natural=True
            )
            gate = evaluate_parity_gate(rep, require_natural=True)
            rep["gate"] = gate
            parity_map[cname] = rep
            if gate["passed"]:
                eligible[cname] = ch
                bench_map[cname] = {}
            else:
                reason = f"Failed Tier 1 parity gate ({gate['failed_suites']})"
                print(f"[gate] Stopping {cname} before benchmark: {reason}", flush=True)
                ch.stop()
                bench_map[cname] = {
                    "skipped": True,
                    "reason": reason,
                    **{f"c{conc}": {"skipped": True, "reason": reason} for conc in concs},
                }

        partial_stop: str | None = None
        if not eligible:
            skip_reason = "No candidate passed Tier 1 parity gate"
            bench_map[stock_arm] = {
                "skipped": True,
                "reason": skip_reason,
                **{f"c{conc}": {"skipped": True, "reason": skip_reason} for conc in concs},
            }
            return {"parity": parity_map, "throughput": bench_map, "partial_stop": partial_stop}

        active_handles = {stock_arm: stock_handle, **eligible}
        for conc in concs:
            if soft_deadline_s is not None and soft_deadline_s - _uptime_seconds() < 300:
                partial_stop = f"Stopped before c{conc} due to soft deadline"
                break
            with ThreadPoolExecutor(max_workers=len(active_handles)) as pool:
                futs = {
                    name: pool.submit(
                        _bench_windows,
                        handle=h,
                        py_bin=args.covex_py,
                        model_dir=args.model_dir,
                        client_cpus=client_cpus[name],
                        concurrency=conc,
                        result_subdir=result_subdir,
                    )
                    for name, h in active_handles.items()
                }
                for name, f in futs.items():
                    bench_map[name][f"c{conc}"] = f.result()
        return {"parity": parity_map, "throughput": bench_map, "partial_stop": partial_stop}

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
                eval_mod, stock_h, flagsoff_h, out_dir / "flags_off_parity.json", include_natural=True
            )
            fo_gate = evaluate_parity_gate(fo_report, require_natural=True)
            fo_report["gate"] = fo_gate
            phase1a["flags_off_parity"] = fo_report
            if not fo_gate["passed"]:
                _write_json(out_dir / "phase1a_gate.json", phase1a)
                raise RuntimeError(f"Flags-off parity failed: {fo_report}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                s_spd_fut = pool.submit(
                    _bench_windows,
                    handle=stock_h,
                    py_bin=args.covex_py,
                    model_dir=args.model_dir,
                    client_cpus="96-107",
                    concurrency=8,
                    result_subdir="flags_off_bench",
                )
                f_spd_fut = pool.submit(
                    _bench_windows,
                    handle=flagsoff_h,
                    py_bin=args.covex_py,
                    model_dir=args.model_dir,
                    client_cpus="108-119",
                    concurrency=8,
                    result_subdir="flags_off_bench",
                )
                stock_fo_c8 = s_spd_fut.result()
                flagsoff_c8 = f_spd_fut.result()
            speed_gate = validate_flags_off_speed(stock_fo_c8, flagsoff_c8)
            phase1a["flags_off_speed"] = speed_gate
            if not speed_gate["passed"]:
                _write_json(out_dir / "phase1a_gate.json", phase1a)
                raise RuntimeError(f"Flags-off speed gate failed: {speed_gate}")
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
            w1 = _gate_and_bench_wave(
                stock_arm="stock-c8",
                stock_handle=stock_h,
                cand_handles=c_map,
                client_cpus=client_cpu_map,
                concs=(1, 8),
                result_subdir="wave1_bench",
            )
            wave1_results = {"parity": w1["parity"], "throughput": w1["throughput"]}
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
            w2 = _gate_and_bench_wave(
                stock_arm="stock-c32",
                stock_handle=stock32,
                cand_handles={k: w2_map[k] for k in ("dynfa-t2048-c32", "dynfa-t4096-c32")},
                client_cpus=w2_client_cpus,
                concs=(16, 32),
                result_subdir="wave2_bench",
                soft_deadline_s=args.soft_deadline_uptime_s,
            )
            wave2_results = {"skipped": False, "parity": w2["parity"], "throughput": w2["throughput"]}
            if w2["partial_stop"] is not None:
                wave2_results["partial_stop"] = w2["partial_stop"]

    summary = {
        "model": EXPECTED_MODEL_REPO,
        "checkpoint_revision": EXPECTED_MODEL_REV,
        "provenance": prov["commits"],
        "phase1a": phase1a,
        "wave1": wave1_results,
        "wave2": wave2_results,
    }
    _write_json(out_dir / "step1_summary.json", summary)

    (out_dir / "STEP1_REPORT.md").write_text(render_step1_report(summary))
    print(f"[done] Wrote {out_dir / 'STEP1_REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
