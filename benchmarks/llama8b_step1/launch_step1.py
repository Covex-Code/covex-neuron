#!/usr/bin/env python3
"""Bundle, verify GitHub sync, and launch ONE budget-capped trn2.48xlarge Spot instance for Step 1."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile

PROFILE = "holbox-trainium"
REGION = "us-east-2"
S3_BUCKET = "covex-neuron-runs-992382417943"
S3_BASE_PREFIX = "llama8-step1"
AMI_ID = "ami-040afe1fbd4796e10"  # Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.1
AZ_CANDIDATES = ("us-east-2a", "us-east-2b", "us-east-2c")
MAX_SPOT_BID = "8.60"
WALL_LIMIT_SECONDS = 3300  # 55 minutes hard watchdog (~$7.88 ceiling at $8.60/hr)
SOFT_DEADLINE_SECONDS = 2940  # 49 minutes soft stop so Wave 2/upload finishes cleanly

UPSTREAM_COMMIT = "e16d424681c7ac6afa2d834b2255cbb12309ecaa"
NKI_OLD_COMMIT = "726c50120dbf03eed3202e541501d851b2ebd156"
NKI_OLD_RESIZE_COMMIT = "1a26d689cb071f5b15355db7dbbcfd69e296e8a6"
COVEX_BRANCH = "feat/llama8b-dynamic-fa"
NKI_BRANCH = "fix/attention-tkg-dynamic-fa"
MODEL_REPO = "unsloth/Llama-3.1-8B-Instruct"
MODEL_REV = "4699cc75b550f9c6f3173fb80f4703b62d946aa5"

STEP1_FILES = (
    "STEP1_SCHEDULE.md",
    "analyze_profile.py",
    "eval_accuracy_contract.py",
    "run_step1_on_trn2.py",
    "test_step1_tools.py",
)

PAYLOAD_TEMPLATE = r"""#!/bin/bash
set -euo pipefail
root=@@S3_ROOT@@
run_id=@@RUN_ID@@
export AWS_DEFAULT_REGION=@@REGION@@
read -r uptime _ < /proc/uptime
left_seconds=$((@@WALL_LIMIT@@ - ${uptime%.*}))
if ((left_seconds <= 0)); then shutdown -h now; exit 1; fi
(sleep "$left_seconds"; shutdown -h now) >/var/log/covex-step1-watchdog.log 2>&1 &
exec > /var/log/covex-step1.log 2>&1

token="$(curl -fsS --max-time 5 -X PUT -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' http://169.254.169.254/latest/api/token)"
instance_id="$(curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: $token" http://169.254.169.254/latest/meta-data/instance-id)"
[[ "$instance_id" =~ ^i-[a-f0-9]+$ ]]
out="/home/ubuntu/step1-$run_id-$instance_id"
prefix="$root/$instance_id"
install -d -m 0755 -o ubuntu -g ubuntu "$out"
printf 'RUNNING\n' > "$out/STATUS"

sync_results() {
  local failures=0
  for f in STATUS provenance.json phase1a_gate.json flags_off_parity.json step1_summary.json STEP1_REPORT.md; do
    if [[ -f "$out/$f" ]]; then
      timeout 30 aws s3 cp "$out/$f" "$prefix/$f" --only-show-errors || failures=$((failures+1))
    fi
  done
  timeout 120 aws s3 sync "$out/" "$prefix/" --only-show-errors \
    --exclude '*/workdir/*' --exclude '*.tmp' --exclude '*.ntff' || failures=$((failures+1))
  timeout 30 aws s3 cp /var/log/covex-step1.log "$prefix/run.log" --only-show-errors || failures=$((failures+1))
  return "$((failures>0))"
}

(while true; do sync_results || true; sleep 45; done) &
uploader=$!

finish() {
  rc=$?
  trap - EXIT TERM INT
  kill "$uploader" 2>/dev/null || true
  printf 'RUN_EXIT=%s\n' "$rc" > "$out/STATUS"
  sync_results || echo "FINAL UPLOAD FAILED" >&2
  shutdown -h now
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM INT

sudo -iu ubuntu env OUT_DIR="$out" INPUT_S3=@@SOURCE_S3_KEY@@ SHA_EXPECTED=@@SOURCE_SHA@@ \
  COVEX_HEAD=@@COVEX_HEAD@@ NKI_FIXED_HEAD=@@NKI_FIXED_HEAD@@ \
  UPSTREAM_HEAD=@@UPSTREAM_HEAD@@ NKI_OLD_HEAD=@@NKI_OLD_HEAD@@ \
  NKI_OLD_RESIZE_HEAD=@@NKI_OLD_RESIZE_HEAD@@ \
  MODEL_REPO=@@MODEL_REPO@@ MODEL_REV=@@MODEL_REV@@ \
  SOFT_DEADLINE=@@SOFT_DEADLINE@@ bash <<'BOOT'
set -euo pipefail
free_kib="$(df -Pk "$OUT_DIR" | awk 'END {print $4}')"
if (( free_kib < 250*1024*1024 )); then echo "insufficient disk: ${free_kib} KiB" >&2; exit 1; fi

stage="$(mktemp -d "$HOME/step1.XXXXXXXX")"
cd "$stage"
aws s3 cp "$INPUT_S3" sources.tgz --only-show-errors
echo "$SHA_EXPECTED  sources.tgz" | sha256sum -c -
tar xzf sources.tgz

git clone -q -b upstream covex.bundle stock
git clone -q -b candidate covex.bundle covex
git clone -q -b nki_old nkilib.bundle nki_old
git clone -q -b nki_old_resize nkilib.bundle nki_old_resize
git clone -q -b nki_fixed nkilib.bundle nki_fixed
test "$(git -C stock rev-parse HEAD)" = "$UPSTREAM_HEAD"
test "$(git -C covex rev-parse HEAD)" = "$COVEX_HEAD"
test "$(git -C nki_old rev-parse HEAD)" = "$NKI_OLD_HEAD"
test "$(git -C nki_old_resize rev-parse HEAD)" = "$NKI_OLD_RESIZE_HEAD"
test "$(git -C nki_fixed rev-parse HEAD)" = "$NKI_FIXED_HEAD"

base=/opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0
base_site="$("$base/bin/python" -c 'import site; print(site.getsitepackages()[0])')"

"$base/bin/python" -m venv "$stage/venv-stock"
stock_site="$("$stage/venv-stock/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n%s\n%s\n' "$stage/nki_old/src/nkilib_src" "$stage/nki_old/src" "$stage/stock" > "$stock_site/00_local_src.pth"
printf '%s\n' "$base_site" > "$stock_site/99_neuron_base.pth"

"$base/bin/python" -m venv "$stage/venv-covex"
covex_site="$("$stage/venv-covex/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n%s\n%s\n' "$stage/nki_fixed/src/nkilib_src" "$stage/nki_fixed/src" "$stage/covex" > "$covex_site/00_local_src.pth"
printf '%s\n' "$base_site" > "$covex_site/99_neuron_base.pth"

"$stage/venv-covex/bin/python" -m pip install -q httpx pyarrow prometheus-client huggingface_hub || true
"$stage/venv-covex/bin/python" -c 'import httpx, pyarrow, prometheus_client, huggingface_hub'

model_dir="$HOME/models/Llama-3.1-8B-Instruct"
mkdir -p "$model_dir"
"$stage/venv-covex/bin/python" - "$MODEL_REPO" "$MODEL_REV" "$model_dir" <<'DL'
import sys
from huggingface_hub import snapshot_download
repo, rev, dest = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo, revision=rev, local_dir=dest, ignore_patterns=["original/*", "*.gguf"])
print("Downloaded model", repo, rev, "to", dest, flush=True)
DL

command -v neuron-explorer
export PATH="$base/bin:$PATH"
"$stage/venv-covex/bin/python" "$stage/step1/run_step1_on_trn2.py" \
  --out "$OUT_DIR" \
  --step1-dir "$stage/step1" \
  --stock-py "$stage/venv-stock/bin/python" \
  --covex-py "$stage/venv-covex/bin/python" \
  --stock-repo "$stage/stock" \
  --covex-repo "$stage/covex" \
  --nki-old "$stage/nki_old" \
  --nki-old-resize "$stage/nki_old_resize" \
  --nki-fixed "$stage/nki_fixed" \
  --model-dir "$model_dir" \
  --manifest "$stage/step1/manifest.json" \
  --soft-deadline-uptime-s "$SOFT_DEADLINE"
BOOT
"""


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _create_bundle(repo: Path, dest_bundle: Path, refs: dict[str, str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bare = Path(tmp) / "bare.git"
        subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
        refspecs = [f"{sha}:refs/heads/{name}" for name, sha in refs.items()]
        subprocess.run(["git", "-C", str(bare), "fetch", "-q", "--no-tags", str(repo), *refspecs], check=True)
        subprocess.run(["git", "-C", str(bare), "bundle", "create", str(dest_bundle), "--all"], check=True)


def _check_github_sync(covex_repo: Path, covex_head: str, nki_repo: Path, nki_head: str) -> None:
    for label, repo, branch, local_sha in (
        ("covex-neuron", covex_repo, COVEX_BRANCH, covex_head),
        ("nki-library", nki_repo, NKI_BRANCH, nki_head),
    ):
        out = subprocess.check_output(
            ["git", "-C", str(repo), "ls-remote", "origin", f"refs/heads/{branch}"], text=True
        ).strip()
        if not out:
            raise RuntimeError(f"GitHub remote branch refs/heads/{branch} missing in {label}")
        remote_sha = out.split()[0]
        if remote_sha != local_sha:
            raise RuntimeError(
                f"{label} {branch} out of sync: local={local_sha} remote={remote_sha}. Push before launching."
            )
        print(f"[sync] {label} origin/{branch} == {remote_sha}", flush=True)


def stage_bundle(
    *,
    out_dir: Path,
    run_id: str,
    covex_repo: Path,
    nki_repo: Path,
    step1_dir: Path,
) -> dict[str, str | dict]:
    if _git(covex_repo, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{covex_repo} has uncommitted tracked changes")
    if _git(nki_repo, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{nki_repo} has uncommitted tracked changes")

    covex_head = _git(covex_repo, "rev-parse", "HEAD")
    nki_head = _git(nki_repo, "rev-parse", "HEAD")
    upstream_head = _git(covex_repo, "rev-parse", UPSTREAM_COMMIT)
    nki_old_head = _git(nki_repo, "rev-parse", NKI_OLD_COMMIT)
    nki_old_resize_head = _git(nki_repo, "rev-parse", NKI_OLD_RESIZE_COMMIT)
    if (
        upstream_head != UPSTREAM_COMMIT
        or nki_old_head != NKI_OLD_COMMIT
        or nki_old_resize_head != NKI_OLD_RESIZE_COMMIT
    ):
        raise RuntimeError("Pinned baseline commits missing from local repos")

    out_dir.mkdir(parents=True, exist_ok=True)
    step1_hashes = {name: hashlib.sha256((step1_dir / name).read_bytes()).hexdigest() for name in STEP1_FILES}

    s3_root = f"s3://{S3_BUCKET}/{S3_BASE_PREFIX}/{run_id}"
    manifest = {
        "run_id": run_id,
        "upstream_commit": UPSTREAM_COMMIT,
        "covex_commit": covex_head,
        "covex_branch": COVEX_BRANCH,
        "nki_old_commit": NKI_OLD_COMMIT,
        "nki_old_resize_commit": NKI_OLD_RESIZE_COMMIT,
        "nki_fixed_commit": nki_head,
        "nki_branch": NKI_BRANCH,
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "step1_file_sha256": step1_hashes,
        "wall_limit_seconds": WALL_LIMIT_SECONDS,
        "soft_deadline_seconds": SOFT_DEADLINE_SECONDS,
        "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        _create_bundle(covex_repo, tmp_p / "covex.bundle", {"upstream": UPSTREAM_COMMIT, "candidate": covex_head})
        _create_bundle(
            nki_repo,
            tmp_p / "nkilib.bundle",
            {"nki_old": NKI_OLD_COMMIT, "nki_old_resize": NKI_OLD_RESIZE_COMMIT, "nki_fixed": nki_head},
        )
        manifest_path = tmp_p / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

        archive = tmp_p / "sources.tgz"
        with archive.open("wb") as fd, gzip.GzipFile(filename="", fileobj=fd, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as tar:
                for arcname, src in (
                    ("covex.bundle", tmp_p / "covex.bundle"),
                    ("nkilib.bundle", tmp_p / "nkilib.bundle"),
                    ("step1/manifest.json", manifest_path),
                    *[(f"step1/{name}", step1_dir / name) for name in STEP1_FILES],
                ):
                    info = tar.gettarinfo(str(src), arcname=arcname)
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    with src.open("rb") as fsrc:
                        tar.addfile(info, fsrc)
        source_bytes = archive.read_bytes()

    source_sha = hashlib.sha256(source_bytes).hexdigest()
    source_name = f"sources-{source_sha[:16]}.tgz"
    (out_dir / source_name).write_bytes(source_bytes)
    s3_key = f"{S3_BASE_PREFIX}/{run_id}/inputs/{source_name}"
    s3_source_uri = f"s3://{S3_BUCKET}/{s3_key}"

    subs = {
        "S3_ROOT": shlex.quote(s3_root),
        "RUN_ID": shlex.quote(run_id),
        "REGION": shlex.quote(REGION),
        "WALL_LIMIT": str(WALL_LIMIT_SECONDS),
        "SOFT_DEADLINE": str(SOFT_DEADLINE_SECONDS),
        "SOURCE_S3_KEY": shlex.quote(s3_source_uri),
        "SOURCE_SHA": shlex.quote(source_sha),
        "COVEX_HEAD": shlex.quote(covex_head),
        "NKI_FIXED_HEAD": shlex.quote(nki_head),
        "UPSTREAM_HEAD": shlex.quote(UPSTREAM_COMMIT),
        "NKI_OLD_HEAD": shlex.quote(NKI_OLD_COMMIT),
        "NKI_OLD_RESIZE_HEAD": shlex.quote(NKI_OLD_RESIZE_COMMIT),
        "MODEL_REPO": shlex.quote(MODEL_REPO),
        "MODEL_REV": shlex.quote(MODEL_REV),
    }
    payload = PAYLOAD_TEMPLATE
    for k, v in subs.items():
        payload = payload.replace(f"@@{k}@@", v)
    if "@@" in payload:
        raise RuntimeError("Unfilled template placeholder in payload.sh")
    if len(payload.encode("utf-8")) >= 16384:
        raise RuntimeError(f"UserData payload too large: {len(payload.encode('utf-8'))} bytes")

    payload_path = out_dir / "payload.sh"
    payload_path.write_text(payload)
    subprocess.run(["bash", "-n", str(payload_path)], check=True)

    manifest["source_sha256"] = source_sha
    manifest["source_s3_key"] = s3_key
    manifest["s3_root"] = s3_root
    manifest["payload_sha256"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "manifest": manifest,
        "source_path": str(out_dir / source_name),
        "payload_path": str(payload_path),
    }


def launch_aws(staged: dict, out_dir: Path) -> dict:
    import boto3
    from botocore.exceptions import ClientError

    manifest = staged["manifest"]
    session = boto3.Session(profile_name=PROFILE, region_name=REGION)
    ec2 = session.client("ec2")
    s3 = session.client("s3")

    now = datetime.now(timezone.utc)
    usable = []
    for az in AZ_CANDIDATES:
        running = ec2.describe_instances(
            Filters=[
                {"Name": "instance-type", "Values": ["trn2.48xlarge"]},
                {"Name": "instance-state-name", "Values": ["pending", "running"]},
            ]
        )
        busy = [inst["InstanceId"] for res in running.get("Reservations", []) for inst in res.get("Instances", [])]
        if busy:
            raise RuntimeError(f"trn2.48xlarge already active in {REGION}: {busy}")
        hist = ec2.describe_spot_price_history(
            InstanceTypes=["trn2.48xlarge"],
            ProductDescriptions=["Linux/UNIX"],
            StartTime=now,
            Filters=[{"Name": "availability-zone", "Values": [az]}],
        )
        prices = [float(x["SpotPrice"]) for x in hist.get("SpotPriceHistory", []) if x.get("AvailabilityZone") == az]
        quote = prices[0] if prices else None
        ok = quote is not None and quote <= float(MAX_SPOT_BID)
        print(f"[aws] {REGION} {az}: spot_quote={quote} -> {'try' if ok else 'skip'}", flush=True)
        if ok:
            usable.append((az, quote))

    if not usable:
        raise RuntimeError(f"No trn2.48xlarge Spot capacity <= ${MAX_SPOT_BID}/hr in {AZ_CANDIDATES}")

    usable.sort(key=lambda x: x[1])
    s3.upload_file(staged["source_path"], S3_BUCKET, manifest["source_s3_key"])
    s3.put_object(
        Bucket=S3_BUCKET,
        Key=f"{S3_BASE_PREFIX}/{manifest['run_id']}/inputs/manifest.json",
        Body=(out_dir / "manifest.json").read_bytes(),
    )

    img = ec2.describe_images(ImageIds=[AMI_ID])["Images"][0]
    root_dev = img["RootDeviceName"]
    if not root_dev.startswith("/dev/"):
        raise RuntimeError(f"Unexpected root device {root_dev}")

    payload_text = Path(staged["payload_path"]).read_text()
    last_err = None
    for az, quote in usable:
        subnets = ec2.describe_subnets(
            Filters=[
                {"Name": "availability-zone", "Values": [az]},
                {"Name": "default-for-az", "Values": ["true"]},
            ]
        )["Subnets"]
        subnet_id = subnets[0]["SubnetId"]
        client_token = f"covex-step1-{manifest['payload_sha256'][:20]}-{az}"
        try:
            resp = ec2.run_instances(
                ImageId=AMI_ID,
                InstanceType="trn2.48xlarge",
                MinCount=1,
                MaxCount=1,
                IamInstanceProfile={"Name": "covex-bench-ec2"},
                SubnetId=subnet_id,
                MetadataOptions={"HttpTokens": "required"},
                BlockDeviceMappings=[
                    {
                        "DeviceName": root_dev,
                        "Ebs": {"VolumeSize": 500, "VolumeType": "gp3", "DeleteOnTermination": True},
                    }
                ],
                InstanceMarketOptions={
                    "MarketType": "spot",
                    "SpotOptions": {
                        "MaxPrice": MAX_SPOT_BID,
                        "SpotInstanceType": "one-time",
                        "InstanceInterruptionBehavior": "terminate",
                    },
                },
                InstanceInitiatedShutdownBehavior="terminate",
                ClientToken=client_token,
                TagSpecifications=[
                    {
                        "ResourceType": "instance",
                        "Tags": [{"Key": "Name", "Value": f"covex-llama8-step1-{manifest['run_id']}"}],
                    }
                ],
                UserData=payload_text,
            )
            inst_id = resp["Instances"][0]["InstanceId"]
            info = {
                "instance_id": inst_id,
                "region": REGION,
                "az": az,
                "subnet_id": subnet_id,
                "spot_quote_usd_per_hour": quote,
                "max_spot_bid_usd_per_hour": MAX_SPOT_BID,
                "wall_limit_seconds": WALL_LIMIT_SECONDS,
                "s3_prefix": f"{manifest['s3_root']}/{inst_id}/",
                "run_id": manifest["run_id"],
                "covex_commit": manifest["covex_commit"],
                "nki_fixed_commit": manifest["nki_fixed_commit"],
            }
            (out_dir / "launch.json").write_text(json.dumps(info, indent=2) + "\n")
            print(json.dumps(info, indent=2), flush=True)
            return info
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            last_err = exc
            if code in ("InsufficientInstanceCapacity", "MaxSpotInstanceCountExceeded"):
                print(f"[aws] {az} rejected ({code}), trying next AZ", flush=True)
                continue
            raise
    raise RuntimeError(f"All AZs rejected RunInstances: {last_err}")


def main() -> int:
    default_root = Path("/Users/covex/Downloads/antigravitytest")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Bundle & validate locally without AWS/GitHub calls")
    mode.add_argument("--go", action="store_true", help="Verify GitHub sync and launch ONE Spot instance")
    parser.add_argument("--covex-repo", type=Path, default=default_root / "covex-neuron")
    parser.add_argument("--nki-repo", type=Path, default=default_root / "nki-library")
    parser.add_argument("--step1-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out-base", type=Path, default=default_root / "step1" / "staged")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.out_base / run_id).resolve()
    staged = stage_bundle(
        out_dir=out_dir,
        run_id=run_id,
        covex_repo=args.covex_repo.resolve(),
        nki_repo=args.nki_repo.resolve(),
        step1_dir=args.step1_dir.resolve(),
    )
    print(f"[staged] {out_dir} source_sha={staged['manifest']['source_sha256'][:12]}", flush=True)

    if args.dry_run:
        print("[dry-run] Validated bundle, manifest, and payload.sh syntax cleanly (no GitHub/AWS calls).")
        return 0

    _check_github_sync(
        args.covex_repo.resolve(),
        staged["manifest"]["covex_commit"],
        args.nki_repo.resolve(),
        staged["manifest"]["nki_fixed_commit"],
    )
    launch_aws(staged, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
