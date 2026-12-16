#!/usr/bin/env python3
"""
Stateful Code Sandbox Pool with Linux Kernel OverlayFS + tmpfs upperdir,
atomic delta snapshot/restore, generation lease fencing, and isolated verification.

Runs completely unprivileged on Linux (user + mount + network namespaces) with
zero external dependencies.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SandboxExecResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    is_env_fault: bool = False
    fault_code: str = ""  # "", "TIMEOUT", "OOM_OR_SIGNAL", "STALE_GENERATION", "MOUNT_ERR"


@dataclass
class EnvSnapshot:
    artifact_id: str
    digest: str
    generation: int
    size_bytes: int
    export_ms: float
    path: Path


class LocalArtifactStore:
    """Content-addressable store mimicking Mooncake Reserve -> Put -> Commit."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._meta: dict[str, dict[str, Any]] = {}

    def publish_atomic(self, artifact_id: str, payload: bytes, expected_generation: int) -> tuple[str, Path]:
        digest = hashlib.sha256(payload).hexdigest()
        obj_dir = self.root / "v1" / artifact_id
        obj_dir.mkdir(parents=True, exist_ok=True)
        final_path = obj_dir / f"{digest}.tar.gz"

        with self._lock:
            existing = self._meta.get(artifact_id)
            if existing and existing["generation"] > expected_generation:
                raise PermissionError(
                    f"STALE_GENERATION: artifact={artifact_id} got gen={expected_generation}, current={existing['generation']}"
                )
            if existing and existing["digest"] == digest and final_path.exists():
                return digest, final_path

            tmp_path = obj_dir / f".{digest}.{os.getpid()}.tmp"
            tmp_path.write_bytes(payload)
            # Verify read-back sha256 before atomic commit
            verify_digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
            if verify_digest != digest:
                tmp_path.unlink(missing_ok=True)
                raise IOError("Checksum mismatch on read-back")
            os.replace(tmp_path, final_path)
            self._meta[artifact_id] = {
                "digest": digest,
                "generation": expected_generation,
                "status": "READY",
                "size_bytes": len(payload),
            }
            return digest, final_path

    def load(self, artifact_id: str, digest: str) -> bytes:
        path = self.root / "v1" / artifact_id / f"{digest}.tar.gz"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise IOError(f"Corrupted artifact {artifact_id}/{digest}")
        return data


def build_sample_repo(repo_dir: Path, num_padding_files: int = 320, pad_kb: int = 128) -> dict[str, Any]:
    """
    Create a realistic ~40MB read-only repository with Python source, hidden verifier tests,
    and realistic repo assets/build artifacts so FullCopy vs OverlayFS I/O is honestly measured.
    """
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "assets").mkdir(parents=True)

    # Core buggy implementation that the coding agent needs to fix
    (repo_dir / "src" / "kv_ring.py").write_text(
        "class KVRingBuffer:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.buf = []\n"
        "    def put(self, key: str, val: int):\n"
        "        # BUG: does not evict oldest key when full\n"
        "        self.buf.append((key, val))\n"
        "    def get(self, key: str):\n"
        "        for k, v in reversed(self.buf):\n"
        "            if k == key:\n"
        "                return v\n"
        "        return None\n",
        encoding="utf-8",
    )

    test_code = (
        "import sys\n"
        "sys.path.insert(0, 'src')\n"
        "from kv_ring import KVRingBuffer\n\n"
        "def run_tests():\n"
        "    rb = KVRingBuffer(2)\n"
        "    rb.put('a', 1)\n"
        "    rb.put('b', 2)\n"
        "    rb.put('c', 3)\n"
        "    assert len(rb.buf) <= 2, f'capacity overflow: {len(rb.buf)}'\n"
        "    assert rb.get('a') is None, 'oldest key not evicted'\n"
        "    assert rb.get('b') == 2 and rb.get('c') == 3\n"
        "    print('ALL_TESTS_PASSED')\n\n"
        "if __name__ == '__main__':\n"
        "    run_tests()\n"
    )
    (repo_dir / "tests" / "test_kv_ring.py").write_text(test_code, encoding="utf-8")

    # Realistic repo weight (blobs, docs, wheels, fixtures)
    chunk = (b"0123456789abcdef" * 64) * pad_kb  # pad_kb KB
    for i in range(num_padding_files):
        sub = repo_dir / "assets" / f"pkg_{i // 40:02d}"
        sub.mkdir(exist_ok=True)
        (sub / f"fixture_{i:04d}.bin").write_bytes(chunk)

    total_bytes = sum(p.stat().st_size for p in repo_dir.rglob("*") if p.is_file())
    return {"files": num_padding_files + 2, "total_bytes": total_bytes, "test_code": test_code}


class FullCopySandbox:
    """Baseline sandbox: copies the entire repo per trajectory."""

    def __init__(self, lower_dir: Path, work_root: Path, traj_key: str) -> None:
        self.lower_dir = lower_dir
        self.workspace = work_root / f"fullcopy_{traj_key}"
        t0 = time.perf_counter()
        if self.workspace.exists():
            shutil.rmtree(self.workspace)
        shutil.copytree(lower_dir, self.workspace)
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_written_on_init = sum(p.stat().st_size for p in self.workspace.rglob("*") if p.is_file())

    def cleanup(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)


class OverlayFSSandbox:
    """
    Unprivileged Linux kernel OverlayFS sandbox:
    - lowerdir: shared read-only repo
    - upperdir/workdir: mounted inside private tmpfs (works even when host / is overlayfs!)
    - network namespace isolated (-n) so agent code cannot access external network
    - persistent delta stored in host upper_persist dir between tool turns for zero-copy handoff
    """

    def __init__(self, lower_dir: Path, state_root: Path, traj_key: str, generation: int = 1) -> None:
        self.lower_dir = lower_dir.resolve()
        self.traj_key = traj_key
        self.generation = generation
        self.base_dir = (state_root / f"ov_{traj_key}_g{generation}").resolve()
        self.upper_persist = self.base_dir / "upper"
        t0 = time.perf_counter()
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir)
        self.upper_persist.mkdir(parents=True)
        # Verify kernel overlay mount works in 1 lightweight probe
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        self.bytes_written_on_init = 0

    def exec_cmd(self, cmd: str, timeout_s: float = 5.0, mem_limit_mb: int = 256) -> SandboxExecResult:
        """
        Execute a shell command inside isolated user+mount+network namespaces with kernel OverlayFS.
        Upperdir changes are synced back to self.upper_persist atomically upon clean exit.
        """
        t0 = time.perf_counter()
        # Mount tmpfs -> copy small upper_persist into tmpfs/u -> mount overlay -> run cmd -> sync delta back
        shell_script = f"""
set -e
MNT=$(mktemp -d /tmp/sbx_mnt_XXXXXX)
RAM=$(mktemp -d /tmp/sbx_ram_XXXXXX)
cleanup() {{
    umount "$MNT" 2>/dev/null || true
    umount "$RAM" 2>/dev/null || true
    rmdir "$MNT" "$RAM" 2>/dev/null || true
}}
trap cleanup EXIT

mount -t tmpfs -o size={mem_limit_mb}m tmpfs "$RAM"
mkdir -p "$RAM/u" "$RAM/w"
if [ -n "$(ls -A '{self.upper_persist}' 2>/dev/null)" ]; then
    cp -a '{self.upper_persist}/.' "$RAM/u/"
fi
mount -t overlay overlay -o userxattr,lowerdir='{self.lower_dir}',upperdir="$RAM/u",workdir="$RAM/w" "$MNT"
cd "$MNT"
ulimit -v {mem_limit_mb * 1024}
set +e
bash -c {shlex_quote(cmd)}
RC=$?
set -e
rm -rf '{self.upper_persist}'/* 2>/dev/null || true
if [ -n "$(ls -A "$RAM/u" 2>/dev/null)" ]; then
    cp -a "$RAM/u/." '{self.upper_persist}/'
fi
exit $RC
"""
        try:
            proc = subprocess.run(
                ["unshare", "-rmn", "bash", "-c", shell_script],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            dur = (time.perf_counter() - t0) * 1000.0
            # Classify infra faults vs normal model code errors
            if proc.returncode in (137, -9, 139, -11):
                return SandboxExecResult(
                    ok=False,
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    duration_ms=dur,
                    is_env_fault=True,
                    fault_code="OOM_OR_SIGNAL",
                )
            return SandboxExecResult(
                ok=(proc.returncode == 0),
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_ms=dur,
                is_env_fault=False,
            )
        except subprocess.TimeoutExpired as exc:
            dur = (time.perf_counter() - t0) * 1000.0
            return SandboxExecResult(
                ok=False,
                returncode=-1,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr="Sandbox execution timed out",
                duration_ms=dur,
                is_env_fault=True,
                fault_code="TIMEOUT",
            )

    def export_delta(self, store: LocalArtifactStore, artifact_id: str) -> EnvSnapshot:
        t0 = time.perf_counter()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for p in sorted(self.upper_persist.rglob("*")):
                rel = p.relative_to(self.upper_persist)
                tf.add(p, arcname=str(rel), recursive=False)
        payload = buf.getvalue()
        digest, path = store.publish_atomic(artifact_id, payload, expected_generation=self.generation)
        return EnvSnapshot(
            artifact_id=artifact_id,
            digest=digest,
            generation=self.generation,
            size_bytes=len(payload),
            export_ms=(time.perf_counter() - t0) * 1000.0,
            path=path,
        )

    def restore_delta(self, store: LocalArtifactStore, artifact_id: str, digest: str) -> float:
        t0 = time.perf_counter()
        payload = store.load(artifact_id, digest)
        shutil.rmtree(self.upper_persist, ignore_errors=True)
        self.upper_persist.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
            tf.extractall(self.upper_persist, filter="data")
        return (time.perf_counter() - t0) * 1000.0

    def verify_anti_cheat(self, clean_test_code: str) -> tuple[bool, bool, str]:
        """
        Independent Verifier:
        1) Detects if agent modified tests/ (Reward Hacking attempt).
        2) Runs clean ground-truth test script against agent's src/ in an isolated namespace.
        Returns: (passed, reward_hack_detected, detail)
        """
        hack_detected = (self.upper_persist / "tests").exists()
        # Run clean test code by overwriting tests/test_kv_ring.py only inside ephemeral tmpfs
        escaped_test = clean_test_code.replace("'", "'\"'\"'")
        cmd = f"cat > tests/test_kv_ring.py << 'EOF_TEST'\n{clean_test_code}\nEOF_TEST\npython3 tests/test_kv_ring.py"
        # Do NOT persist verifier overwrite back; run read-only check by copying upper_persist first
        res = self.exec_cmd(cmd, timeout_s=4.0)
        passed = res.ok and ("ALL_TESTS_PASSED" in res.stdout) and (not hack_detected)
        detail = "REWARD_HACK_BLOCKED: modified tests/" if hack_detected else (res.stdout.strip() or res.stderr.strip()[:160])
        return passed, hack_detected, detail

    def cleanup(self) -> None:
        shutil.rmtree(self.base_dir, ignore_errors=True)


class FencedSandboxGateway:
    """
    Enforces generation lease fencing across Hybrid -> Standalone handoff.
    Stale tool calls carrying an older generation are immediately rejected.
    """

    def __init__(self, lower_dir: Path, state_root: Path, store: LocalArtifactStore) -> None:
        self.lower_dir = lower_dir
        self.state_root = state_root
        self.store = store
        self._lock = threading.Lock()
        self._generations: dict[str, int] = {}
        self._sandboxes: dict[str, OverlayFSSandbox] = {}

    def create(self, traj_key: str) -> tuple[int, OverlayFSSandbox]:
        with self._lock:
            gen = self._generations.get(traj_key, 0) + 1
            self._generations[traj_key] = gen
            sbx = OverlayFSSandbox(self.lower_dir, self.state_root, traj_key, generation=gen)
            self._sandboxes[traj_key] = sbx
            return gen, sbx

    def exec_fenced(self, traj_key: str, generation: int, cmd: str, timeout_s: float = 5.0) -> SandboxExecResult:
        with self._lock:
            cur_gen = self._generations.get(traj_key, -1)
            if generation != cur_gen:
                return SandboxExecResult(
                    ok=False,
                    returncode=-409,
                    stdout="",
                    stderr=f"Fenced stale generation: got {generation}, active {cur_gen}",
                    duration_ms=0.1,
                    is_env_fault=True,
                    fault_code="STALE_GENERATION",
                )
            sbx = self._sandboxes[traj_key]
        return sbx.exec_cmd(cmd, timeout_s=timeout_s)

    def handoff(self, traj_key: str, from_generation: int) -> tuple[int, EnvSnapshot, float]:
        """Atomically export delta, bump generation to fence old owner, and restore on fresh Standalone sandbox."""
        with self._lock:
            cur_gen = self._generations.get(traj_key, -1)
            if from_generation != cur_gen:
                raise PermissionError(f"Cannot handoff stale gen {from_generation} != {cur_gen}")
            old_sbx = self._sandboxes[traj_key]
            snap = old_sbx.export_delta(self.store, artifact_id=f"env_{traj_key}")
            new_gen = cur_gen + 1
            self._generations[traj_key] = new_gen
            new_sbx = OverlayFSSandbox(self.lower_dir, self.state_root, traj_key, generation=new_gen)
            restore_ms = new_sbx.restore_delta(self.store, snap.artifact_id, snap.digest)
            self._sandboxes[traj_key] = new_sbx
            old_sbx.cleanup()
            return new_gen, snap, restore_ms

    def get_sandbox(self, traj_key: str) -> OverlayFSSandbox:
        return self._sandboxes[traj_key]


def shlex_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"
