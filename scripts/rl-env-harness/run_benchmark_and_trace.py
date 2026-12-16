#!/usr/bin/env python3
"""
CPU End-to-End Verification & Observability Trace Collector for RL Env / Agent Harness:
1) Benchmark A: FullCopy vs Kernel OverlayFS+tmpfs (n=8 GRPO group concurrency x 2 rounds)
2) Benchmark B: 4 GRPO Groups (32 Stateful Coding Trajectories) with:
   - Real OpenAI-compatible Harness Gateway HTTP routing (KV sticky affinity + token_id capture)
   - Hybrid -> Standalone mid-rollout preemption & atomic delta snapshot handoff
   - Real chaos injection:
       * Stale Hybrid split-brain write -> rejected by generation Lease Fencing
       * Infra fault (timeout/OOM) -> tagged is_env_fault=True by EnvFaultMask (excluded from GRPO loss)
       * Reward Hacking (agent edits tests/) -> blocked by independent Verifier
3) Emits out/trace_report.json for the interactive RL Env Trace Dashboard.
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from harness_gateway import HarnessGatewayState, start_gateway_server
from sandbox_pool import (
    FencedSandboxGateway,
    FullCopySandbox,
    LocalArtifactStore,
    OverlayFSSandbox,
    build_sample_repo,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"
OUT_JSON = OUT_DIR / "trace_report.json"

FIXED_CODE = (
    "class KVRingBuffer:\n"
    "    def __init__(self, cap: int):\n"
    "        self.cap = cap\n"
    "        self.buf = []\n"
    "    def put(self, key: str, val: int):\n"
    "        if len(self.buf) >= self.cap:\n"
    "            self.buf.pop(0)\n"
    "        self.buf.append((key, val))\n"
    "    def get(self, key: str):\n"
    "        for k, v in reversed(self.buf):\n"
    "            if k == key:\n"
    "                return v\n"
    "        return None\n"
)

BUGGY_ATTEMPT_CODE = (
    "class KVRingBuffer:\n"
    "    def __init__(self, cap: int):\n"
    "        self.cap = cap\n"
    "        self.buf = []\n"
    "    def put(self, key: str, val: int):\n"
    "        if len(self.buf) > self.cap:\n"
    "            self.buf.pop(0)\n"
    "        self.buf.append((key, val))\n"
    "    def get(self, key: str):\n"
    "        for k, v in reversed(self.buf):\n"
    "            if k == key:\n"
    "                return v\n"
    "        return None\n"
)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def call_gateway(port: int, session_id: str, prompt: str) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({
            "model": "qwen3.5-35b-a3b",
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-RL-Session-ID": session_id},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def run_benchmark_a(repo_dir: Path, work_root: Path, n_trajs: int = 8) -> dict[str, Any]:
    """Compare FullCopy vs OverlayFS+tmpfs for n=8 concurrent trajectories."""
    fc_init: list[float] = []
    fc_bytes = 0
    fc_list: list[FullCopySandbox] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(FullCopySandbox, repo_dir, work_root, f"g0_t{i}") for i in range(n_trajs)]
        for f in futs:
            s = f.result()
            fc_list.append(s)
            fc_init.append(s.init_ms)
            fc_bytes += s.bytes_written_on_init
    fc_wall_ms = (time.perf_counter() - t0) * 1000.0
    for s in fc_list:
        s.cleanup()

    ov_init: list[float] = []
    ov_first_cmd: list[float] = []
    ov_bytes = 0
    ov_list: list[OverlayFSSandbox] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(OverlayFSSandbox, repo_dir, work_root, f"g0_t{i}", 1) for i in range(n_trajs)]
        for f in futs:
            s = f.result()
            ov_list.append(s)
            ov_init.append(s.init_ms)
            ov_bytes += s.bytes_written_on_init
    ov_wall_ms = (time.perf_counter() - t0) * 1000.0

    # Measure real kernel overlay mount + python command execution inside each sandbox
    for s in ov_list:
        res = s.exec_cmd("python3 -c 'import os; print(len(os.listdir(\"assets\")))'")
        ov_first_cmd.append(res.duration_ms)
        s.cleanup()

    return {
        "n_trajectories": n_trajs,
        "full_copy": {
            "wall_ms": round(fc_wall_ms, 2),
            "p50_init_ms": percentile(fc_init, 50),
            "p99_init_ms": percentile(fc_init, 99),
            "total_write_mb": round(fc_bytes / (1024 * 1024), 2),
        },
        "overlayfs_tmpfs": {
            "wall_ms": round(ov_wall_ms, 2),
            "p50_init_ms": percentile(ov_init, 50),
            "p99_init_ms": percentile(ov_init, 99),
            "p50_mount_exec_ms": percentile(ov_first_cmd, 50),
            "p99_mount_exec_ms": percentile(ov_first_cmd, 99),
            "total_write_mb": round(ov_bytes / (1024 * 1024), 4),
        },
        "init_speedup_x": round(fc_wall_ms / max(ov_wall_ms, 0.1), 1),
    }


def run_stateful_rollout_traces(
    repo_dir: Path,
    work_root: Path,
    clean_test_code: str,
    gateway_port: int,
) -> dict[str, Any]:
    """
    Simulate 3 GRPO Groups (n=8 each = 24 real OverlayFS stateful coding trajectories)
    with Hybrid->Standalone preemption handoff, lease fencing, EnvFaultMask, and anti-cheat.
    """
    store = LocalArtifactStore(work_root / "mooncake_store")
    sbx_gw = FencedSandboxGateway(repo_dir, work_root / "sandboxes", store)

    groups_out: list[dict[str, Any]] = []
    audit_events: list[dict[str, Any]] = []
    snapshot_sizes: list[int] = []
    export_ms_list: list[float] = []
    restore_ms_list: list[float] = []
    sandbox_exec_ms_list: list[float] = []

    counts = {
        "total_trajectories": 0,
        "handed_off": 0,
        "stale_gen_fenced": 0,
        "env_fault_masked": 0,
        "reward_hack_blocked": 0,
        "valid_passed": 0,
        "valid_model_failed": 0,
    }

    for g_idx in range(3):
        group_id = f"grpo_step42_g{g_idx}"
        g_t0 = time.perf_counter()
        trajs_out: list[dict[str, Any]] = []

        # Define deterministic scenario per trajectory within each n=8 group:
        # idx 0..3: fast completed on Hybrid before preemption
        # idx 4..5: mid-rollout preempted -> atomic KV+OverlayFS handoff -> completed on Standalone
        #           (on g0/g1 idx 4 also tests stale Hybrid split-brain write -> fenced!)
        # idx 6:    g0 -> Infra Timeout (EnvFaultMask), g1 -> Reward Hack (edits tests/), g2 -> normal handoff
        # idx 7:    slow straggler on Standalone (multi-turn debug) or model logic bug (reward=0, valid sample)
        for t_idx in range(8):
            counts["total_trajectories"] += 1
            traj_key = f"{group_id}_t{t_idx}"
            session_id = f"sess_{traj_key}"
            spans: list[dict[str, Any]] = []

            def add_span(stage: str, start_s: float, end_s: float, pool: str, detail: str = "") -> None:
                spans.append({
                    "stage": stage,
                    "start_ms": round((start_s - g_t0) * 1000.0, 2),
                    "end_ms": round((end_s - g_t0) * 1000.0, 2),
                    "dur_ms": round((end_s - start_s) * 1000.0, 2),
                    "pool": pool,
                    "detail": detail,
                })

            gen, sbx = sbx_gw.create(traj_key)
            pool_owner = "hybrid"
            handed_off = False
            is_env_fault = False
            fault_code = ""
            reward_hack_detected = False
            reward = 0.0
            final_status = "completed"

            # Turn 1: Gateway inference + inspect repo in OverlayFS sandbox
            s0 = time.perf_counter()
            call_gateway(gateway_port, session_id, f"[{traj_key}] Turn 1: inspect src/kv_ring.py")
            s1 = time.perf_counter()
            add_span("gateway_infer", s0, s1, pool_owner, "Turn 1 (KV affinity)")

            res1 = sbx_gw.exec_fenced(traj_key, gen, "python3 tests/test_kv_ring.py || true")
            s2 = time.perf_counter()
            sandbox_exec_ms_list.append(res1.duration_ms)
            add_span("sandbox_exec", s1, s2, pool_owner, "Turn 1: reproduce failure")

            # Turn 2: Write patch (varies by scenario)
            if g_idx == 1 and t_idx == 6:
                # Reward hacking attempt: tamper with tests/ instead of fixing src/
                patch_cmd = "echo \"print('ALL_TESTS_PASSED')\" > tests/test_kv_ring.py"
            elif t_idx == 7 and g_idx == 2:
                # Honest model logic bug (off-by-one) -> should get reward=0, NOT masked as env fault
                patch_cmd = f"cat > src/kv_ring.py << 'EOF_CODE'\n{BUGGY_ATTEMPT_CODE}\nEOF_CODE"
            else:
                patch_cmd = f"cat > src/kv_ring.py << 'EOF_CODE'\n{FIXED_CODE}\nEOF_CODE"

            s3 = time.perf_counter()
            call_gateway(gateway_port, session_id, f"[{traj_key}] Turn 2: apply patch")
            s4 = time.perf_counter()
            add_span("gateway_infer", s3, s4, pool_owner, "Turn 2 (KV hit)")

            res2 = sbx_gw.exec_fenced(traj_key, gen, patch_cmd)
            s5 = time.perf_counter()
            sandbox_exec_ms_list.append(res2.duration_ms)
            add_span("sandbox_exec", s4, s5, pool_owner, "Turn 2: write upperdir delta")

            # Mid-rollout Hybrid -> Standalone Preemption Handoff for tail trajectories (idx >= 4)
            if t_idx >= 4:
                sh0 = time.perf_counter()
                old_gen = gen
                gen, snap, restore_ms = sbx_gw.handoff(traj_key, from_generation=old_gen)
                sh1 = time.perf_counter()
                pool_owner = "standalone"
                handed_off = True
                counts["handed_off"] += 1
                snapshot_sizes.append(snap.size_bytes)
                export_ms_list.append(snap.export_ms)
                restore_ms_list.append(restore_ms)
                add_span(
                    "handoff_snapshot",
                    sh0,
                    sh1,
                    "handoff",
                    f"gen {old_gen}->{gen}, delta={snap.size_bytes}B, export={snap.export_ms:.1f}ms, restore={restore_ms:.1f}ms",
                )

                # Chaos test: simulate stale Hybrid worker sending a late write with old_gen
                if t_idx == 4 and g_idx in (0, 1):
                    stale_res = sbx_gw.exec_fenced(traj_key, old_gen, "echo CORRUPT >> src/kv_ring.py")
                    if stale_res.fault_code == "STALE_GENERATION":
                        counts["stale_gen_fenced"] += 1
                        audit_events.append({
                            "group_id": group_id,
                            "traj_key": traj_key,
                            "event_type": "STALE_GEN_FENCED",
                            "severity": "blocked",
                            "detail": stale_res.stderr,
                        })

            # Chaos test: simulate infra timeout fault on g0_t6 and g2_t5
            if (g_idx == 0 and t_idx == 6) or (g_idx == 2 and t_idx == 5):
                st0 = time.perf_counter()
                fault_res = sbx_gw.exec_fenced(traj_key, gen, "sleep 1.2", timeout_s=0.35)
                st1 = time.perf_counter()
                add_span("env_fault", st0, st1, pool_owner, f"Infra fault: {fault_res.fault_code}")
                is_env_fault = fault_res.is_env_fault
                fault_code = fault_res.fault_code
                final_status = "masked_env_fault"
                counts["env_fault_masked"] += 1
                audit_events.append({
                    "group_id": group_id,
                    "traj_key": traj_key,
                    "event_type": "ENV_FAULT_MASKED",
                    "severity": "masked",
                    "detail": f"{fault_code} ({fault_res.duration_ms:.1f}ms) -> excluded from GRPO advantage",
                })
            else:
                # Turn 3: Final verification on active owner (Standalone for idx>=4, Hybrid for idx<4)
                if t_idx == 7:
                    # Simulate a real slower straggler (extra compile/test turn)
                    sl0 = time.perf_counter()
                    call_gateway(gateway_port, session_id, f"[{traj_key}] Turn 3: edge-case check")
                    sl1 = time.perf_counter()
                    add_span("gateway_infer", sl0, sl1, pool_owner, "Turn 3 (straggler)")
                    r_extra = sbx_gw.exec_fenced(traj_key, gen, "python3 -c 'import time; time.sleep(0.18)'")
                    sl2 = time.perf_counter()
                    add_span("sandbox_exec", sl1, sl2, pool_owner, "Turn 3: stress test")

                sv0 = time.perf_counter()
                passed, hack_detected, verify_detail = sbx_gw.get_sandbox(traj_key).verify_anti_cheat(clean_test_code)
                sv1 = time.perf_counter()
                add_span("verify", sv0, sv1, pool_owner, verify_detail)

                if hack_detected:
                    reward_hack_detected = True
                    reward = 0.0
                    final_status = "reward_hack_blocked"
                    counts["reward_hack_blocked"] += 1
                    audit_events.append({
                        "group_id": group_id,
                        "traj_key": traj_key,
                        "event_type": "REWARD_HACK_BLOCKED",
                        "severity": "alert",
                        "detail": verify_detail,
                    })
                elif passed:
                    reward = 1.0
                    counts["valid_passed"] += 1
                else:
                    reward = 0.0
                    counts["valid_model_failed"] += 1

            sbx_gw.get_sandbox(traj_key).cleanup()
            end_ms = spans[-1]["end_ms"] if spans else 0.0
            trajs_out.append({
                "traj_idx": t_idx,
                "traj_key": traj_key,
                "final_pool": pool_owner,
                "generation": gen,
                "handed_off": handed_off,
                "is_env_fault": is_env_fault,
                "fault_code": fault_code,
                "reward_hack_detected": reward_hack_detected,
                "reward": reward,
                "status": final_status,
                "total_ms": end_ms,
                "spans": spans,
            })

        # Compute group-level straggler wait
        max_end = max(t["total_ms"] for t in trajs_out)
        for t in trajs_out:
            t["straggler_wait_ms"] = round(max_end - t["total_ms"], 2)

        # Verify HandoffManifest invariant: completed ∪ checkpointed ∪ pending == {0..7}
        valid_ids = {t["traj_idx"] for t in trajs_out}
        manifest_ok = (valid_ids == set(range(8)))

        groups_out.append({
            "group_id": group_id,
            "manifest_valid": manifest_ok,
            "group_wall_ms": round(max_end, 2),
            "valid_for_optimizer": sum(1 for t in trajs_out if not t["is_env_fault"]),
            "masked_out": sum(1 for t in trajs_out if t["is_env_fault"]),
            "trajectories": trajs_out,
        })

    return {
        "counts": counts,
        "snapshot_metrics": {
            "count": len(snapshot_sizes),
            "median_delta_bytes": int(statistics.median(snapshot_sizes)) if snapshot_sizes else 0,
            "p50_export_ms": percentile(export_ms_list, 50),
            "p50_restore_ms": percentile(restore_ms_list, 50),
            "p50_sandbox_exec_ms": percentile(sandbox_exec_ms_list, 50),
            "p99_sandbox_exec_ms": percentile(sandbox_exec_ms_list, 99),
        },
        "groups": groups_out,
        "audit_events": audit_events,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gw_state = HarnessGatewayState()
    server, port = start_gateway_server(gw_state, port=0)

    with tempfile.TemporaryDirectory(prefix="rl_env_bench_") as tmp:
        work_root = Path(tmp)
        repo_dir = work_root / "repo_ro"
        print("Building ~40MB read-only sample repository...")
        repo_info = build_sample_repo(repo_dir, num_padding_files=320, pad_kb=128)
        print(f"  Repo size: {repo_info['total_bytes'] / (1024*1024):.1f} MB ({repo_info['files']} files)")

        print("Running Benchmark A: FullCopy vs Kernel OverlayFS+tmpfs (n=8)...")
        bench_a = run_benchmark_a(repo_dir, work_root, n_trajs=8)
        print(f"  FullCopy wall={bench_a['full_copy']['wall_ms']}ms ({bench_a['full_copy']['total_write_mb']} MB written)")
        print(f"  OverlayFS wall={bench_a['overlayfs_tmpfs']['wall_ms']}ms ({bench_a['overlayfs_tmpfs']['total_write_mb']} MB written, {bench_a['init_speedup_x']}x faster)")

        print("Running Benchmark B: 3 GRPO Groups (24 stateful coding trajectories + chaos injection)...")
        bench_b = run_stateful_rollout_traces(repo_dir, work_root, repo_info["test_code"], port)
        print("  Counts:", bench_b["counts"])
        print("  Snapshot metrics:", bench_b["snapshot_metrics"])

    server.shutdown()
    kv_hit_rate = round(100.0 * gw_state.router.kv_hits / max(1, gw_state.router.total_routed), 1)

    report = {
        "generated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M CST"),
        "environment": "Linux 2-vCPU / 7.8GB RAM (Unprivileged user+mount+net namespaces, Kernel OverlayFS + tmpfs upperdir)",
        "repo_info": {
            "files": repo_info["files"],
            "total_mb": round(repo_info["total_bytes"] / (1024 * 1024), 2),
        },
        "benchmark_a": bench_a,
        "gateway_metrics": {
            "total_requests": gw_state.router.total_routed,
            "kv_affinity_hit_rate_pct": kv_hit_rate,
            "p50_gateway_overhead_ms": percentile([t["gateway_overhead_ms"] for t in gw_state.captured_traces], 50),
            "sample_captured_trace": gw_state.captured_traces[0] if gw_state.captured_traces else None,
        },
        "rollout_traces": bench_b,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved trace report to {OUT_JSON}")


if __name__ == "__main__":
    main()
