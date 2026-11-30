#!/usr/bin/env python3
"""Run a remote Colab job detached from Jupyter WebSockets with auto-reconnect polling.

Only interacts with the explicitly configured session (--config / --session).
Never lists or unassigns any external Colab assignment.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _colab_cmd(config: Path, *args: str) -> list[str]:
    return ["colab", "--config", str(config), *args]


def _run_exec(config: Path, session: str, code: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
    return subprocess.run(
        _colab_cmd(config, "exec", "-s", session, "--timeout", str(timeout)),
        input=code,
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout + 20,
    )


def _session_alive(config: Path, session: str) -> bool:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
    res = subprocess.run(
        _colab_cmd(config, "status", "-s", session),
        text=True,
        capture_output=True,
        env=env,
        timeout=25,
    )
    return res.returncode == 0


def launch_and_watch(
    *,
    config: Path,
    session: str,
    script_path: Path,
    job_name: str,
    poll_interval_s: float = 15.0,
    max_wait_s: float = 1800.0,
) -> int:
    script_b64 = base64.b64encode(script_path.read_bytes()).decode("ascii")
    job_dir = f"/content/.ponder_jobs/{job_name}"
    launcher = f"""
import base64, os, pathlib, subprocess, sys
job_dir = pathlib.Path({job_dir!r})
job_dir.mkdir(parents=True, exist_ok=True)
script_file = job_dir / "run.py"
log_file = job_dir / "job.log"
rc_file = job_dir / "job.rc"
pid_file = job_dir / "job.pid"
for p in (log_file, rc_file, pid_file):
    if p.exists():
        p.unlink()
script_file.write_bytes(base64.b64decode({script_b64!r}))
wrapper = job_dir / "wrapper.sh"
wrapper.write_text(
    "#!/usr/bin/env bash\\n"
    "set -o pipefail\\n"
    "python3 -u " + str(script_file) + " > " + str(log_file) + " 2>&1\\n"
    "rc=$?\\n"
    "echo $rc > " + str(rc_file) + "\\n"
    "exit $rc\\n",
    encoding="utf-8",
)
wrapper.chmod(0o755)
proc = subprocess.Popen(
    ["bash", str(wrapper)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
pid_file.write_text(str(proc.pid), encoding="utf-8")
print(f"LAUNCHED pid={{proc.pid}}", flush=True)
"""
    res = _run_exec(config, session, launcher, timeout=45)
    if res.returncode != 0 or "LAUNCHED pid=" not in res.stdout:
        print(f"[colab_detached] launch failed (rc={res.returncode}): {res.stdout}\n{res.stderr}", flush=True)
        return 2
    print(f"[colab_detached] {res.stdout.strip()}", flush=True)

    offset = 0
    t0 = time.monotonic()
    consecutive_ws_err = 0

    while True:
        poll_code = f"""
import json, os, pathlib
job_dir = pathlib.Path({job_dir!r})
log_file = job_dir / "job.log"
rc_file = job_dir / "job.rc"
pid_file = job_dir / "job.pid"
offset = {offset}
chunk = ""
new_offset = offset
if log_file.exists():
    data = log_file.read_bytes()
    new_offset = len(data)
    if new_offset > offset:
        raw = data[offset:min(new_offset, offset + 65536)]
        chunk = raw.decode("utf-8", errors="replace")
        new_offset = offset + len(raw)
rc = int(rc_file.read_text().strip()) if rc_file.exists() else None
pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
alive = False
if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
print("POLL_JSON:" + json.dumps({{"offset": new_offset, "chunk": chunk, "rc": rc, "alive": alive}}), flush=True)
"""
        try:
            pres = _run_exec(config, session, poll_code, timeout=30)
        except subprocess.TimeoutExpired:
            pres = subprocess.CompletedProcess(args=[], returncode=124, stdout="", stderr="poll timeout")

        payload = None
        if pres.returncode == 0:
            for line in pres.stdout.splitlines():
                if line.startswith("POLL_JSON:"):
                    payload = json.loads(line[len("POLL_JSON:") :])
                    break

        if payload is None:
            consecutive_ws_err += 1
            print(
                f"[colab_detached] transient poll error #{consecutive_ws_err} (rc={pres.returncode}); checking session...",
                flush=True,
            )
            if not _session_alive(config, session):
                print(
                    f"[colab_detached] session {session!r} was terminated server-side (no longer in Colab assignments).",
                    flush=True,
                )
                return 3
            if consecutive_ws_err >= 5:
                print("[colab_detached] too many consecutive poll failures.", flush=True)
                return 4
            time.sleep(min(poll_interval_s, 10.0))
            continue

        consecutive_ws_err = 0
        offset = int(payload["offset"])
        if payload["chunk"]:
            print(payload["chunk"], end="", flush=True)

        if payload["rc"] is not None:
            rc = int(payload["rc"])
            print(f"[colab_detached] job {job_name!r} finished with rc={rc}", flush=True)
            return rc

        if not payload["alive"]:
            print(f"[colab_detached] job {job_name!r} exited without writing rc (possible OOM/SIGKILL).", flush=True)
            return 5

        if time.monotonic() - t0 > max_wait_s:
            print(f"[colab_detached] local watch budget ({max_wait_s:.0f}s) reached; job still running remotely.", flush=True)
            return 10

        time.sleep(poll_interval_s)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run a Python script detached on a Colab session with auto-reconnect polling.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--script", type=Path, required=True)
    p.add_argument("--job-name", default="job")
    p.add_argument("--poll-interval", type=float, default=15.0)
    p.add_argument("--max-wait", type=float, default=480.0)
    args = p.parse_args(argv)
    return launch_and_watch(
        config=args.config,
        session=args.session,
        script_path=args.script,
        job_name=args.job_name,
        poll_interval_s=args.poll_interval,
        max_wait_s=args.max_wait,
    )


if __name__ == "__main__":
    raise SystemExit(main())
