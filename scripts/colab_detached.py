#!/usr/bin/env python3
"""Run a remote Colab job detached from Jupyter WebSockets with auto-reconnect polling.

Only interacts with the explicitly configured session (--config / --session).
Never lists or unassigns any external Colab assignment.
"""

from __future__ import annotations

import argparse
import base64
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
    combined = (res.stdout + "\n" + res.stderr).lower()
    return res.returncode == 0 and "not found" not in combined and "no active sessions" not in combined


def _download_remote(config: Path, session: str, remote_path: str, local_path: Path, *, timeout: int = 25) -> bool:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
    res = subprocess.run(
        _colab_cmd(config, "download", "-s", session, remote_path, str(local_path)),
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    return res.returncode == 0 and local_path.exists()


def launch_and_watch(
    *,
    config: Path,
    session: str,
    script_path: Path | None,
    job_name: str,
    poll_interval_s: float = 20.0,
    max_wait_s: float = 1800.0,
    attach: bool = False,
    start_offset: int = 0,
) -> int:
    job_dir = f"/content/.ponder_jobs/{job_name}"
    if not attach:
        if script_path is None:
            raise ValueError("--script is required unless --attach is set")
        script_b64 = base64.b64encode(script_path.read_bytes()).decode("ascii")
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
log_file.write_text("", encoding="utf-8")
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

    offset = max(0, int(start_offset))
    t0 = time.monotonic()
    last_ping = t0
    consecutive_err = 0
    tmp_log = Path(f"/tmp/colab_detached_{session}_{job_name}.log")
    tmp_rc = Path(f"/tmp/colab_detached_{session}_{job_name}.rc")

    while True:
        if time.monotonic() - last_ping >= 180.0:
            try:
                _run_exec(config, session, "print('ok')", timeout=20)
            except subprocess.TimeoutExpired:
                pass
            last_ping = time.monotonic()

        tmp_log.unlink(missing_ok=True)
        tmp_rc.unlink(missing_ok=True)
        try:
            log_ok = _download_remote(config, session, f"{job_dir}/job.log", tmp_log, timeout=30)
        except subprocess.TimeoutExpired:
            log_ok = False

        if not log_ok:
            consecutive_err += 1
            if not _session_alive(config, session):
                print(
                    f"[colab_detached] session {session!r} was terminated server-side (no longer in Colab assignments).",
                    flush=True,
                )
                return 3
            print(f"[colab_detached] transient HTTP log poll error #{consecutive_err}; session still alive.", flush=True)
            if consecutive_err >= 5:
                print("[colab_detached] too many consecutive poll failures.", flush=True)
                return 4
            time.sleep(min(poll_interval_s, 10.0))
            continue

        consecutive_err = 0
        data = tmp_log.read_bytes()
        if len(data) > offset:
            print(data[offset:].decode("utf-8", errors="replace"), end="", flush=True)
            offset = len(data)

        try:
            rc_ok = _download_remote(config, session, f"{job_dir}/job.rc", tmp_rc, timeout=20)
        except subprocess.TimeoutExpired:
            rc_ok = False

        if rc_ok:
            raw_rc = tmp_rc.read_text(encoding="utf-8", errors="replace").strip()
            if raw_rc:
                rc = int(raw_rc)
                print(f"[colab_detached] job {job_name!r} finished with rc={rc}", flush=True)
                return rc

        if time.monotonic() - t0 > max_wait_s:
            print(
                f"[colab_detached] watch budget ({max_wait_s:.0f}s) reached at offset={offset}; job still running.",
                flush=True,
            )
            return 10

        time.sleep(poll_interval_s)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run a Python script detached on a Colab session with auto-reconnect polling.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--script", type=Path, default=None)
    p.add_argument("--job-name", default="job")
    p.add_argument("--attach", action="store_true")
    p.add_argument("--offset", type=int, default=0)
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
        attach=args.attach,
        start_offset=args.offset,
    )


if __name__ == "__main__":
    raise SystemExit(main())
