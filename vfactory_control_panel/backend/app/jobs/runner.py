"""Subprocess-based background job runner with bounded concurrency and timeouts.

Jobs are submitted to a bounded `ThreadPoolExecutor` (size =
`settings.job_max_concurrency`, default 1). Each worker:

1. Looks up the job row in the DB to resolve its per-type timeout.
2. Launches the subprocess in a **new session/process group** so the
   whole tree can be signalled together (ComfyUI spawns children that
   otherwise get orphaned on timeout/cancel).
3. Waits on `proc.wait(timeout=...)`.
4. On timeout: escalates SIGTERM → wait(grace) → SIGKILL via the
   process-group-aware `_terminate_escalate` helper.
5. Writes the terminal DB state:
   - Normal exit / non-timeout failure: delegated to the `on_finished`
     callback passed by `job_service.create_and_launch_job`, which
     sets status="finished" / "failed".
   - Timeout: runner writes `status="timeout"` directly, bypassing
     `on_finished`. This is the only way to set the new "timeout"
     status without touching `job_service.py` (the callback signature
     is fixed as `(job_id, exit_code)` and can't disambiguate).

State tracking:
- `_active`: jobs whose subprocess is currently running.
- `_pending`: jobs submitted to the executor but not yet picked up by
  a worker (i.e. waiting for a concurrency slot).
"""
import datetime
import logging
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

from ..config import settings

logger = logging.getLogger(__name__)


class _ActiveJob:
    def __init__(self, job_id: int, proc: subprocess.Popen):
        self.job_id = job_id
        self.proc = proc


class JobRunner:
    def __init__(self, max_workers: Optional[int] = None) -> None:
        self._active: Dict[int, _ActiveJob] = {}
        self._pending: Set[int] = set()
        self._lock = threading.Lock()
        # max_workers=0 would be rejected by ThreadPoolExecutor; coerce to 1.
        workers = max_workers if max_workers is not None else settings.job_max_concurrency
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, workers),
            thread_name_prefix="vfj",
        )

    # ── Public API ──────────────────────────────────────────────────

    def launch(
        self,
        job_id: int,
        command: List[str],
        log_path: str,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        on_started: Optional[Callable[[int, int], None]] = None,
        on_finished: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Queue a job for execution by the worker pool.

        Returns immediately. The job runs as soon as a worker slot is
        free (instantly if concurrency headroom exists, otherwise when
        an earlier job finishes). The `job_type` used to resolve the
        timeout is read from the DB by the worker at run time, not
        passed through here — this keeps the call-site signature
        unchanged for `job_service.py`.
        """
        with self._lock:
            self._pending.add(job_id)

        try:
            self._executor.submit(
                self._run,
                job_id=job_id,
                command=command,
                log_path=log_path,
                cwd=cwd,
                env=env,
                on_started=on_started,
                on_finished=on_finished,
            )
        except RuntimeError:
            # Executor was shut down between entering launch() and submit().
            with self._lock:
                self._pending.discard(job_id)
            raise

    def cancel(self, job_id: int) -> bool:
        """Politely terminate a running job's process group."""
        with self._lock:
            active = self._active.get(job_id)
        if active:
            self._terminate(active.proc)
            return True
        return False

    def is_running(self, job_id: int) -> bool:
        with self._lock:
            return job_id in self._active

    def is_pending(self, job_id: int) -> bool:
        """True if the job has been submitted but hasn't started running yet."""
        with self._lock:
            return job_id in self._pending

    def active_job_ids(self) -> List[int]:
        with self._lock:
            return list(self._active.keys())

    def pending_job_ids(self) -> List[int]:
        """Return job IDs submitted to the executor but not yet running."""
        with self._lock:
            return list(self._pending)

    def wait_all(self, timeout: float = 30.0) -> None:
        """Block until active + pending sets are both empty, or timeout."""
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if not self._active and not self._pending:
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.5, remaining))

    def shutdown(self, timeout: float = 30.0) -> None:
        """Terminate active jobs, drain pending, tear down the executor.

        Behaviour matches the previous implementation: SIGTERM all active
        processes, wait up to `timeout` seconds (in aggregate) for them
        to exit, then SIGKILL any stragglers. Afterwards the executor is
        shut down with `cancel_futures=True` so any still-pending jobs
        (which never started) are dropped cleanly.
        """
        with self._lock:
            active_jobs = list(self._active.values())

        if active_jobs:
            # Phase 1: send SIGTERM to every process group, in parallel.
            for aj in active_jobs:
                self._terminate(aj.proc)
            logger.info("Sent SIGTERM to %d active job(s)", len(active_jobs))

            # Phase 2: wait in aggregate up to `timeout` seconds.
            deadline = time.monotonic() + timeout
            for aj in active_jobs:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    aj.proc.wait(timeout=max(0.0, remaining))
                except subprocess.TimeoutExpired:
                    pass

            # Phase 3: force-kill any stragglers still in _active.
            with self._lock:
                stragglers = list(self._active.values())
            for aj in stragglers:
                self._kill(aj.proc)
                try:
                    aj.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
                logger.warning("Force-killed job %d (pid %d)", aj.job_id, aj.proc.pid)

        # Drain the executor: cancel queued futures, wait for workers to finish.
        self._executor.shutdown(wait=True, cancel_futures=True)

    # ── Internal: process signalling (process-group aware) ─────────

    def _terminate(self, proc: subprocess.Popen) -> None:
        """Send SIGTERM to the child's process group.

        Falls back to `proc.terminate()` if the process group lookup
        fails (e.g. the child already exited or wasn't started in a
        new session). This matters because vfactory CLI spawns ComfyUI
        children: signalling only the leader would leave the children
        holding GPU memory.
        """
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass

    def _kill(self, proc: subprocess.Popen) -> None:
        """Send SIGKILL to the child's process group (see `_terminate`)."""
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass

    def _terminate_escalate(
        self,
        proc: subprocess.Popen,
        grace: float,
        log_file=None,
    ) -> int:
        """SIGTERM → wait(grace) → SIGKILL escalation. Returns the exit code."""
        self._terminate(proc)
        try:
            return proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            if log_file is not None:
                try:
                    log_file.write(
                        f"[panel] Process did not exit within {grace}s — sending SIGKILL\n"
                    )
                    log_file.flush()
                except Exception:
                    pass
            self._kill(proc)
            try:
                return proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.error("Process %d unkillable after SIGKILL", proc.pid)
                return -1

    # ── Internal: DB lookups ────────────────────────────────────────

    def _resolve_timeout(self, job_id: int) -> int:
        """Look up the job row and return its configured timeout in seconds.

        Done inside the worker thread (not in launch()) so the call-site
        signature in job_service.py doesn't need to change. Falls back
        to `settings.job_timeout_default` if the lookup fails.
        """
        try:
            from ..db import get_session
            from ..models import Job
            s = get_session()
            try:
                j = s.query(Job).filter(Job.id == job_id).first()
                if j and j.job_type:
                    return settings.job_timeout_for(j.job_type)
            finally:
                s.close()
        except Exception:
            logger.warning(
                "Failed to resolve timeout for job %d; using default %ds",
                job_id,
                settings.job_timeout_default,
                exc_info=True,
            )
        return settings.job_timeout_default

    def _mark_job_timed_out(self, job_id: int, exit_code: int) -> None:
        """Stamp status='timeout' directly on the job row.

        Bypasses the `on_finished` callback for timed-out jobs because
        that callback (in job_service.py) can only distinguish success
        from failure, not timeout. The fields written here are the same
        subset `_on_finished` writes: status, finished_at, exit_code.
        """
        try:
            from ..db import get_session
            from ..models import Job
            s = get_session()
            try:
                j = s.query(Job).filter(Job.id == job_id).first()
                if j:
                    j.status = "timeout"
                    j.finished_at = datetime.datetime.now(datetime.UTC)
                    j.exit_code = exit_code
                    s.commit()
                else:
                    logger.warning("Timed-out job %d not found in DB", job_id)
            except Exception:
                logger.error("Failed to mark job %d as timed out", job_id, exc_info=True)
                s.rollback()
            finally:
                s.close()
        except Exception:
            logger.error(
                "Failed to open DB session for timeout marker (job %d)",
                job_id,
                exc_info=True,
            )

    # ── Internal: the worker body ──────────────────────────────────

    def _run(
        self,
        job_id: int,
        command: List[str],
        log_path: str,
        cwd: Optional[str],
        env: Optional[Dict[str, str]],
        on_started: Optional[Callable[[int, int], None]],
        on_finished: Optional[Callable[[int, int], None]],
    ) -> None:
        # Picked up by a worker — move from pending to (eventually) active.
        with self._lock:
            self._pending.discard(job_id)

        timeout_seconds = self._resolve_timeout(job_id)
        grace_seconds = settings.job_terminate_grace_seconds

        log_file_path = Path(log_path)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        exit_code = -1
        timed_out = False

        try:
            with open(log_file_path, "w", buffering=1) as lf:
                lf.write(
                    f"[panel] Job {job_id} started at "
                    f"{datetime.datetime.now(datetime.UTC).isoformat()}\n"
                )
                lf.write(f"[panel] Command: {' '.join(command)}\n")
                lf.write(f"[panel] CWD: {cwd}\n")
                lf.write(f"[panel] Timeout: {timeout_seconds}s\n\n")
                lf.flush()

                # start_new_session=True puts the child in its own process
                # group so _terminate / _kill can signal the whole subtree
                # (vfactory CLI spawns ComfyUI children we need to reap too).
                proc = subprocess.Popen(
                    command,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    cwd=cwd,
                    env=env,
                    text=True,
                    start_new_session=True,
                )

                with self._lock:
                    self._active[job_id] = _ActiveJob(job_id, proc)

                if on_started:
                    try:
                        on_started(job_id, proc.pid)
                    except Exception:
                        logger.warning(
                            "on_started callback failed for job %d", job_id, exc_info=True
                        )

                try:
                    exit_code = proc.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    lf.write(
                        f"\n[panel] TIMEOUT: job exceeded {timeout_seconds}s "
                        f"— sending SIGTERM\n"
                    )
                    lf.flush()
                    exit_code = self._terminate_escalate(
                        proc,
                        grace=grace_seconds,
                        log_file=lf,
                    )
                    lf.write(
                        f"[panel] Job terminated after timeout. Final exit code: {exit_code}\n"
                    )
                    lf.flush()

        except Exception as exc:
            logger.error("Job %d launch failed: %s", job_id, exc, exc_info=True)
            try:
                with open(log_file_path, "a") as lf:
                    lf.write(f"\n[panel] ERROR launching job: {exc}\n")
            except Exception:
                logger.warning("Could not write error to log file for job %d", job_id)
        finally:
            with self._lock:
                self._active.pop(job_id, None)

            if timed_out:
                # Bypass on_finished — write status='timeout' directly.
                self._mark_job_timed_out(job_id, exit_code)
            elif on_finished:
                try:
                    on_finished(job_id, exit_code)
                except Exception:
                    logger.warning(
                        "on_finished callback failed for job %d", job_id, exc_info=True
                    )


# Module-level singleton. Constructed lazily on import — max_workers
# reads from settings at construction time, so any .env override takes
# effect as long as settings is imported first.
job_runner = JobRunner()
