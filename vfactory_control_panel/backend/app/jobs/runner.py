"""Simple subprocess-based background job runner."""
import logging
import subprocess
import threading
import time
import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class _ActiveJob:
    def __init__(self, job_id: int, proc: subprocess.Popen):
        self.job_id = job_id
        self.proc = proc


class JobRunner:
    def __init__(self) -> None:
        self._active: Dict[int, _ActiveJob] = {}
        self._lock = threading.Lock()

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
        """Launch a job in a daemon background thread."""

        def _run() -> None:
            log_file_path = Path(log_path)
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            exit_code = -1
            try:
                with open(log_file_path, "w", buffering=1) as lf:
                    lf.write(f"[panel] Job {job_id} started at {datetime.datetime.utcnow().isoformat()}\n")
                    lf.write(f"[panel] Command: {' '.join(command)}\n")
                    lf.write(f"[panel] CWD: {cwd}\n\n")
                    lf.flush()

                    proc = subprocess.Popen(
                        command,
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        cwd=cwd,
                        env=env,
                        text=True,
                    )

                    with self._lock:
                        self._active[job_id] = _ActiveJob(job_id, proc)

                    if on_started:
                        try:
                            on_started(job_id, proc.pid)
                        except Exception:
                            logger.warning("on_started callback failed for job %d", job_id, exc_info=True)

                    exit_code = proc.wait()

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

                if on_finished:
                    try:
                        on_finished(job_id, exit_code)
                    except Exception:
                        logger.warning("on_finished callback failed for job %d", job_id, exc_info=True)

        t = threading.Thread(target=_run, daemon=True, name=f"vfj-{job_id}")
        t.start()

    def cancel(self, job_id: int) -> bool:
        with self._lock:
            active = self._active.get(job_id)
        if active:
            active.proc.terminate()
            return True
        return False

    def is_running(self, job_id: int) -> bool:
        with self._lock:
            return job_id in self._active

    def active_job_ids(self) -> List[int]:
        with self._lock:
            return list(self._active.keys())

    def wait_all(self, timeout: float = 30.0) -> None:
        """Block until all active jobs finish or *timeout* seconds elapse."""
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if not self._active:
                    return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.5, remaining))

    def shutdown(self, timeout: float = 30.0) -> None:
        """Terminate all active processes, wait up to *timeout*, then force-kill."""
        with self._lock:
            active_jobs = list(self._active.values())
        if not active_jobs:
            return

        # Terminate all
        for aj in active_jobs:
            try:
                aj.proc.terminate()
            except OSError:
                pass
        logger.info("Sent SIGTERM to %d active job(s)", len(active_jobs))

        # Wait up to timeout
        deadline = time.monotonic() + timeout
        for aj in active_jobs:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                aj.proc.wait(timeout=max(0, remaining))
            except subprocess.TimeoutExpired:
                pass

        # Force-kill any remaining
        with self._lock:
            remaining_jobs = list(self._active.values())
        for aj in remaining_jobs:
            try:
                aj.proc.kill()
                logger.warning("Force-killed job %d (pid %d)", aj.job_id, aj.proc.pid)
            except OSError:
                pass


# Module-level singleton
job_runner = JobRunner()
