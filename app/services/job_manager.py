import threading
from datetime import datetime, timezone
from typing import Dict, Any, Optional

from app.core.logging_config import logger


class JobManagerService:
    """Thread-safe in-memory store for tracking and auditing asynchronous batch extraction jobs."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(JobManagerService, cls).__new__(cls)
                cls._instance._jobs = {}
            return cls._instance

    def create_job(self, job_id: str, total_files: int) -> Dict[str, Any]:
        """Registers a new batch job in PENDING state."""
        with self._lock:
            job_data = {
                "job_id": job_id,
                "status": "PENDING",
                "total_files": total_files,
                "processed_files": 0,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "report": None,
                "error_message": None
            }
            self._jobs[job_id] = job_data
            logger.info(f"JobManager: Registered job '{job_id}' with {total_files} files.")
            return job_data

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves metadata of a job by ID."""
        with self._lock:
            return self._jobs.get(job_id)

    def update_job_status(
        self, 
        job_id: str, 
        status: str, 
        report: Optional[Any] = None,
        error_message: Optional[str] = None
    ) -> None:
        """Transitions job state and binds outputs or errors on run completions."""
        with self._lock:
            if job_id not in self._jobs:
                logger.warning(f"JobManager: Tried to update non-existent job '{job_id}'.")
                return
            
            job = self._jobs[job_id]
            job["status"] = status
            
            if status in ("COMPLETED", "FAILED"):
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
                
            if report is not None:
                job["report"] = report
                # Align completed processed files count
                if hasattr(report, "successful_pdfs"):
                    job["processed_files"] = report.successful_pdfs + report.failed_pdfs
                
            if error_message is not None:
                job["error_message"] = error_message
                
            logger.info(f"JobManager: Job '{job_id}' status updated to {status}.")
