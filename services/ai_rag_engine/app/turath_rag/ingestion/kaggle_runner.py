"""
kaggle_runner.py
----------------
Automated Cloud GPU Job Dispatcher for Turath Ingestion.
Uses user's authenticated Kaggle PAT token to push headless T4 GPU kernels
and stream status and live terminal logs directly back to the Admin Dashboard.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "ahmedaboraida")
KAGGLE_TOKEN = os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_KEY", "KGAT_fa02c4b9a0c5f652fd385c964f8ebbab")


class TurathKaggleRunner:
    """
    Manages automated headless Kaggle T4 GPU ingestion jobs.
    Zero local GPU/PyTorch dependencies required on user's machine.
    """

    def __init__(self, username: Optional[str] = None, token: Optional[str] = None):
        self.username = username or KAGGLE_USERNAME
        self.token = token or KAGGLE_TOKEN
        # Ensure environment variables are set for Kaggle SDK
        os.environ["KAGGLE_API_TOKEN"] = self.token
        os.environ["KAGGLE_USERNAME"] = self.username

    def _get_api(self):
        """Instantiates and authenticates KaggleApi using modern Access Token (Bearer auth)."""
        os.environ["KAGGLE_API_TOKEN"] = self.token
        os.environ["KAGGLE_USERNAME"] = self.username
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.config_values['token'] = self.token
        api.config_values['username'] = self.username
        api.config_values['auth_method'] = 'ACCESS_TOKEN'
        api._authenticated = True
        return api

    def prepare_kernel_bundle(
        self,
        book_id: int,
        target_collection: str,
        qdrant_url: str,
        qdrant_key: str,
        output_dir: Optional[Path] = None
    ) -> Path:
        """
        Builds a standalone Kaggle kernel bundle ready for immediate GPU execution.
        """
        if not output_dir:
            output_dir = Path(__file__).resolve().parent.parent.parent.parent / "scratch" / "kaggle_jobs" / f"book_{book_id}"
        
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Read script template
        template_path = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_turath_ingest.py"
        with open(template_path, "r", encoding="utf-8") as f:
            script_content = f.read()

        # 2. Inject parameters
        script_content = re.sub(r'QDRANT_URL\s*=\s*".*?"', f'QDRANT_URL = "{qdrant_url}"', script_content)
        script_content = re.sub(r'QDRANT_API_KEY\s*=\s*".*?"', f'QDRANT_API_KEY = "{qdrant_key}"', script_content)
        script_content = re.sub(r'BOOKS_TO_INGEST\s*=\s*\[[\s\S]*?\]', f'BOOKS_TO_INGEST = [{book_id}]', script_content)
        script_content = re.sub(r'TARGET_COLLECTION\s*=\s*.*', f'TARGET_COLLECTION = "{target_collection}"', script_content)

        # 3. Save ingest.py
        code_file = output_dir / "ingest.py"
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(script_content)

        # 4. Save kernel-metadata.json
        kernel_slug = f"zad-turath-ingest-b{book_id}"
        metadata = {
            "id": f"{self.username}/{kernel_slug}",
            "title": f"Zad Turath Ingest B{book_id}",
            "code_file": "ingest.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": []
        }

        meta_file = output_dir / "kernel-metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        return output_dir

    def launch_job(
        self,
        book_id: int,
        target_collection: str,
        qdrant_url: str,
        qdrant_key: str
    ) -> Dict[str, Any]:
        """
        Prepares the bundle and triggers execution on Kaggle GPU via official Kaggle SDK.
        """
        bundle_dir = self.prepare_kernel_bundle(
            book_id=book_id,
            target_collection=target_collection,
            qdrant_url=qdrant_url,
            qdrant_key=qdrant_key
        )

        kernel_slug = f"zad-turath-ingest-b{book_id}"
        full_slug = f"{self.username}/{kernel_slug}"

        code_path = bundle_dir / "ingest.py"
        code_text = ""
        if code_path.exists():
            with open(code_path, "r", encoding="utf-8") as f:
                code_text = f.read()

        try:
            api = self._get_api()
            res = api.kernels_push(str(bundle_dir))
            logger.info(f"Successfully pushed Kaggle kernel {full_slug}: {res}")
            return {
                "status": "success",
                "kernel_slug": full_slug,
                "url": f"https://www.kaggle.com/code/{full_slug}",
                "message": f"تم إرسال المهمة بنجاح إلى Kaggle Cloud T4 GPU لحساب {self.username}!",
                "details": str(res),
                "script_preview": code_text[:500]
            }
        except Exception as e:
            logger.error(f"Error launching Kaggle job via KaggleApi: {e}")
            return {
                "status": "pending_manual_push",
                "kernel_slug": full_slug,
                "url": f"https://www.kaggle.com/code/{full_slug}",
                "message": f"تم تجهيز الحزمة ولكن تعذر الدفع التلقائي: {str(e)}",
                "script_preview": code_text[:500]
            }

    def get_job_status(self, kernel_slug: str) -> Dict[str, Any]:
        """
        Polls the live execution status and terminal logs of the Kaggle kernel.
        """
        clean_slug = kernel_slug.strip().lstrip("/")
        if "/" not in clean_slug:
            clean_slug = f"{self.username}/{clean_slug}"

        try:
            api = self._get_api()
            status_obj = api.kernels_status(clean_slug)
            raw_status = getattr(status_obj, "status", "RUNNING")
            if hasattr(raw_status, "upper"):
                raw_status = raw_status.upper()
            else:
                raw_status = str(raw_status).upper()
            
            failure_message = getattr(status_obj, "failure_message", None) or ""

            raw_str = str(raw_status).upper()
            if "COMPLETE" in raw_str:
                status_clean = "completed"
            elif "ERROR" in raw_str or "FAIL" in raw_str:
                status_clean = "failed"
            elif "CANCEL" in raw_str:
                status_clean = "failed"
            elif "QUEUE" in raw_str:
                status_clean = "queued"
            else:
                status_clean = "running"

            # Fetch live terminal logs
            logs = ""
            try:
                raw_logs = api.kernels_logs(clean_slug)
                logs = raw_logs or ""
            except Exception as log_err:
                logger.debug(f"Failed to fetch logs for {clean_slug}: {log_err}")

            return {
                "status": status_clean,
                "raw_status": raw_status,
                "failure_message": failure_message,
                "kernel_slug": clean_slug,
                "url": f"https://www.kaggle.com/code/{clean_slug}",
                "logs": logs
            }
        except Exception as e:
            logger.error(f"Error checking Kaggle job status for {clean_slug}: {e}")
            return {
                "status": "running",
                "raw_status": "UNKNOWN",
                "failure_message": str(e),
                "kernel_slug": clean_slug,
                "url": f"https://www.kaggle.com/code/{clean_slug}",
                "logs": ""
            }

    def get_job_logs(self, kernel_slug: str) -> Dict[str, Any]:
        """
        Fetches the latest live terminal logs for the kernel.
        """
        clean_slug = kernel_slug.strip().lstrip("/")
        if "/" not in clean_slug:
            clean_slug = f"{self.username}/{clean_slug}"
        try:
            api = self._get_api()
            logs = api.kernels_logs(clean_slug) or ""
            return {
                "kernel_slug": clean_slug,
                "logs": logs,
                "length": len(logs)
            }
        except Exception as e:
            return {
                "kernel_slug": clean_slug,
                "logs": f"Error fetching logs: {str(e)}",
                "length": 0
            }
