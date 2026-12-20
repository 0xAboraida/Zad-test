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
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "ahmedaboraida")
KAGGLE_TOKEN = os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_KEY", "KGAT_fa02c4b9a0c5f652fd385c964f8ebbab")
ACTIVE_JOBS_FILE = Path(__file__).resolve().parent.parent.parent.parent / "scratch" / "kaggle_jobs" / "active_jobs.json"


class TurathKaggleRunner:
    """
    Manages automated headless Kaggle T4 GPU ingestion jobs.
    Zero local GPU/PyTorch dependencies required on user's machine.
    """

    def __init__(self, username: Optional[str] = None, token: Optional[str] = None):
        self.username = username or KAGGLE_USERNAME
        if self.username == "ZadIslamicAiAPI_1":
            self.username = "ahmedaboraida"
        self.token = token or KAGGLE_TOKEN
        # Ensure environment variables are set for Kaggle SDK
        os.environ["KAGGLE_API_TOKEN"] = self.token
        os.environ["KAGGLE_USERNAME"] = self.username

    def _get_api(self):
        """Instantiates and authenticates KaggleApi using available credentials."""
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        if self.username == "ZadIslamicAiAPI_1":
            self.username = "ahmedaboraida"

        if self.token:
            if self.token.startswith("KGAT_"):
                api.config_values['token'] = self.token
                api.config_values['username'] = self.username
                api.config_values['auth_method'] = 'ACCESS_TOKEN'
            else:
                api.config_values['key'] = self.token
                api.config_values['username'] = self.username
                api.config_values['auth_method'] = 'LEGACY_API_KEY'
            api._authenticated = True
        else:
            api.authenticate()
            detected_user = api.config_values.get('username')
            if detected_user and detected_user != "ZadIslamicAiAPI_1":
                self.username = detected_user

        os.environ["KAGGLE_USERNAME"] = self.username
        return api

    def verify_credentials(self) -> Dict[str, Any]:
        """Validates if the configured Kaggle credentials are functional."""
        try:
            api = self._get_api()
            username = api.config_values.get('username', self.username)
            # dataset_list is public and succeeds without auth; listing own
            # kernels (mine=True) actually exercises the credentials.
            api.kernels_list(mine=True, page=1, page_size=1)
            return {
                "valid": True,
                "username": username,
                "message": f"تم التحقق بنجاح من حساب Kaggle: {username} ✅"
            }
        except Exception as e:
            return {
                "valid": False,
                "username": self.username,
                "message": f"فشل التحقق من حساب Kaggle: {str(e)}"
            }

    def persist_credentials(self, username: str, token: str) -> bool:
        """Writes Kaggle credentials to services/ai_rag_engine/.env so they survive restarts."""
        env_path = Path(__file__).resolve().parents[3] / ".env"
        try:
            lines: List[str] = []
            if env_path.exists():
                lines = env_path.read_text(encoding="utf-8").splitlines()
            new_values = {
                "KAGGLE_USERNAME": username,
                "KAGGLE_API_TOKEN": token,
                "KAGGLE_KEY": token,
            }
            seen = set()
            updated: List[str] = []
            for line in lines:
                m = re.match(r"^\s*([A-Za-z0-9_]+)\s*=", line)
                if m and m.group(1) in new_values:
                    key = m.group(1)
                    updated.append(f"{key}={new_values[key]}")
                    seen.add(key)
                else:
                    updated.append(line)
            for key, value in new_values.items():
                if key not in seen:
                    updated.append(f"{key}={value}")
            env_path.write_text("\n".join(updated) + "\n", encoding="utf-8")
            return True
        except Exception as e:
            logger.warning(f"Could not persist Kaggle credentials to .env: {e}")
            return False

    def _load_active_jobs(self) -> Dict[str, Any]:
        """Loads stored Kaggle jobs from local cache file."""
        try:
            if ACTIVE_JOBS_FILE.exists():
                with open(ACTIVE_JOBS_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load active jobs: {e}")
        return {}

    def _save_active_jobs(self, jobs: Dict[str, Any]):
        """Persists Kaggle jobs dictionary to local cache file."""
        try:
            ACTIVE_JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(ACTIVE_JOBS_FILE, "w", encoding="utf-8") as f:
                json.dump(jobs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save active jobs: {e}")

    def register_active_job(self, kernel_slug: str, book_ids: List[int], target_collection: str):
        """Registers a freshly submitted Kaggle GPU job."""
        jobs = self._load_active_jobs()
        clean_slug = kernel_slug.strip().lstrip("/")
        jobs[clean_slug] = {
            "kernel_slug": clean_slug,
            "book_ids": [int(b) for b in book_ids],
            "target_collection": target_collection,
            "started_at": datetime.utcnow().isoformat(),
            "status": "queued",
            "url": f"https://www.kaggle.com/code/{clean_slug}"
        }
        self._save_active_jobs(jobs)

    def update_job_status_in_registry(self, kernel_slug: str, new_status: str, failure_message: str = ""):
        """Updates status of a job in registry (e.g. running, completed, failed)."""
        jobs = self._load_active_jobs()
        clean_slug = kernel_slug.strip().lstrip("/")
        if clean_slug in jobs:
            jobs[clean_slug]["status"] = new_status
            jobs[clean_slug]["updated_at"] = datetime.utcnow().isoformat()
            if failure_message:
                jobs[clean_slug]["failure_message"] = failure_message
            self._save_active_jobs(jobs)

    def get_active_jobs_summary(self) -> Dict[str, Any]:
        """
        Returns all active jobs and flat list of book IDs currently undergoing ingestion.
        """
        jobs = self._load_active_jobs()
        active_book_ids: List[int] = []
        active_jobs_list: List[Dict[str, Any]] = []

        for slug, item in list(jobs.items()):
            status = item.get("status", "running")
            # If still queued or running, consider active
            if status in ("queued", "running"):
                active_jobs_list.append(item)
                for b_id in item.get("book_ids", []):
                    if b_id not in active_book_ids:
                        active_book_ids.append(b_id)

        return {
            "active_book_ids": active_book_ids,
            "jobs": active_jobs_list,
            "all_jobs": list(jobs.values())
        }

    def cancel_active_job(self, book_id: Optional[int] = None, kernel_slug: Optional[str] = None) -> Dict[str, Any]:
        """
        Removes an active job from the local active registry to reset book state.
        """
        jobs = self._load_active_jobs()
        removed = []
        for slug, item in list(jobs.items()):
            match_slug = kernel_slug and (kernel_slug in slug or slug in kernel_slug)
            match_book = book_id is not None and (int(book_id) in [int(b) for b in item.get("book_ids", [])])
            if match_slug or match_book:
                del jobs[slug]
                removed.append(slug)
        self._save_active_jobs(jobs)
        return {"status": "success", "removed_jobs": removed}

    def prepare_kernel_bundle(
        self,
        book_ids: List[int],
        target_collection: str,
        qdrant_url: str,
        qdrant_key: str,
        books_metadata: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Path] = None
    ) -> Path:
        """
        Builds a standalone Kaggle kernel bundle ready for immediate GPU execution.
        Supports single or multiple books in one unified GPU session.
        """
        first_id = book_ids[0] if book_ids else 0
        slug_suffix = f"b{first_id}" if len(book_ids) == 1 else f"b{first_id}-bulk{len(book_ids)}"

        if not output_dir:
            output_dir = Path(__file__).resolve().parent.parent.parent.parent / "scratch" / "kaggle_jobs" / f"job_{slug_suffix}"
        
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Read script template
        template_path = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_turath_ingest.py"
        with open(template_path, "r", encoding="utf-8") as f:
            script_content = f.read()

        # 2. Inject parameters
        books_str = ", ".join(str(b) for b in book_ids)
        script_content = re.sub(r'QDRANT_URL\s*=\s*".*?"', f'QDRANT_URL = "{qdrant_url}"', script_content)
        script_content = re.sub(r'QDRANT_API_KEY\s*=\s*".*?"', f'QDRANT_API_KEY = "{qdrant_key}"', script_content)
        script_content = re.sub(r'BOOKS_TO_INGEST\s*=\s*\[[\s\S]*?\]', f'BOOKS_TO_INGEST = [{books_str}]', script_content)
        script_content = re.sub(r'TARGET_COLLECTION\s*=\s*.*', f'TARGET_COLLECTION = "{target_collection}"', script_content)

        # Inject books metadata (custom category, title, etc.)
        if books_metadata:
            meta_json = json.dumps(books_metadata, ensure_ascii=False)
            script_content = re.sub(
                r'CUSTOM_BOOK_METADATA\s*=\s*\{[\s\S]*?\}',
                f'CUSTOM_BOOK_METADATA = {meta_json}',
                script_content
            )

        # 3. Save ingest.py
        code_file = output_dir / "ingest.py"
        with open(code_file, "w", encoding="utf-8") as f:
            f.write(script_content)

        # 4. Save kernel-metadata.json (is_private=false so links open directly without 404)
        kernel_slug = f"zad-turath-ingest-{slug_suffix}"
        metadata = {
            "id": f"{self.username}/{kernel_slug}",
            "title": f"Zad Turath Ingest {slug_suffix}",
            "code_file": "ingest.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "false",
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
        target_collection: str,
        qdrant_url: str,
        qdrant_key: str,
        book_id: Optional[int] = None,
        book_ids: Optional[List[int]] = None,
        books_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Prepares the bundle and triggers execution on Kaggle GPU via official Kaggle SDK.
        Supports single book or multiple books.
        """
        effective_books: List[int] = []
        if book_ids:
            effective_books = [int(b) for b in book_ids]
        elif book_id is not None:
            effective_books = [int(book_id)]
        
        if not effective_books:
            raise ValueError("No book IDs specified for ingestion.")

        first_id = effective_books[0]
        slug_suffix = f"b{first_id}" if len(effective_books) == 1 else f"b{first_id}-bulk{len(effective_books)}"
        kernel_slug = f"zad-turath-ingest-{slug_suffix}"

        # Resolve username
        try:
            api = self._get_api()
            self.username = api.config_values.get("username") or self.username
        except Exception:
            pass

        full_slug = f"{self.username}/{kernel_slug}"

        bundle_dir = self.prepare_kernel_bundle(
            book_ids=effective_books,
            target_collection=target_collection,
            qdrant_url=qdrant_url,
            qdrant_key=qdrant_key,
            books_metadata=books_metadata
        )

        code_path = bundle_dir / "ingest.py"
        code_text = ""
        if code_path.exists():
            with open(code_path, "r", encoding="utf-8") as f:
                code_text = f.read()

        try:
            api = self._get_api()
            res = api.kernels_push(str(bundle_dir))
            logger.info(f"Successfully pushed Kaggle kernel {full_slug}: {res}")
            # Register in active jobs
            self.register_active_job(
                kernel_slug=full_slug,
                book_ids=effective_books,
                target_collection=target_collection
            )
            return {
                "status": "success",
                "kernel_slug": full_slug,
                "url": f"https://www.kaggle.com/code/{full_slug}",
                "message": f"تم إرسال المهمة بنجاح إلى Kaggle Cloud T4 GPU لحساب {self.username}! ({len(effective_books)} كتاب)",
                "details": str(res),
                "script_preview": code_text[:500],
                "books_count": len(effective_books)
            }
        except Exception as e:
            logger.error(f"Error launching Kaggle job via KaggleApi: {e}")
            return {
                "status": "pending_manual_push",
                "kernel_slug": full_slug,
                "url": f"https://www.kaggle.com/code/{full_slug}",
                "message": f"تعذر الدفع التلقائي عبر Kaggle API: {str(e)}",
                "script_preview": code_text[:500],
                "books_count": len(effective_books)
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

            # Update status in local persistent registry
            self.update_job_status_in_registry(clean_slug, status_clean, failure_message)

            # Fetch live terminal logs
            logs = ""
            try:
                raw_logs = api.kernels_logs(clean_slug)
                logs = self._format_logs(raw_logs)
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

    def _format_logs(self, raw_logs: Any) -> str:
        """Converts raw Kaggle log output/JSON list into clean terminal string."""
        if not raw_logs:
            return ""
        if isinstance(raw_logs, str):
            try:
                parsed = json.loads(raw_logs)
                if isinstance(parsed, list):
                    return "".join(entry.get("data", "") for entry in parsed if isinstance(entry, dict))
            except Exception:
                return raw_logs
        elif isinstance(raw_logs, list):
            return "".join(entry.get("data", "") for entry in raw_logs if isinstance(entry, dict))
        return str(raw_logs)

    def get_job_logs(self, kernel_slug: str) -> Dict[str, Any]:
        """
        Fetches the latest live terminal logs for the kernel.
        """
        clean_slug = kernel_slug.strip().lstrip("/")
        if "/" not in clean_slug:
            clean_slug = f"{self.username}/{clean_slug}"
        try:
            api = self._get_api()
            raw_logs = api.kernels_logs(clean_slug) or ""
            logs = self._format_logs(raw_logs)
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
