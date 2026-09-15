import os
import logging
from pathlib import Path
from typing import Optional
from huggingface_hub import hf_hub_download, HfApi

logger = logging.getLogger(__name__)

class HFDataManager:
    """
    Manages synchronization of the turath_parents.db SQLite database
    with a Hugging Face Dataset repository.
    """

    def __init__(
        self,
        repo_id: Optional[str] = None,
        filename: str = "turath_parents.db",
        token: Optional[str] = None,
        local_db_path: Optional[str] = None
    ):
        self.repo_id = repo_id or os.getenv("HF_DATASET_REPO", "Abourida/zad-islamic-chunks")
        self.filename = filename
        self.token = token or os.getenv("HF_TOKEN") or None

        if local_db_path:
            self.local_db_path = Path(local_db_path)
        else:
            current_path = Path(__file__).resolve()
            # services/ai_rag_engine/app/infrastructure/hf_data -> Zad-AI
            project_root = current_path.parents[5]
            self.local_db_path = project_root / "data" / "09_turath_db" / self.filename

        self.local_db_path.parent.mkdir(parents=True, exist_ok=True)

    def ensure_local_db(self, force_download: bool = False) -> str:
        """
        Ensures the local SQLite database exists.
        If it does not exist locally (e.g. running on Docker / Hugging Face Space),
        it downloads it from the Hugging Face Dataset repository.
        """
        if self.local_db_path.exists() and not force_download and self.local_db_path.stat().st_size > 0:
            logger.info(f"[HFDataManager] Found existing local DB at: {self.local_db_path} ({self.local_db_path.stat().st_size / (1024*1024):.2f} MB)")
            return str(self.local_db_path)

        if not self.repo_id:
            logger.warning("[HFDataManager] HF_DATASET_REPO not configured. Cannot download from HF.")
            return str(self.local_db_path)

        logger.info(f"[HFDataManager] Downloading {self.filename} from Hugging Face Dataset '{self.repo_id}'...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=self.filename,
                repo_type="dataset",
                token=self.token,
                local_dir=str(self.local_db_path.parent)
            )
            logger.info(f"[HFDataManager] Successfully downloaded DB to: {downloaded_path}")
            return str(downloaded_path)
        except Exception as e:
            logger.error(f"[HFDataManager] Failed to download DB from Hugging Face: {e}")
            return str(self.local_db_path)

    def upload_local_db(self, commit_message: str = "Update turath_parents.db") -> bool:
        """
        Uploads the local SQLite database to the Hugging Face Dataset repository.
        """
        if not self.local_db_path.exists():
            logger.error(f"[HFDataManager] Local DB does not exist at {self.local_db_path}, cannot upload.")
            return False

        if not self.token:
            logger.error("[HFDataManager] HF_TOKEN is required to upload dataset to Hugging Face.")
            return False

        logger.info(f"[HFDataManager] Uploading {self.local_db_path} to HF Dataset '{self.repo_id}'...")
        try:
            api = HfApi(token=self.token)
            # Ensure repo exists
            api.create_repo(
                repo_id=self.repo_id,
                repo_type="dataset",
                exist_ok=True,
                private=False
            )
            api.upload_file(
                path_or_fileobj=str(self.local_db_path),
                path_in_repo=self.filename,
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=commit_message
            )
            logger.info("[HFDataManager] Successfully uploaded database to Hugging Face Dataset!")
            return True
        except Exception as e:
            logger.error(f"[HFDataManager] Failed to upload database to Hugging Face: {e}")
            return False
