import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

class TurathDBManager:
    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            # Default to data/09_turath_db/turath_parents.db
            current_path = Path(__file__).resolve()
            # Navigate up: db -> pipeline_v2 -> app -> ai_rag_engine -> services -> Zad-AI
            project_root = current_path.parents[5]
            
            db_dir = project_root / "data" / "09_turath_db"
            db_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = str(db_dir / "turath_parents.db")
        else:
            self.db_path = db_path
            
        self._initialize_db()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _initialize_db(self):
        """Create the table with all necessary metadata columns."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('PRAGMA journal_mode=WAL')
            cursor.execute('PRAGMA synchronous=NORMAL')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    book_id INTEGER,
                    title TEXT,
                    author TEXT,
                    author_death TEXT,
                    hijri_century INTEGER,
                    domain TEXT,
                    madhhab TEXT,
                    page_id INTEGER,
                    part INTEGER,
                    total_parts INTEGER,
                    source_url TEXT,
                    hierarchy TEXT,  -- Stored as JSON string
                    content TEXT
                )
            ''')
            
            # Create an index on book_id for faster retrieval by book
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_book_id ON parent_chunks(book_id)')

            # Create persistent raw pages cache to avoid re-fetching pages from network
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS turath_pages_cache (
                    book_id INTEGER,
                    page_num INTEGER,
                    text TEXT,
                    PRIMARY KEY (book_id, page_num)
                )
            ''')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_page_cache_book ON turath_pages_cache(book_id)')
            conn.commit()

    def insert_parent_chunk(self, chunk_data: Dict[str, Any]):
        """
        Insert a perfectly formatted Parent Chunk into the SQLite DB.
        """
        self.insert_parent_chunks_bulk([chunk_data])

    def insert_parent_chunks_bulk(self, chunks: List[Dict[str, Any]]):
        """
        Insert multiple Parent Chunks in a single fast transaction.
        """
        if not chunks:
            return
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany('''
                INSERT OR REPLACE INTO parent_chunks (
                    parent_id, book_id, title, author, author_death, 
                    hijri_century, domain, madhhab, page_id, part, total_parts, 
                    source_url, hierarchy, content
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', [
                (
                    c['parent_id'],
                    c['book_id'],
                    c.get('title', ''),
                    c.get('author', ''),
                    c.get('author_death', ''),
                    c.get('hijri_century', 15),
                    c.get('domain', ''),
                    c.get('madhhab', ''),
                    c.get('page_id', 1),
                    c.get('part', 1),
                    c.get('total_parts', 1),
                    c.get('source_url', ''),
                    json.dumps(c.get('hierarchy', []), ensure_ascii=False) if isinstance(c.get('hierarchy'), list) else c.get('hierarchy', '[]'),
                    c['content']
                )
                for c in chunks
            ])
            conn.commit()

    def get_parent_chunk(self, parent_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a single Parent Chunk by its ID.
        """
        res = self.get_parent_chunks_bulk([parent_id])
        return res.get(parent_id)

    def get_parent_chunks_bulk(self, parent_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Retrieve multiple Parent Chunks in a single fast batch query.
        Returns a dict mapping parent_id -> parent_doc.
        """
        if not parent_ids:
            return {}

        results = {}
        # Avoid SQLite parameter limit (usually 999) by batching in chunks of 500
        batch_size = 500
        with self._get_connection() as conn:
            cursor = conn.cursor()
            for i in range(0, len(parent_ids), batch_size):
                batch = parent_ids[i:i + batch_size]
                placeholders = ",".join(["?"] * len(batch))
                query = f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})"
                cursor.execute(query, batch)
                columns = [col[0] for col in cursor.description]
                for row in cursor.fetchall():
                    doc = dict(zip(columns, row))
                    if isinstance(doc.get("hierarchy"), str):
                        try:
                            doc["hierarchy"] = json.loads(doc["hierarchy"])
                        except Exception:
                            doc["hierarchy"] = []
                    results[doc["parent_id"]] = doc
        return results

    def get_ingested_book_ids(self) -> Dict[int, int]:
        """
        Returns a dictionary of {book_id: total_parent_chunks} for all books stored in SQLite.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT book_id, COUNT(*) FROM parent_chunks GROUP BY book_id")
            return {row[0]: row[1] for row in cursor.fetchall()}

    def delete_book_chunks(self, book_id: int) -> int:
        """
        Deletes all parent chunks associated with a book_id from SQLite.
        Returns the number of deleted rows.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM parent_chunks WHERE book_id = ?", (book_id,))
            deleted_count = cursor.rowcount
            conn.commit()
            return deleted_count

    def get_cached_page(self, book_id: int, page_num: int) -> Optional[str]:
        """
        Retrieve raw page text from local cache.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT text FROM turath_pages_cache WHERE book_id = ? AND page_num = ?", (book_id, page_num))
            row = cursor.fetchone()
            return row[0] if row else None

    def save_cached_page(self, book_id: int, page_num: int, text: str):
        """
        Save raw page text into persistent local cache.
        """
        self.save_cached_pages_bulk(book_id, [(page_num, text)])

    def save_cached_pages_bulk(self, book_id: int, pages: List[Tuple[int, str]]):
        """
        Save a batch of (page_num, text) into local turath_pages_cache in a single transaction.
        """
        if not pages:
            return
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.executemany(
                "INSERT OR REPLACE INTO turath_pages_cache (book_id, page_num, text) VALUES (?, ?, ?)",
                [(book_id, pg, text) for pg, text in pages]
            )
            conn.commit()

    def get_all_cached_page_nums(self, book_id: int) -> set:
        """
        Get all page numbers already cached for this book.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT page_num FROM turath_pages_cache WHERE book_id = ?", (book_id,))
            return {row[0] for row in cursor.fetchall()}

    def get_book_chunks(
        self, 
        book_id: int, 
        search: Optional[str] = None, 
        limit: int = 150, 
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Returns parent chunks for a specific book, ordered by page_id and ROWID,
        with optional search filter across title, hierarchy, and content.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            params = [book_id]
            where_clauses = ["book_id = ?"]
            
            if search and search.strip():
                where_clauses.append("(title LIKE ? OR hierarchy LIKE ?)")
                term = f"%{search.strip()}%"
                params.extend([term, term])
                
            where_sql = " AND ".join(where_clauses)
            query = f"""
                SELECT * FROM parent_chunks 
                WHERE {where_sql}
                ORDER BY page_id ASC, ROWID ASC
                LIMIT ? OFFSET ?
            """
            params.extend([limit, offset])
            
            cursor.execute(query, params)
            columns = [col[0] for col in cursor.description]
            chunks = []
            for row in cursor.fetchall():
                doc = dict(zip(columns, row))
                if isinstance(doc.get("hierarchy"), str):
                    try:
                        doc["hierarchy"] = json.loads(doc["hierarchy"])
                    except Exception:
                        doc["hierarchy"] = []
                chunks.append(doc)
            return chunks

    def count_book_chunks(self, book_id: int, search: Optional[str] = None) -> int:
        """
        Count total parent chunks for a book, with optional search filter.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            params = [book_id]
            where_clauses = ["book_id = ?"]
            
            if search and search.strip():
                where_clauses.append("(title LIKE ? OR hierarchy LIKE ?)")
                term = f"%{search.strip()}%"
                params.extend([term, term])
                
            where_sql = " AND ".join(where_clauses)
            cursor.execute(f"SELECT COUNT(*) FROM parent_chunks WHERE {where_sql}", params)
            row = cursor.fetchone()
            return row[0] if row else 0

