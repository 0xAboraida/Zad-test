import os
import sys
import json
import asyncio
import logging
from typing import List, Dict, Any

# Adjust paths to allow imports from services
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from services.ai_rag_engine.app.infrastructure.sqlite_db.sqlite_manager import TurathDBManager
from services.ai_rag_engine.app.pipeline.preprocessing.data_preprocessing.chunker import ParentChildChunker
from services.ai_rag_engine.app.pipeline.preprocessing.data_preprocessing.cleaner import ArabicTextCleaner

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def inject_hierarchy_context(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """
    Same logic as HierarchyInjector from the old Kaggle Notebook.
    Injects context into the beginning of the child chunk's text for better LLM embeddings.
    """
    metadata = chunk.get('metadata', {})
    
    book_title = metadata.get('book_title', '')
    hijri_century = metadata.get('hijri_century', '')
    madhhab = metadata.get('madhhab', '')
    
    hierarchy = metadata.get('hierarchy', {})
    kitab = hierarchy.get('kitab', '')
    sections = hierarchy.get('sections', [])

    injection_parts = []

    if book_title:
        injection_parts.append(f"الكتاب: {book_title}")
    if madhhab:
        injection_parts.append(f"المذهب: {madhhab}")
    if hijri_century:
        injection_parts.append(f"القرن الهجري: {hijri_century}")
    if kitab:
        injection_parts.append(f"الموضوع: {kitab}")
    if sections:
        sections_str = " > ".join(sections)
        injection_parts.append(f"المسار: {sections_str}")

    if injection_parts:
        prefix = " | ".join(injection_parts)
        original_content = chunk.get('content', '')
        chunk['content'] = f"السياق: [{prefix}]\n\nالنص: {original_content}"

    return chunk

def export_book_for_kaggle(book_id: int):
    logger.info(f"Starting V2 Kaggle Export for book {book_id}...")
    
    db = TurathDBManager()
    
    # 1. Fetch all parents for the book from SQLite
    parents = []
    try:
        with db._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT parent_id FROM parent_chunks WHERE book_id = ?", (book_id,))
            rows = cursor.fetchall()
            for row in rows:
                parent_data = db.get_parent_chunk(row[0])
                if parent_data:
                    parents.append(parent_data)
    except Exception as e:
        logger.error(f"Failed to fetch parents from SQLite: {e}")
        return

    if not parents:
        logger.warning(f"No parents found in SQLite for book {book_id}. Did you run the extractor?")
        return
        
    logger.info(f"Loaded {len(parents)} Parent Chunks from SQLite.")

    # 2. Setup Tools
    chunker = ParentChildChunker(child_word_size=400, overlap_size=50)
    cleaner = ArabicTextCleaner(remove_tashkeel=True)
    
    final_child_chunks = []
    
    # 3. Process each Parent
    for parent in parents:
        # Format hierarchy array from SQLite to dict for Qdrant
        hierarchy_list = parent.get('hierarchy', [])
        if isinstance(hierarchy_list, str):
            try:
                hierarchy_list = json.loads(hierarchy_list)
            except:
                hierarchy_list = []
                
        kitab = hierarchy_list[0] if len(hierarchy_list) > 0 else ""
        sections = hierarchy_list[1:] if len(hierarchy_list) > 1 else []
        
        # Prepare the document for the Chunker
        document_format = {
            "id": parent['book_id'],
            "page_id": parent.get('page_id', 1),
            "hierarchy": parent.get('hierarchy', []),
            "content": parent['content'],
            # Map SQLite fields to the names Qdrant expects
            "title": parent.get('title', ''),
            "author": parent.get('author', ''),
            "author_death": parent.get('author_death', ''),
            "hijri_century": parent.get('hijri_century', ''),
            "domain": parent.get('domain', ''),
            "madhhab": parent.get('madhhab', ''),
            "part": parent.get('part', 1),
            "volumes_count": parent.get('total_parts', 1),
            "source_url": parent.get('source_url', '')
        }
        
        # Generate chunks
        chunks = chunker.chunk(document_format)
        
        for chunk in chunks:
            if chunk['chunk_type'] == 'child':
                # Clean text (remove tashkeel)
                chunk['content'] = cleaner.clean(chunk['content'])
                
                # Format Metadata EXACTLY as requested for Qdrant
                chunk['metadata'] = {
                    "book_title": parent.get('title', ''),
                    "author": parent.get('author', ''),
                    "author_death": parent.get('author_death', ''),
                    "hijri_century": parent.get('hijri_century', ''),
                    "domain": parent.get('domain', ''),
                    "madhhab": parent.get('madhhab', ''),
                    "page_id": parent.get('page_id', 1),
                    "part": parent.get('part', 1),
                    "total_parts": parent.get('total_parts', 1),
                    "source_url": parent.get('source_url', ''),
                    "hierarchy": {
                        "kitab": kitab,
                        "sections": sections
                    }
                }
                
                # Inject Hierarchy Context into text
                chunk = inject_hierarchy_context(chunk)
                
                # We don't need original_content in Qdrant because we rely on SQLite for the Parent
                chunk.pop('original_content', None)
                
                final_child_chunks.append(chunk)

    logger.info(f"Generated and cleaned {len(final_child_chunks)} Child Chunks.")

    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../data/turath_child"))
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, f"book_{book_id}_children_v2.json")
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_child_chunks, f, ensure_ascii=False, indent=2)
        
    logger.info(f"✅ Successfully exported ready-to-embed JSON to: {output_path}")
    logger.info("This file is 100% ready to be uploaded to Kaggle!")


if __name__ == "__main__":
    test_book_id = 11315 # عمدة الفقه
    export_book_for_kaggle(test_book_id)
