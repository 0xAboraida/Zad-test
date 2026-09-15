import asyncio
import os
import sys
from pathlib import Path

# Add project root to sys.path dynamically
current_path = Path(__file__).resolve()
project_root = current_path.parents[5]
sys.path.append(str(project_root))

from services.ai_rag_engine.app.infrastructure.sqlite_db.sqlite_manager import TurathDBManager
from services.ai_rag_engine.app.pipeline.extraction.turath_extractor import TurathSmartExtractor
from services.ai_rag_engine.app.pipeline.preprocessing.data_preprocessing.chunker import ParentChildChunker
from services.ai_rag_engine.app.pipeline.preprocessing.data_preprocessing.cleaner import ArabicTextCleaner

async def main():
    print(">>> Starting Turath V2 Ingestion Test...")
    
    # 1. Initialize SQLite Manager
    db = TurathDBManager()
    
    # 2. Initialize Extractor
    extractor = TurathSmartExtractor(db_manager=db)
    
    # Let's test with a small book (e.g., book_id 4836 - المبسوط للسرخسي or 11315)
    # We will use 11315 (زاد المستقنع) for a fast test if it has a titletree
    test_book_id = 11315
    test_metadata = {
        "domain": "فقه",
        "madhhab": "حنبلي"
    }
    
    print(f"\n[1] Extracting book {test_book_id} from Turath API...")
    # NOTE: In a real test, we might want to break early so we don't download 5000 pages.
    # The extractor currently downloads the whole book. For safety in testing, 
    # you might want to modify the extractor temporarily to only process the first 2 nodes!
    try:
        await extractor.extract_book(test_book_id, test_metadata)
    except Exception as e:
        print(f"Extraction error (maybe network/API related): {e}")
    
    # 3. Retrieve a saved parent from SQLite
    print("\n[2] Fetching a saved Parent Chunk from SQLite...")
    with db._get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT parent_id FROM parent_chunks LIMIT 1")
        row = cursor.fetchone()
        
    if not row:
        print("ERROR: No parent chunks were saved. Test failed.")
        return
        
    sample_parent_id = row[0]
    parent_data = db.get_parent_chunk(sample_parent_id)
    
    print(f"SUCCESS: Found Parent Chunk: {sample_parent_id}")
    print(f"Hierarchy: {parent_data['hierarchy']}")
    print(f"Content Length: {len(parent_data['content'])} characters")
    
    # 4. Chunking (Using your OLD Chunker!)
    print("\n[3] Passing Parent to your existing ParentChildChunker...")
    chunker = ParentChildChunker(child_word_size=400, overlap_size=50)
    
    # We must format the data slightly to match what your chunker expects
    document_format = {
        "id": parent_data['book_id'],
        "page_id": sample_parent_id.split('_')[-1], # Rough extraction for chunk generation
        "hierarchy": parent_data['hierarchy'],
        "content": parent_data['content'],
        # Notice we are NOT passing original_content. The chunker will handle it!
        "title": parent_data['title'],
        "domain": parent_data['domain'],
        "madhhab": parent_data['madhhab'],
        "part": parent_data['part'],
        "volumes_count": parent_data['total_parts']
    }
    
    chunks = chunker.chunk(document_format)
    print(f"SUCCESS: Generated {len(chunks)} total chunks (1 Parent + {len(chunks)-1} Children).")
    
    # 5. Cleaning (Using your OLD Cleaner!)
    print("\n[4] Cleaning Child chunks using your existing ArabicTextCleaner...")
    cleaner = ArabicTextCleaner(remove_tashkeel=True)
    
    for chunk in chunks:
        if chunk['chunk_type'] == 'child':
            # Clean the content for Qdrant!
            cleaned_text = cleaner.clean(chunk['content'])
            print(f"\n--- Child Chunk {chunk['chunk_id']} ---")
            print(f"Original Length (with Tashkeel): {len(chunk['content'])} chars")
            print(f"Cleaned Length (no Tashkeel): {len(cleaned_text)} chars")
            print(f"Sample preview (Cleaned): {cleaned_text[:100]}...")
            break # Just print the first one

if __name__ == "__main__":
    asyncio.run(main())
