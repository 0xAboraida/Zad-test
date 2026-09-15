import asyncio
import httpx
import re
import json
import logging
from typing import List, Dict, Any, Tuple, Optional, Callable

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TurathSmartExtractor:
    def __init__(self, db_manager):
        self.db = db_manager
        self.base_url = "https://api.turath.io"
        self.version = "ver=3"
        # In-memory page cache: (book_id, page_num) -> cleaned_text
        self._page_cache: Dict[Tuple[int, int], str] = {}
        # SingleFlight deduplication: (book_id, page_num) -> asyncio.Future
        self._in_flight: Dict[Tuple[int, int], asyncio.Future] = {}
        # Pre-compiled regex cache: title -> compiled pattern
        self._regex_cache: Dict[str, re.Pattern] = {}

    async def extract_book(
        self, book_id: int, user_metadata: Dict[str, Any],
        resume: bool = True, on_progress: Optional[Callable] = None
    ):
        """
        Main entry point for extracting a book using the Smart Titletree logic.
        Supports resuming from interrupted extractions with in-memory and SQLite page caching.
        """
        logger.info(f"Starting Smart Extraction for book {book_id}")
        if on_progress:
            on_progress("fetching_meta", 0, 100, "جاري فحص الفهرس وقراءة شجرة العناوين من تراث...", "الاتصال بخادم تراث لجلب الفهرس والأبواب...")
        
        limits = httpx.Limits(max_keepalive_connections=15, max_connections=25)
        async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
            # 1. Fetch Book & Indexes (TOC) with robust retry loop
            book_url = f"{self.base_url}/book?id={book_id}&include=indexes&{self.version}"
            resp = None
            max_meta_retries = 5
            backoff = 1.5
            for attempt in range(max_meta_retries):
                try:
                    resp = await client.get(book_url)
                    if resp.status_code == 200:
                        break
                    elif resp.status_code == 429:
                        await asyncio.sleep(backoff * 2)
                        backoff *= 2
                        continue
                except (httpx.RequestError, httpx.TimeoutException) as req_err:
                    if attempt == max_meta_retries - 1:
                        raise Exception(f"Network error fetching book {book_id} metadata: {req_err}")
                    logger.warning(f"Retry {attempt + 1}/{max_meta_retries} fetching metadata for book {book_id} after error: {req_err}")
                    await asyncio.sleep(backoff)
                    backoff *= 1.8

            if not resp or resp.status_code != 200:
                raise Exception(f"Failed to fetch book {book_id} metadata from Turath (status {resp.status_code if resp else 'No response'}).")
                
            data = resp.json()
            meta = data.get("meta", {})
            indexes = data.get("indexes", {})
            titletree = indexes.get("headings", [])
            volumes = indexes.get("volumes", [])
            volume_bounds = indexes.get("volume_bounds", {})
            info_text = meta.get("info", "")
            
            # 1. Enrich user_metadata with API metadata if not provided
            if not user_metadata.get('title'):
                user_metadata['title'] = meta.get('name', f"Book_{book_id}")
                
            # 2. Extract Author automatically using Regex
            if not user_metadata.get('author'):
                author_match = re.search(r"المؤلف:\s*(.*?)(?:\n|\(ت|$)", info_text)
                if author_match:
                    user_metadata['author'] = author_match.group(1).strip()
                    
            # 3. Extract Author Death Year and Hijri Century automatically
            if not user_metadata.get('author_death'):
                death_match = re.search(r"\(ت\s*([\d٠-٩]+)[^\)]*\)", info_text)
                if death_match:
                    death_str = death_match.group(1).strip()
                    arabic_to_eng = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')
                    death_year = death_str.translate(arabic_to_eng)
                    
                    user_metadata['author_death'] = death_year + "هـ"
                    
                    # Calculate Hijri Century based on Death Year
                    if not user_metadata.get('hijri_century'):
                        try:
                            year_int = int(death_year)
                            century = (year_int // 100) + 1
                            user_metadata['hijri_century'] = century
                        except ValueError:
                            pass
            user_metadata['book_id'] = book_id
            
            # 2. Build the Logical Node Boundaries
            nodes = self._build_node_boundaries(titletree)
            
            if not nodes:
                logger.warning(f"No titletree found for book {book_id}. Falling back to bulk page extraction.")
                return
            
            # 2.5 Check existing nodes to resume (Checkpointing)
            existing_node_indices = set()
            if resume:
                try:
                    with self.db._get_connection() as conn:
                        cursor = conn.cursor()
                        cursor.execute("SELECT parent_id FROM parent_chunks WHERE book_id = ?", (book_id,))
                        rows = cursor.fetchall()
                        for row in rows:
                            pid = row[0]
                            try:
                                # parent_11315_12__5 -> chunk_num is 5 -> node_index is 4
                                chunk_num = int(pid.split('__')[-1])
                                existing_node_indices.add(chunk_num - 1)
                            except ValueError:
                                pass
                    if existing_node_indices:
                        logger.info(f"Found {len(existing_node_indices)} existing nodes. Resuming extraction...")
                except Exception as e:
                    logger.warning(f"Could not check existing nodes for resume: {e}")

            # 2.6 FAST-TRACK: Try bulk downloading entire book from CDN in 1 request
            max_book_page = max((n['end_page'] for n in nodes), default=1)
            cached_page_nums = self.db.get_all_cached_page_nums(book_id)
            
            # If not all pages are cached yet, try the CDN bulk file
            if len(cached_page_nums) < max_book_page * 0.8:
                cdn_url = f"https://files.turath.io/books-v3/{book_id}.json"
                try:
                    logger.info(f"🚀 [FastTrack] Downloading full book bundle from CDN: {cdn_url}")
                    if on_progress:
                        on_progress("downloading", 0, 100, "🚀 جاري تنزيل حزمة الكتاب السحابية من الـ CDN...", "الاتصال بالـ CDN لتنزيل ملف الكتاب المجمع...")
                    cdn_resp = await client.get(cdn_url, timeout=60.0)
                    if cdn_resp.status_code == 200:
                        cdn_data = cdn_resp.json()
                        raw_pages = cdn_data.get('pages', [])
                        if raw_pages:
                            logger.info(f"✅ [FastTrack] Downloaded all {len(raw_pages)} pages in 1 request! Preloading cache...")
                            if on_progress:
                                on_progress("downloading", 100, 100, f"✅ تم تنزيل {len(raw_pages)} صفحة بنجاح! جاري التجهيز...", f"تم استلام حزمة الـ {len(raw_pages)} صفحة دفعة واحدة.")
                            pages_to_cache = []
                            for i, p_obj in enumerate(raw_pages):
                                pg_num = i + 1
                                clean_text = self._clean_html(p_obj.get('text', ''))
                                self._page_cache[(book_id, pg_num)] = clean_text
                                pages_to_cache.append((pg_num, clean_text))
                            
                            # Persist to local SQLite in background
                            await asyncio.to_thread(self.db.save_cached_pages_bulk, book_id, pages_to_cache)
                            logger.info(f"💾 [FastTrack] Saved {len(pages_to_cache)} raw pages to local SQLite cache.")
                    else:
                        logger.info(f"[FastTrack] CDN returned {cdn_resp.status_code}. Falling back to on-demand fetcher.")
                except Exception as cdn_err:
                    logger.warning(f"[FastTrack] CDN download failed ({cdn_err}). Falling back to on-demand fetcher.")

            # 3. Process Logical Nodes using a Controlled Worker Pool
            concurrency_limit = 12 if self._page_cache else 8
            semaphore = asyncio.Semaphore(concurrency_limit)
            in_queue = asyncio.Queue()
            out_queue = asyncio.Queue()

            # Populate queue with all nodes to process
            for i, node in enumerate(nodes):
                await in_queue.put((node, i))

            writer_task = asyncio.create_task(self._ordered_writer(out_queue, len(nodes), on_progress))

            async def worker():
                while not in_queue.empty():
                    try:
                        node_obj, idx = in_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break

                    if idx in existing_node_indices:
                        await out_queue.put((idx, None))
                        in_queue.task_done()
                        continue

                    try:
                        await self._process_node(
                            client, node_obj, idx, nodes, user_metadata,
                            volumes, volume_bounds, semaphore, out_queue
                        )
                    except Exception as e:
                        logger.error(f"Error processing node {node_obj['id']} (idx={idx}) in book {book_id}: {e}", exc_info=True)
                        await out_queue.put((idx, None))
                    finally:
                        in_queue.task_done()

            # Spawn workers
            workers = [asyncio.create_task(worker()) for _ in range(concurrency_limit)]
            await in_queue.join()
            for w in workers:
                await w

            # Wait for writer to complete all sequential DB commits
            await out_queue.join()
            await writer_task
            logger.info(f"Successfully finished extraction for book {book_id}!")
            if on_progress:
                on_progress("completed", len(nodes), len(nodes), f"اكتمل استخراج وحفظ جميع الأبواب ({len(nodes)} باب) بنجاح!", "اكتملت مرحلة الاستخراج بنجاح.")

    async def _ordered_writer(self, queue: asyncio.Queue, total_nodes: int, on_progress: Optional[Callable] = None):
        """
        Background task that ensures DB inserts happen in strict Sequential Order (by node_index),
        batching inserts to SQLite for maximum disk speed.
        """
        expected_index = 0
        buffer = {}
        batch_chunks = []
        
        while expected_index < total_nodes:
            node_index, chunk_data = await queue.get()
            buffer[node_index] = chunk_data
            queue.task_done()
            
            # Flush the buffer into SQLite as long as the expected consecutive index is ready
            while expected_index in buffer:
                ready_chunk = buffer.pop(expected_index)
                if ready_chunk is not None:
                    batch_chunks.append(ready_chunk)
                    if len(batch_chunks) >= 50:
                        self.db.insert_parent_chunks_bulk(batch_chunks)
                        last_title = batch_chunks[-1]['hierarchy'][-1] if batch_chunks[-1].get('hierarchy') else ''
                        for c in batch_chunks:
                            logger.info(f"Saved Parent Chunk (Ordered): {c['parent_id']} | Hierarchy: {c['hierarchy'][-1]}")
                        if on_progress:
                            pct = round((expected_index / total_nodes) * 100)
                            on_progress(
                                "parsing", expected_index, total_nodes,
                                f"تم استخراج {expected_index}/{total_nodes} باب ({pct}%)",
                                f"حفظ الباب {expected_index}: {last_title}"
                            )
                        batch_chunks.clear()
                
                expected_index += 1

        # Flush any remaining chunks in batch
        if batch_chunks:
            self.db.insert_parent_chunks_bulk(batch_chunks)
            last_title = batch_chunks[-1]['hierarchy'][-1] if batch_chunks[-1].get('hierarchy') else ''
            for c in batch_chunks:
                logger.info(f"Saved Parent Chunk (Ordered): {c['parent_id']} | Hierarchy: {c['hierarchy'][-1]}")
            if on_progress:
                on_progress(
                    "parsing", total_nodes, total_nodes,
                    f"اكتمل حفظ جميع الأبواب ({total_nodes}) بنجاح!",
                    f"حفظ الباب الأخير: {last_title}"
                )
            batch_chunks.clear()

    def _build_node_boundaries(self, titletree: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Traverses the titletree to build exact start/end pages and full hierarchy.
        Assumes titletree is ordered as it appears in the book.
        """
        nodes = []
        current_hierarchy = []
        
        for i, item in enumerate(titletree):
            level = item.get('level', 1)
            title_text = item.get('title', '').strip()
            
            # Adjust hierarchy based on level
            if level <= len(current_hierarchy):
                current_hierarchy = current_hierarchy[:level-1]
            
            while len(current_hierarchy) < level - 1:
                current_hierarchy.append("")
                
            current_hierarchy.append(title_text)
            
            start_page = item.get('page', 1)
            
            end_page = start_page
            if i + 1 < len(titletree):
                next_item = titletree[i + 1]
                next_start_page = next_item.get('page', start_page)
                end_page = next_start_page
            else:
                end_page = start_page + 50
                
            nodes.append({
                'id': item.get('id', f"node_{i}"),
                'text': title_text,
                'hierarchy': current_hierarchy.copy(),
                'start_page': start_page,
                'end_page': end_page
            })
            
        return nodes

    async def _fetch_single_page(
        self, client: httpx.AsyncClient, book_id: int, pg_num: int, semaphore: asyncio.Semaphore
    ) -> Optional[str]:
        """
        Fetches a single page with:
        1. In-memory cache check (instant, 0ms)
        2. In-flight SingleFlight deduplication (if already downloading, await same future)
        3. Persistent SQLite cache check (instant, <1ms)
        4. Network HTTP request with Exponential Backoff on 429 / timeouts
        """
        cache_key = (book_id, pg_num)

        # 1. In-memory cache
        if cache_key in self._page_cache:
            return self._page_cache[cache_key]

        # 2. In-flight deduplication
        if cache_key in self._in_flight:
            return await self._in_flight[cache_key]

        # 3. Persistent SQLite cache check
        try:
            cached_text = self.db.get_cached_page(book_id, pg_num)
            if cached_text is not None:
                self._page_cache[cache_key] = cached_text
                return cached_text
        except Exception as e:
            logger.debug(f"DB cache check error: {e}")

        # 4. Initiate single flight fetch
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._in_flight[cache_key] = future

        try:
            url = f"{self.base_url}/page?book_id={book_id}&pg={pg_num}&{self.version}"
            max_retries = 6
            backoff = 1.5
            cleaned_text = None

            for attempt in range(max_retries):
                async with semaphore:
                    # Micro-delay to avoid spike bursts on Cloudflare rate limits
                    await asyncio.sleep(0.04)
                    try:
                        resp = await client.get(url)
                    except (httpx.RequestError, httpx.TimeoutException) as req_err:
                        if attempt == max_retries - 1:
                            logger.error(f"Network error page {pg_num} (attempt {attempt+1}/{max_retries}): {req_err}")
                            break
                        await asyncio.sleep(backoff)
                        backoff *= 1.8
                        continue

                if resp.status_code == 200:
                    page_data = resp.json()
                    raw_text = page_data.get('text', '')
                    cleaned_text = self._clean_html(raw_text)
                    break
                elif resp.status_code == 404:
                    cleaned_text = None
                    break
                elif resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                    logger.warning(
                        f"Rate limit 429 on page {pg_num}. Backing off for {delay:.1f}s (attempt {attempt+1}/{max_retries})..."
                    )
                    await asyncio.sleep(delay)
                    backoff = min(backoff * 2.0, 15.0)
                else:
                    logger.warning(f"Unexpected status {resp.status_code} for page {pg_num}")
                    await asyncio.sleep(backoff)
                    backoff *= 1.5

            if cleaned_text is not None:
                self._page_cache[cache_key] = cleaned_text
                try:
                    self.db.save_cached_page(book_id, pg_num, cleaned_text)
                except Exception as e:
                    logger.warning(f"Could not persist page {pg_num} to cache DB: {e}")

            future.set_result(cleaned_text)
            return cleaned_text
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)
            raise
        finally:
            self._in_flight.pop(cache_key, None)

    async def _process_node(
        self, client: httpx.AsyncClient, node: Dict[str, Any], node_index: int,
        all_nodes: List[Dict], metadata: Dict[str, Any], volumes: List[str],
        volume_bounds: Dict[str, List[int]], semaphore: asyncio.Semaphore, queue: asyncio.Queue
    ):
        start_pg = node['start_page']
        end_pg = node['end_page']
        book_id = metadata['book_id']

        # Fetch all pages for this node concurrently using the deduplicated/cached fetcher
        page_tasks = [
            self._fetch_single_page(client, book_id, pg_num, semaphore)
            for pg_num in range(start_pg, end_pg + 1)
        ]
        page_texts = await asyncio.gather(*page_tasks)

        page_blocks = []
        for pg_num, text in zip(range(start_pg, end_pg + 1), page_texts):
            if not text:
                continue

            # Separate main text from page footnotes BEFORE mid-page slicing
            page_main, page_fn = self._split_page_footnotes(text)

            # Smart Split Logic for mid-page transitions on the MAIN text
            if pg_num == start_pg and node_index > 0:
                page_main = self._get_text_after_title(page_main, node['text'])

            if pg_num == end_pg and node_index < len(all_nodes) - 1:
                next_title = all_nodes[node_index + 1]['text']
                page_main = self._get_text_before_title(page_main, next_title)

            page_main = page_main.strip()
            page_fn = page_fn.strip()

            # Clean trailing orphan opening title span tags if left behind in page_main
            page_main = re.sub(r'<span\s+data-type=["\']title["\'][^>]*>\s*$', '', page_main).strip()

            # Filter page_fn to include only footnotes referenced in page_main on boundary pages
            if page_fn and (pg_num == start_pg or pg_num == end_pg):
                page_fn = self._filter_page_footnotes(page_main, page_fn)

            if page_main:
                # Prepend page marker tag for AI/RAG page tracking and UI display
                page_marker = f'<span data-type="page" data-page="{pg_num}">[ص: {pg_num}]</span>'
                page_main = f"{page_marker}\n{page_main}"

                if page_fn:
                    page_blocks.append(f"{page_main}\n_________\n{page_fn}")
                else:
                    page_blocks.append(page_main)

        full_content = "\n\n".join(page_blocks).strip()

        if full_content:
            part = 1
            for vol_id, bounds in volume_bounds.items():
                if len(bounds) >= 2 and bounds[0] <= start_pg <= bounds[1]:
                    try:
                        part = int(vol_id)
                    except ValueError:
                        pass
                    break

            chunk_data = metadata.copy()
            chunk_num = node_index + 1
            chunk_data['parent_id'] = f"parent_{book_id}_{start_pg}__{chunk_num}"
            chunk_data['hierarchy'] = node['hierarchy']
            chunk_data['content'] = full_content
            chunk_data['page_id'] = start_pg
            chunk_data['part'] = part
            chunk_data['total_parts'] = len(volumes) if volumes else 1
            chunk_data['source_url'] = f"https://app.turath.io/book/{book_id}?page={start_pg}"

            await queue.put((node_index, chunk_data))
        else:
            await queue.put((node_index, None))

    def _split_page_footnotes(self, text: str) -> Tuple[str, str]:
        if not text:
            return "", ""
        if '\n_________\n' in text:
            parts = text.split('\n_________\n', 1)
            return parts[0].strip(), parts[1].strip()
        return text.strip(), ""

    def _clean_html(self, text: str) -> str:
        if not text:
            return ""
        # 1. Normalize line breaks
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # 2. Strip noisy HTML tags while preserving title & poetry spans
        text = re.sub(r'</?(?!span\b)[a-zA-Z0-9]+[^>]*>', ' ', text)

        # 3. Clean excess horizontal whitespace per line while strictly preserving all newlines
        lines = [re.sub(r'[^\S\n]+', ' ', line).strip() for line in text.split('\n')]
        return '\n'.join(lines).strip()

    def _build_diacritic_regex(self, title: str) -> re.Pattern:
        """
        Builds and caches a regex pattern that matches an Arabic title,
        ignoring diacritics (Tashkeel) and HTML tags, safely escaping special characters.
        """
        if title in self._regex_cache:
            return self._regex_cache[title]

        clean_title = re.sub(r'[\u064B-\u065F]', '', title)
        words = clean_title.strip().split()
        diacritic = r'(?:[\u064B-\u065F]|<[^>]+>)*'

        regex_words = []
        for word in words:
            regex_word = diacritic.join([re.escape(c) for c in word]) + diacritic
            regex_words.append(regex_word)

        between_words = r'(?:\s|<[^>]+>)+'
        final_pattern = between_words.join(regex_words)
        try:
            pattern = re.compile(final_pattern)
        except re.error:
            pattern = re.compile(re.escape(title))

        self._regex_cache[title] = pattern
        return pattern

    def _get_text_after_title(self, text: str, title: str) -> str:
        """
        Fuzzy split: find the title in the page (ignoring Tashkeel) and return everything AFTER it (including it).
        Also includes any opening <span data-type="title"...> that immediately precedes the title.
        """
        pattern = self._build_diacritic_regex(title)
        match = pattern.search(text)
        if match:
            start_pos = match.start()
            prefix = text[:start_pos]
            tag_match = re.search(r'<span\s+data-type=["\']title["\'][^>]*>\s*$', prefix)
            if tag_match:
                start_pos = tag_match.start()
            return text[start_pos:].strip()
        return text

    def _get_text_before_title(self, text: str, next_title: str) -> str:
        """
        Fuzzy split: find the NEXT title in the page (ignoring Tashkeel) and return everything BEFORE it.
        Also strips any opening <span data-type="title"...> that immediately precedes the matched title.
        """
        pattern = self._build_diacritic_regex(next_title)
        match = pattern.search(text)
        if match:
            start_pos = match.start()
            prefix = text[:start_pos]
            tag_match = re.search(r'<span\s+data-type=["\']title["\'][^>]*>\s*$', prefix)
            if tag_match:
                start_pos = tag_match.start()
            return text[:start_pos].strip()
        return text

    def _extract_footnote_refs(self, main_text: str) -> set:
        arabic_to_eng = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')
        found_nums = set()
        
        # 1. Match explicit superscript/footnote markers wrapped in parens/brackets
        wrapped_matches = re.findall(r'[\(\[\^]+([\u0660-\u0669\d]+)[\)\]]+', main_text)
        for m in wrapped_matches:
            try:
                found_nums.add(int(m.translate(arabic_to_eng)))
            except ValueError:
                pass
                
        # 2. Match 1-2 digit inline/superscript numbers in text
        inline_matches = re.findall(r'(?:[^\d\u0660-\u0669]|^)([\u0660-\u0669\d]{1,2})(?:[^\d\u0660-\u0669]|$)', main_text)
        for m in inline_matches:
            try:
                found_nums.add(int(m.translate(arabic_to_eng)))
            except ValueError:
                pass

        return found_nums

    def _filter_page_footnotes(self, page_main: str, page_fn: str) -> str:
        if not page_fn or not page_main:
            return page_fn.strip() if page_fn else ""
        
        arabic_to_eng = str.maketrans('٠١٢٣٤٥٦٧٨٩', '0123456789')
        refs_in_main = self._extract_footnote_refs(page_main)
        
        fn_lines = page_fn.split('\n')
        filtered_lines = []
        
        current_fn_num = None
        keep_current = True
        seen_first = False
        
        for line in fn_lines:
            line_str = line.strip()
            if not line_str:
                continue
                
            # Check if line starts a footnote entry, e.g. '١ ', '1 ', '(^١)', '[١]', '١.', '1.'
            match = re.match(r'^\s*(?:[\(\[\^]*)([\u0660-\u0669\d]+)(?:[\)\]\.]*)\s+', line_str)
            if match:
                num_str = match.group(1).translate(arabic_to_eng)
                try:
                    fn_num = int(num_str)
                    if current_fn_num is not None and fn_num <= current_fn_num and seen_first:
                        keep_current = False
                    else:
                        keep_current = (fn_num in refs_in_main)
                        
                    if keep_current:
                        seen_first = True
                    current_fn_num = fn_num
                except ValueError:
                    pass
            
            if keep_current:
                filtered_lines.append(line)
                
        return '\n'.join(filtered_lines).strip()

