"""
result_fusion.py
----------------
Reciprocal Rank Fusion (RRF) and multi-collection score aggregation.
Combines and normalizes retrieval candidates from parallel collections.
"""

from typing import List, Dict, Any


class ResultFusion:
    """
    Implements Reciprocal Rank Fusion (RRF) for combining ranked candidate lists.
    """

    @classmethod
    def rrf_merge(
        cls,
        ranked_lists: List[List[Dict[str, Any]]],
        k: int = 60,
        top_n: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Merges multiple ranked lists of candidate chunks using RRF scoring:
        score = sum(1 / (k + rank_i))
        """
        scores: Dict[str, float] = {}
        item_map: Dict[str, Dict[str, Any]] = {}

        for r_list in ranked_lists:
            for rank, item in enumerate(r_list, start=1):
                item_id = item.get("chunk_id") or item.get("id")
                if not item_id:
                    continue

                if item_id not in scores:
                    scores[item_id] = 0.0
                    item_map[item_id] = item.copy()
                else:
                    # Preserve all raw scores when the same chunk appears in multiple lists
                    existing = item_map[item_id]
                    for score_key in ("dense_score", "sparse_score", "rerank_score", "collection_rrf_score"):
                        if existing.get(score_key) is None and item.get(score_key) is not None:
                            existing[score_key] = item[score_key]
                        elif (
                            item.get(score_key) is not None
                            and existing.get(score_key) is not None
                            and float(item[score_key]) > float(existing[score_key])
                        ):
                            existing[score_key] = item[score_key]

                scores[item_id] += 1.0 / (k + rank)

        # Sort by accumulated RRF score descending
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        results = []
        for i_id in sorted_ids[:top_n]:
            entry = item_map[i_id].copy()
            entry["rrf_score"] = scores[i_id]
            results.append(entry)

        return results
