"""
toc_parser.py
-------------
Parses Turath's titletree / headings structure into logical node boundaries
with exact start/end page spans and multi-level hierarchical paths.
"""

from typing import List, Dict, Any, Optional
from ..models import TurathNodeBoundary


class TurathTOCParser:
    """
    Parses hierarchical table of contents (headings) into structured boundaries.
    """

    @classmethod
    def parse_boundaries(
        cls,
        titletree: List[Dict[str, Any]],
        total_pages: Optional[int] = None
    ) -> List[TurathNodeBoundary]:
        """
        Traverses the headings list and constructs node boundaries with start and end pages.
        """
        boundaries: List[TurathNodeBoundary] = []
        current_hierarchy: List[str] = []

        for i, item in enumerate(titletree):
            level = item.get("level", 1)
            title = item.get("title", "").strip()

            # Maintain hierarchy trail
            if level <= len(current_hierarchy):
                current_hierarchy = current_hierarchy[:level - 1]

            while len(current_hierarchy) < level - 1:
                current_hierarchy.append("")

            current_hierarchy.append(title)

            start_page = item.get("page", 1)

            # End page is the start page of the next heading or full book bound
            if i + 1 < len(titletree):
                end_page = titletree[i + 1].get("page", start_page)
            else:
                end_page = max(start_page, total_pages) if total_pages else start_page + 10

            boundaries.append(
                TurathNodeBoundary(
                    node_id=str(item.get("id", f"node_{i}")),
                    title=title,
                    hierarchy=[h for h in current_hierarchy if h],
                    start_page=start_page,
                    end_page=end_page,
                    level=level
                )
            )

        return boundaries
