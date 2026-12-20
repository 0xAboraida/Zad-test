"""Phase 6: external fatwa tools layer (behind ENABLE_FATWA_MCP)."""

from .service import FatwaService, fatwa_service

__all__ = ["FatwaService", "fatwa_service"]
