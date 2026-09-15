from enum import Enum
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any, Annotated
import operator

# ------------------------------
# ------------ Enums------------
# ------------------------------
class RouteType(str, Enum):
    SCHOLARLY = "scholarly"           
    SYSTEM_INFO = "system_info"       
    CHIT_CHAT = "chit_chat"           
    OUT_OF_DOMAIN = "out_of_domain"   
    UNSAFE = "unsafe"                 
    AMBIGUOUS = "ambiguous"           

class DomainType(str, Enum):
    FIQH = "فقه"
    USOOL_AL_FIQH = "أصول الفقه والقواعد الفقهية"
    AQEEDAH = "العقيدة"
    TAFSEER = "التفسير"
    HADITH = "الحديث"
    SEERAH = "السيرة"
    LANGUAGE_SCIENCES = "علوم اللغة"
    HISTORY = "التاريخ"
    QURAN_SCIENCES = "علوم القرآن"
    TAZKIYAH = "الرقائق والآداب والأذكار"
    SIYASAH = "السياسة الشرعية والقضاء"


# ------------------------------
# --------- Sub-Models ---------
# ------------------------------
class SearchFilters(BaseModel):
    madhhab: Optional[str] = None
    author: Optional[str] = None
    book: Optional[str] = None
    kitab: Optional[str] = None

class DocumentMetadata(BaseModel):
    domain: Optional[str] = None
    madhhab: Optional[str] = None
    book_title: Optional[str] = None
    author: Optional[str] = None
    part: Optional[str] = None
    page_id: Optional[int] = None
    hierarchy: Optional[Any] = None
    
class RetrievedDocument(BaseModel):
    parent_id: str = ""
    content: str = ""                      
    original_content: str = ""            
    score: float = 0.0
    metadata: DocumentMetadata
    triggered_by: List[str] = Field(default_factory=list)


class Citation(BaseModel):
    index: int
    book_title: str = ""
    author: str = ""
    madhhab: Optional[str] = None
    part: Optional[str] = None
    page_id: Optional[int] = None
    hierarchy: Optional[Any] = None        
    source_url: Optional[str] = None


class AgentTrace(BaseModel):
    agent_name: str
    decision: str
    duration_seconds: float = 0.0

# ------------------------------
# -------- Main State ---------- 
# ------------------------------
class ZadAgentState(BaseModel):
    """الحالة المركزية التي تنتقل بين جميع وكلاء النظام."""
    # 1. Input
    query: str = Field(..., description="سؤال المستخدم الأصلي")
    session_id: Optional[str] = None
    chat_history: List[Dict[str, str]] = Field(default_factory=list, description="تاريخ المحادثة الأخير لفهم السياق")

    # 2. Routing
    route: RouteType = RouteType.SCHOLARLY
    domain: Optional[DomainType] = None
    early_response: Optional[str] = None
    
    # 3. Planning
    search_queries: List[str] = Field(default_factory=list)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    
    # 4. Retrieval & Evaluation
    retrieved_docs: List[RetrievedDocument] = Field(default_factory=list)
    iteration_count: int = 0
    is_sufficient: bool = False
    
    # 5. Output
    final_answer: str = ""
    citations: List[Citation] = Field(default_factory=list)

    # 6. Debug & Tracing            
    trace: Annotated[List[AgentTrace], operator.add] = Field(default_factory=list)

    # 7. Error Handling
    error: Optional[str] = None

    # 8. Configuration
    model_name: str = "openai-gpt-oss-20b"