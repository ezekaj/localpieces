"""Pydantic request/response models."""
from typing import Optional, List
from enum import Enum
from pydantic import BaseModel, Field


class AssetType(str, Enum):
    TEXT = "text"
    CODE = "code"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"
    SNIPPET = "snippet"


class AssetCreate(BaseModel):
    content: str = Field(..., min_length=1)
    title: str = ""
    language: str = ""
    asset_type: Optional[AssetType] = None
    tags: List[str] = []
    annotation: str = ""


class AssetUpdate(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None
    language: Optional[str] = None
    asset_type: Optional[AssetType] = None
    tags: Optional[List[str]] = None
    annotation: Optional[str] = None


class SearchQuery(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=20, ge=1, le=100)
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    language: Optional[str] = None
    asset_type: Optional[AssetType] = None


class AssetResponse(BaseModel):
    id: str
    title: str
    content: str
    language: str
    asset_type: str = "code"
    source: str
    source_app: str
    tags: List[str]
    created_at: str
    updated_at: str
    annotation: str
    score: Optional[float] = None
    complexity_score: int = 0
    dependencies: List[str] = []
    # Integrated pipeline results
    analysis: Optional[dict] = None
    definitions: Optional[List[dict]] = None
    security_issues: Optional[List[dict]] = None
    definition_count: Optional[int] = None
    definition_names: Optional[List[str]] = None
    faiss_match: Optional[bool] = None
    flann_match: Optional[bool] = None


class SearchResponse(BaseModel):
    query: str
    results: List[AssetResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    version: str
    total_assets: int
    total_vectors: int
    clipboard_running: bool
    ocr_available: bool


class ClipboardToggle(BaseModel):
    enabled: bool


class SnippetExtractRequest(BaseModel):
    code: str = Field(..., min_length=1)
    language: str = "python"


class SnippetExtractResponse(BaseModel):
    snippets: List[dict]
    count: int


class ImportRequest(BaseModel):
    assets: List[AssetCreate]


class ExportResponse(BaseModel):
    assets: List[AssetResponse]
    count: int
    format: str = "json"
