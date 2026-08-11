from pydantic import BaseModel


class ChatTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class QueryRequest(BaseModel):
    query: str
    history: list[ChatTurn] = []


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: float
    provider_used: str
    trace: list[str]


class IngestURLRequest(BaseModel):
    url: str


class IngestGitHubRequest(BaseModel):
    repo: str  # "owner/name"
    branch: str = "main"


class IngestResponse(BaseModel):
    chunks_ingested: int
    total_chunks_in_store: int
