"""Interfaces implemented by callers that supply language models or a vector index."""
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Document:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str | None = None

    def get_content(self) -> str:
        return self.content

    def get_metadata(self) -> dict[str, Any]:
        return self.metadata


class VectorStore(Protocol):
    def add_documents(self, documents: list[Document]) -> list[str]: ...

    async def search(self, user_id: str, query: str, *, k: int) -> list[tuple[Document, float]]: ...


class EmptyVectorIndex:
    """Use SQLite-only retrieval and keep the vector projection disabled."""

    def add_documents(self, documents: list[Document]) -> list[str]:
        return []

    async def search(self, user_id: str, query: str, *, k: int) -> list[tuple[Document, float]]:
        return []


class MemoryModel(Protocol):
    async def generate_response(self, **fields: Any) -> str: ...


class VoiceModel(Protocol):
    async def generate_response(self, prompt: str, *, use_json: bool) -> str: ...
