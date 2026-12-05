"""Metadata returned by hosted discovery. Search answer text is never evidence."""

from __future__ import annotations

from pydantic import BaseModel, Field

from crewforge.schemas import UsageMetrics


class Candidate(BaseModel):
    url: str
    title: str | None = None


class Citation(Candidate):
    start_index: int = Field(ge=0)
    end_index: int = Field(ge=0)


class SearchResult(BaseModel):
    sources: list[Candidate]
    citations: list[Citation]
    search_actions: int
    usage: UsageMetrics
    returned_model: str


def receipt_sources(output) -> tuple[list[Candidate], list[Citation]]:
    sources, citations = [], []
    for item in output:
        if item.type == "web_search_call":
            for source in getattr(item.action, "sources", None) or []:
                if url := getattr(source, "url", None):
                    sources.append(Candidate(url=url, title=getattr(source, "title", None)))
        elif item.type == "message":
            for part in item.content:
                for a in getattr(part, "annotations", []):
                    if a.type == "url_citation":
                        citations.append(
                            Citation(
                                url=a.url,
                                title=a.title,
                                start_index=a.start_index,
                                end_index=a.end_index,
                            )
                        )
    return sources, citations
