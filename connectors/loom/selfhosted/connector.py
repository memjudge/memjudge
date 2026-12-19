"""ClickHouse Loom connector (self-hosted HTTP memory server, v1 API).

Sends one turn per POST /v1/memory.set call in order and retrieves ranked memory
excerpts via POST /v1/memory.search (retrieved context only, never memory.ask).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import httpx

from memjudge.connectors.base import BaseConnector, Item, Retrieval, Usage, public_url
from memjudge.schema import Session


class Connector(BaseConnector):
    def __init__(self, keys: Mapping[str, str], settings: Mapping[str, Any]) -> None:
        super().__init__(keys, settings)
        base_url = str(self.settings.get("base_url") or "http://127.0.0.1:8080").rstrip("/")
        self.endpoint = public_url(base_url)
        self.org = str(self.settings.get("org") or "memjudge")
        self.agent = str(self.settings.get("agent") or "memjudge")
        self.user_id = str(self.settings.get("user_id") or "memjudge")
        self.search_mode = str(self.settings.get("search_mode") or "hybrid")
        timeout_s = float(self.settings.get("timeout_s", 60.0))

        headers: dict[str, str] = {"Content-Type": "application/json"}
        token = self.keys.get("LOOM_API_TOKEN") or os.environ.get("LOOM_API_TOKEN", "")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        self._http = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=timeout_s,
        )

    def reset(self, namespace: str) -> None:
        resp = self._http.post(
            "/v1/memory.clear",
            json={
                "org": self.org,
                "namespace": namespace,
                "agent": self.agent,
                "confirm_subject": self.agent,
            },
        )
        if resp.status_code != 404:
            resp.raise_for_status()

    def ingest(self, namespace: str, session: Session) -> Usage:
        calls = 0
        for turn in session.turns:
            ts = turn.timestamp or session.started_at
            ts_str = ts.isoformat() if ts is not None else ""
            prefix_parts = [p for p in (ts_str, turn.speaker) if p]
            value = f"[{' | '.join(prefix_parts)}] {turn.text}" if prefix_parts else turn.text

            tags = [
                f"session:{session.id}",
                f"turn:{turn.id}",
                f"speaker:{turn.speaker}",
            ]
            body: dict[str, Any] = {
                "org": self.org,
                "namespace": namespace,
                "agent": self.agent,
                "user_id": self.user_id,
                "memory_key": f"{session.id}/{turn.id}",
                "memory_type": "episodic",
                "value": value,
                "tags": tags,
            }
            if ts_str:
                body["valid_at"] = ts_str

            resp = self._http.post("/v1/memory.set", json=body)
            resp.raise_for_status()
            calls += 1

        return Usage(api_calls=calls)

    def retrieve(
        self,
        namespace: str,
        query: str,
        asked_at: datetime | None,
        budget_tokens: int,
        top_k: int,
    ) -> Retrieval:
        del asked_at, budget_tokens
        resp = self._http.post(
            "/v1/memory.search",
            json={
                "org": self.org,
                "namespace": namespace,
                "agent": self.agent,
                "user_id": self.user_id,
                "query": query,
                "top_k": top_k,
                "namespace_scope": "this",
                "search_mode": self.search_mode,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        raw_hits = data.get("results") or [] if isinstance(data, dict) else []

        items: list[Item] = []
        for hit in raw_hits[:top_k]:
            if not isinstance(hit, dict):
                continue
            text = str(
                hit.get("content_excerpt") or hit.get("value") or hit.get("text") or ""
            ).strip()
            if not text:
                continue
            score: float | None = None
            raw_score = hit.get("score")
            raw_dist = hit.get("distance")
            if isinstance(raw_score, (int, float)):
                score = float(raw_score)
            elif isinstance(raw_dist, (int, float)):
                score = 1.0 - float(raw_dist)

            turn_ids: list[str] = []
            raw_tags = hit.get("tags")
            if isinstance(raw_tags, list):
                for tag in raw_tags:
                    if isinstance(tag, str) and tag.startswith("turn:"):
                        turn_ids.append(tag.removeprefix("turn:"))

            items.append(Item(text=text, score=score, source_turn_ids=tuple(turn_ids)))

        context = "\n".join(item.text for item in items)
        return Retrieval(context=context, items=items, usage=Usage(api_calls=1))

    def close(self) -> None:
        self._http.close()
