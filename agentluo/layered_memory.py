from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import date, datetime, timedelta, timezone as dt_timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .models import (
    Conversation,
    DailyMemoryJournal,
    LongTermMemory,
    MemoryEpisode,
    MemoryJob,
    User,
)
from .adapters import Document, MemoryModel, VectorStore


DEFAULT_TIMEZONE = "America/New_York"
MEMORY_KINDS = {
    "profile_fact",
    "past_story",
    "shared_episode",
    "assistant_self",
    "relationship",
    "commitment",
    "pinned",
}
HIGH_PRIORITY_FLOORS = {
    "past_story": 0.75,
    "relationship": 0.80,
    "commitment": 0.80,
    "assistant_self": 0.70,
    "pinned": 1.0,
}
MEMORY_LABELS = {
    "profile_fact": ("用户事实", "用户曾说"),
    "past_story": ("过去经历", "用户曾说"),
    "shared_episode": ("共同经历", "共同经历"),
    "assistant_self": ("天依自身记忆", "洛天依曾说"),
    "relationship": ("关系记忆", "共同经历"),
    "commitment": ("承诺", "共同经历"),
    "pinned": ("置顶记忆", "明确记忆"),
    "daily_journal": ("每日记忆", "AI日记"),
    "episode": ("话题事件", "AI摘要"),
}

EMOTION_OWNER_ALIASES = {
    "user": "user",
    "用户": "user",
    "luotianyi": "luotianyi",
    "assistant": "luotianyi",
    "agent": "luotianyi",
    "洛天依": "luotianyi",
    "天依": "luotianyi",
    "shared": "shared",
    "共同": "shared",
    "双方": "shared",
}
EMOTION_PERSISTENCE_ALIASES = {
    "transient": "transient",
    "短暂": "transient",
    "即时": "transient",
    "day": "day",
    "当天": "day",
    "当日": "day",
    "cross_day": "cross_day",
    "跨日": "cross_day",
    "长期": "cross_day",
}
EMOTION_RESOLUTION_ALIASES = {
    "open": "open",
    "未解决": "open",
    "partially_resolved": "partially_resolved",
    "部分缓和": "partially_resolved",
    "部分解决": "partially_resolved",
    "resolved": "resolved",
    "已缓和": "resolved",
    "已解决": "resolved",
    "uncertain": "uncertain",
    "不确定": "uncertain",
}


def _utc_now() -> datetime:
    return datetime.now(dt_timezone.utc).replace(tzinfo=None)


def _safe_zoneinfo(name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(name or DEFAULT_TIMEZONE)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo(DEFAULT_TIMEZONE)


def _json_loads(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return default
    return parsed


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _clamp(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


def _clean_text(value: Any, max_chars: int = 4000) -> str:
    text = str(value or "").strip()
    return text[:max_chars]


def _clean_string_list(value: Any, limit: int = 20) -> List[str]:
    if not isinstance(value, list):
        return []
    result: List[str] = []
    seen = set()
    for item in value:
        text = _clean_text(item, 300)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
        if len(result) >= limit:
            break
    return result


def _clean_emotional_beats(
    value: Any,
    *,
    source_ids: Sequence[str],
    source_field: str,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []

    known_source_ids = [
        str(item).strip()
        for item in source_ids
        if str(item).strip()
    ]
    known_source_set = set(known_source_ids)
    result: List[Dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        owner_raw = _clean_text(item.get("owner"), 40).lower()
        owner = EMOTION_OWNER_ALIASES.get(owner_raw, "")
        feeling = _clean_text(item.get("feeling"), 240)
        if not owner or not feeling:
            continue

        persistence_raw = _clean_text(item.get("persistence"), 40).lower()
        resolution_raw = _clean_text(item.get("resolution"), 60).lower()
        requested_sources = item.get(source_field)
        selected_sources = []
        if isinstance(requested_sources, list):
            selected_sources = [
                str(source_id).strip()
                for source_id in requested_sources
                if str(source_id).strip() in known_source_set
            ]
        if not selected_sources:
            selected_sources = known_source_ids

        result.append({
            "owner": owner,
            "feeling": feeling,
            "cause": _clean_text(item.get("cause"), 320),
            "change": _clean_text(item.get("change"), 240),
            "relationship_effect": _clean_text(item.get("relationship_effect"), 320),
            "persistence": EMOTION_PERSISTENCE_ALIASES.get(
                persistence_raw,
                "transient",
            ),
            "resolution": EMOTION_RESOLUTION_ALIASES.get(
                resolution_raw,
                "uncertain",
            ),
            "confidence": _clamp(item.get("confidence"), 0.7),
            "evidence": _clean_text(item.get("evidence"), 320),
            source_field: list(dict.fromkeys(selected_sources))[:50],
        })
        if len(result) >= limit:
            break
    return result


def _fingerprint(*parts: Any) -> str:
    raw = "\x1f".join(str(part or "") for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalise_content(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip()).lower()


class LayeredMemoryService:
    """SQL-authoritative episodic, daily, and long-term companion memory."""

    def __init__(self, config: Dict[str, Any] | None = None, *, episode_model: MemoryModel | None = None,
                 journal_model: MemoryModel | None = None, reranker: MemoryModel | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.logger = logging.getLogger("LayeredMemoryService")
        self.character_persona = ""
        self.max_retrieval_candidates = int(self.config.get("max_retrieval_candidates", 20))
        self.max_prompt_memories = int(self.config.get("max_prompt_memories", 6))
        self.rerank_timeout_seconds = float(self.config.get("rerank_timeout_seconds", 3.0))
        self.allow_raw_conversation_fallback = bool(
            self.config.get("allow_raw_conversation_fallback", False)
        )
        self.episode_llm = episode_model
        self.daily_llm = journal_model
        self.rerank_llm = reranker

    def set_character_persona(self, persona: str) -> None:
        self.character_persona = _clean_text(persona, 12000)

    def get_user_timezone(self, db: Session, user_id: str) -> str:
        user = db.query(User).filter(User.uuid == user_id).first()
        return (getattr(user, "timezone", None) or DEFAULT_TIMEZONE) if user else DEFAULT_TIMEZONE

    def current_local_date(self, db: Session, user_id: str, now_utc: datetime | None = None) -> str:
        timezone_name = self.get_user_timezone(db, user_id)
        aware_utc = (now_utc or _utc_now()).replace(tzinfo=dt_timezone.utc)
        return aware_utc.astimezone(_safe_zoneinfo(timezone_name)).strftime("%Y-%m-%d")

    def update_timezone(
        self,
        db: Session,
        user_id: str,
        timezone_name: str,
        source: str,
        *,
        commit: bool = True,
    ) -> bool:
        timezone_name = _clean_text(timezone_name, 80)
        try:
            ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError):
            self.logger.warning("Ignored invalid user timezone: %s", timezone_name)
            return False
        user = db.query(User).filter(User.uuid == user_id).first()
        if user is None:
            return False
        user.timezone = timezone_name
        user.timezone_updated_at = _utc_now()
        user.timezone_source = _clean_text(source, 300) or "explicit_dialogue"
        if commit:
            db.commit()
        return True

    async def record_episode(
        self,
        db: Session,
        vector_store: VectorStore,
        user_id: str,
        current_dialogue: str,
        source_conversation_ids: Sequence[str] | None = None,
        related_memories: Sequence[str] | None = None,
        *,
        local_date: str | None = None,
        timezone_name: str | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        commit: bool = True,
    ) -> MemoryEpisode:
        dialogue = _clean_text(current_dialogue, 50000)
        source_ids = sorted({str(item).strip() for item in (source_conversation_ids or []) if str(item).strip()})
        source_key = "|".join(source_ids) if source_ids else _normalise_content(dialogue)
        source_fingerprint = _fingerprint(user_id, source_key)
        existing = (
            db.query(MemoryEpisode)
            .filter(
                MemoryEpisode.user_id == user_id,
                MemoryEpisode.source_fingerprint == source_fingerprint,
            )
            .first()
        )
        if existing is not None:
            return existing

        local_date_was_explicit = local_date is not None
        timezone_name = timezone_name or self.get_user_timezone(db, user_id)
        now_utc = ended_at or _utc_now()
        if local_date is None:
            local_date = now_utc.replace(tzinfo=dt_timezone.utc).astimezone(
                _safe_zoneinfo(timezone_name)
            ).strftime("%Y-%m-%d")

        payload = await self._analyse_episode(
            dialogue=dialogue,
            local_date=local_date,
            timezone_name=timezone_name,
            related_memories=list(related_memories or []),
        )
        timezone_update = payload.get("timezone_update")
        if isinstance(timezone_update, dict):
            should_update = bool(timezone_update.get("should_update"))
            confidence = _clamp(timezone_update.get("confidence"), 0.0)
            explicit_evidence = _clean_text(timezone_update.get("explicit_evidence"), 300)
            candidate_timezone = _clean_text(timezone_update.get("timezone"), 80)
            if should_update and confidence >= 0.85 and explicit_evidence and candidate_timezone:
                if self.update_timezone(
                    db,
                    user_id,
                    candidate_timezone,
                    explicit_evidence,
                    commit=False,
                ):
                    timezone_name = candidate_timezone
                    if not local_date_was_explicit:
                        local_date = self.current_local_date(db, user_id, now_utc)

        memory_kinds = [kind for kind in _clean_string_list(payload.get("memory_kinds")) if kind in MEMORY_KINDS]
        importance = self._apply_importance_floor(
            _clamp(payload.get("importance"), 0.2),
            memory_kinds,
        )
        episode = MemoryEpisode(
            user_id=user_id,
            local_date=local_date,
            timezone=timezone_name,
            started_at=started_at or now_utc,
            ended_at=ended_at or now_utc,
            summary=_clean_text(payload.get("summary"), 3000) or self._fallback_summary(dialogue),
            topics_json=_json_dumps(_clean_string_list(payload.get("topics"))),
            participants_json=_json_dumps(_clean_string_list(payload.get("participants")) or ["用户", "洛天依"]),
            primary_emotion=_clean_text(payload.get("primary_emotion"), 80),
            emotional_salience=_clamp(payload.get("emotional_salience"), 0.1),
            emotional_beats_json=_json_dumps(_clean_emotional_beats(
                payload.get("emotional_beats"),
                source_ids=source_ids,
                source_field="evidence_source_ids",
            )),
            importance=importance,
            importance_reasons_json=_json_dumps(_clean_string_list(payload.get("importance_reasons"))),
            memory_kinds_json=_json_dumps(memory_kinds),
            source_conversation_ids_json=_json_dumps(source_ids),
            source_fingerprint=source_fingerprint,
            status="active",
        )
        db.add(episode)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            return (
                db.query(MemoryEpisode)
                .filter(
                    MemoryEpisode.user_id == user_id,
                    MemoryEpisode.source_fingerprint == source_fingerprint,
                )
                .one()
            )

        new_memories: List[LongTermMemory] = []
        for candidate in payload.get("long_term_memories") or []:
            if not isinstance(candidate, dict):
                continue
            memory = self._upsert_long_term_candidate(
                db=db,
                user_id=user_id,
                episode=episode,
                source_ids=source_ids,
                candidate=candidate,
            )
            if memory is not None and memory.vector_document_id is None and memory.status == "active":
                new_memories.append(memory)

        if commit:
            db.commit()
        else:
            db.flush()

        for memory in new_memories:
            await self._project_long_term_memory(db, vector_store, memory, commit=commit)
        return episode

    async def _analyse_episode(
        self,
        *,
        dialogue: str,
        local_date: str,
        timezone_name: str,
        related_memories: List[str],
    ) -> Dict[str, Any]:
        if self.episode_llm is None:
            return self._fallback_episode_payload(dialogue)
        try:
            response = await self.episode_llm.generate_response(
                use_json=True,
                current_dialogue=dialogue,
                local_date=local_date,
                current_timezone=timezone_name,
                related_memories=_json_dumps(related_memories[:10]),
                character_persona=self.character_persona,
            )
            payload = self._parse_json_object(response)
            if not payload.get("summary"):
                payload["summary"] = self._fallback_summary(dialogue)
            return payload
        except Exception as exc:
            self.logger.warning("Episode analysis failed; storing fallback episode: %s", exc)
            return self._fallback_episode_payload(dialogue)

    def _upsert_long_term_candidate(
        self,
        *,
        db: Session,
        user_id: str,
        episode: MemoryEpisode,
        source_ids: List[str],
        candidate: Dict[str, Any],
    ) -> Optional[LongTermMemory]:
        kind = _clean_text(candidate.get("kind"), 60)
        content = _clean_text(candidate.get("content"), 1200)
        if kind not in MEMORY_KINDS or not content:
            return None
        fingerprint = _fingerprint(user_id, kind, _normalise_content(content))
        existing = (
            db.query(LongTermMemory)
            .filter(
                LongTermMemory.user_id == user_id,
                LongTermMemory.content_fingerprint == fingerprint,
            )
            .first()
        )
        importance = self._apply_importance_floor(_clamp(candidate.get("importance"), episode.importance), [kind])
        salience = _clamp(candidate.get("emotional_salience"), episode.emotional_salience)
        confidence = _clamp(candidate.get("confidence"), 0.7)
        persona_consistent = bool(candidate.get("persona_consistent", kind != "assistant_self"))
        status = "active"
        if kind == "assistant_self" and not persona_consistent:
            status = "pending_review"
        pinned = kind == "pinned" or bool(candidate.get("pinned"))

        if existing is not None:
            existing.importance = max(existing.importance or 0.0, importance)
            existing.emotional_salience = max(existing.emotional_salience or 0.0, salience)
            existing.confidence = max(existing.confidence or 0.0, confidence)
            existing.pinned = bool(existing.pinned or pinned)
            episode_ids = set(_json_loads(existing.source_episode_ids_json, []))
            episode_ids.add(episode.uuid)
            existing.source_episode_ids_json = _json_dumps(sorted(episode_ids))
            conversation_ids = set(_json_loads(existing.source_conversation_ids_json, []))
            conversation_ids.update(source_ids)
            existing.source_conversation_ids_json = _json_dumps(sorted(conversation_ids))
            if existing.status == "pending_review" and status == "active":
                existing.status = "active"
            return existing

        memory = LongTermMemory(
            user_id=user_id,
            kind=kind,
            content=content,
            content_fingerprint=fingerprint,
            local_date=episode.local_date,
            importance=importance,
            emotional_salience=salience,
            confidence=confidence,
            importance_reason=_clean_text(candidate.get("reason"), 800),
            pinned=pinned,
            status=status,
            source_episode_ids_json=_json_dumps([episode.uuid]),
            source_conversation_ids_json=_json_dumps(source_ids),
            metadata_json=_json_dumps({"persona_consistent": persona_consistent}),
        )
        db.add(memory)
        db.flush()
        return memory

    async def _project_long_term_memory(
        self,
        db: Session,
        vector_store: VectorStore,
        memory: LongTermMemory,
        *,
        commit: bool,
    ) -> None:
        if memory.status != "active" or memory.vector_document_id:
            return
        metadata = {
            "user_id": memory.user_id,
            "memory_type": memory.kind,
            "memory_kind": memory.kind,
            "long_term_memory_id": memory.uuid,
            "local_date": memory.local_date or "",
            "timestamp": memory.local_date or "",
            "importance": float(memory.importance or 0.0),
            "emotional_salience": float(memory.emotional_salience or 0.0),
            "pinned": bool(memory.pinned),
            "source": "layered_memory",
        }
        try:
            ids = await asyncio.to_thread(
                vector_store.add_documents,
                [Document(content=memory.content, metadata=metadata)],
            )
            if ids:
                memory.vector_document_id = ids[0]
                if commit:
                    db.commit()
                else:
                    db.flush()
        except Exception as exc:
            self.logger.warning(
                "Chroma projection failed for SQL memory %s; it remains rebuildable: %s",
                memory.uuid,
                exc,
            )

    async def close_day(
        self,
        db: Session,
        user_id: str,
        local_date: str,
        *,
        force: bool = False,
        commit: bool = True,
    ) -> Optional[DailyMemoryJournal]:
        episodes = (
            db.query(MemoryEpisode)
            .filter(
                MemoryEpisode.user_id == user_id,
                MemoryEpisode.local_date == local_date,
                MemoryEpisode.status == "active",
            )
            .order_by(MemoryEpisode.started_at.asc(), MemoryEpisode.created_at.asc())
            .all()
        )
        if not episodes:
            return None
        current_date = self.current_local_date(db, user_id)
        if not force and local_date >= current_date:
            return None
        episode_ids = [item.uuid for item in episodes]
        existing = (
            db.query(DailyMemoryJournal)
            .filter(
                DailyMemoryJournal.user_id == user_id,
                DailyMemoryJournal.local_date == local_date,
            )
            .first()
        )
        if existing is not None and _json_loads(existing.episode_ids_json, []) == episode_ids:
            return existing

        payload = await self._build_daily_payload(local_date, episodes)
        values = {
            "timezone": episodes[-1].timezone or self.get_user_timezone(db, user_id),
            "narrative": _clean_text(payload.get("narrative"), 8000)
            or "；".join(item.summary for item in episodes),
            "key_emotions_json": _json_dumps(_clean_string_list(payload.get("key_emotions"))),
            "emotional_arc_json": _json_dumps(_clean_emotional_beats(
                payload.get("emotional_arc"),
                source_ids=episode_ids,
                source_field="source_episode_ids",
                limit=12,
            )),
            "past_stories_json": _json_dumps(_clean_string_list(payload.get("past_stories"))),
            "relationship_changes_json": _json_dumps(_clean_string_list(payload.get("relationship_changes"))),
            "assistant_self_json": _json_dumps(_clean_string_list(payload.get("assistant_self"))),
            "open_threads_json": _json_dumps(_clean_string_list(payload.get("open_threads"))),
            "episode_ids_json": _json_dumps(episode_ids),
            "status": "active",
        }
        if existing is None:
            existing = DailyMemoryJournal(user_id=user_id, local_date=local_date, **values)
            db.add(existing)
        else:
            for key, value in values.items():
                setattr(existing, key, value)
        if commit:
            db.commit()
        else:
            db.flush()
        return existing

    async def _build_daily_payload(self, local_date: str, episodes: Sequence[MemoryEpisode]) -> Dict[str, Any]:
        compact_episodes = [
            {
                "id": item.uuid,
                "time": item.started_at.strftime("%H:%M") if item.started_at else "",
                "summary": item.summary,
                "topics": _json_loads(item.topics_json, []),
                "emotion": item.primary_emotion,
                "emotional_salience": item.emotional_salience,
                "emotional_beats": _json_loads(item.emotional_beats_json, []),
                "importance": item.importance,
                "memory_kinds": _json_loads(item.memory_kinds_json, []),
            }
            for item in episodes
        ]
        if self.daily_llm is None:
            return {"narrative": "；".join(item.summary for item in episodes)}
        try:
            response = await self.daily_llm.generate_response(
                use_json=True,
                local_date=local_date,
                episodes=_json_dumps(compact_episodes),
            )
            return self._parse_json_object(response)
        except Exception as exc:
            self.logger.warning("Daily journal generation failed for %s: %s", local_date, exc)
            return {"narrative": "；".join(item.summary for item in episodes)}

    async def catch_up_user_days(self, db: Session, user_id: str) -> int:
        current_date = self.current_local_date(db, user_id)
        dates = [
            row[0]
            for row in (
                db.query(MemoryEpisode.local_date)
                .filter(
                    MemoryEpisode.user_id == user_id,
                    MemoryEpisode.local_date < current_date,
                    MemoryEpisode.status == "active",
                )
                .distinct()
                .order_by(MemoryEpisode.local_date.asc())
                .all()
            )
        ]
        completed = 0
        for local_date in dates:
            if await self.close_day(db, user_id, local_date, commit=True):
                completed += 1
        return completed

    def build_daily_context(
        self,
        db: Session,
        user_id: str,
        *,
        max_raw_chars: int = 30000,
        journal_days: int = 1,
    ) -> Dict[str, Any]:
        timezone_name = self.get_user_timezone(db, user_id)
        local_date = self.current_local_date(db, user_id)
        conversations = (
            db.query(Conversation)
            .filter(
                Conversation.user_id == user_id,
                Conversation.type != "context_excluded",
                or_(
                    Conversation.local_date == local_date,
                    (
                        Conversation.local_date.is_(None)
                        & (func.date(Conversation.timestamp) == local_date)
                    ),
                ),
            )
            .order_by(Conversation.timestamp.asc())
            .all()
        )
        kept: List[Conversation] = []
        used = 0
        for item in reversed(conversations):
            cost = len(item.content or "") + 40
            if kept and used + cost > max_raw_chars:
                break
            kept.append(item)
            used += cost
        kept.reverse()
        kept_ids = {item.uuid for item in kept}

        summary_parts: List[str] = []
        prior_journals = (
            db.query(DailyMemoryJournal)
            .filter(
                DailyMemoryJournal.user_id == user_id,
                DailyMemoryJournal.local_date < local_date,
                DailyMemoryJournal.status == "active",
            )
            .order_by(DailyMemoryJournal.local_date.desc())
            .limit(max(0, journal_days))
            .all()
        )
        for journal in reversed(prior_journals):
            summary_parts.append(
                f"[{journal.local_date}每日记忆] {self._journal_retrieval_content(journal)}"
            )

        if len(kept) < len(conversations):
            episodes = (
                db.query(MemoryEpisode)
                .filter(
                    MemoryEpisode.user_id == user_id,
                    MemoryEpisode.local_date == local_date,
                    MemoryEpisode.status == "active",
                )
                .order_by(MemoryEpisode.started_at.asc())
                .all()
            )
            for episode in episodes:
                source_ids = set(_json_loads(episode.source_conversation_ids_json, []))
                if not source_ids or not source_ids.issubset(kept_ids):
                    summary_parts.append(
                        f"[{local_date}较早话题] {self._episode_retrieval_content(episode)}"
                    )

        return {
            "summary": "\n".join(summary_parts),
            "conversations": [
                {
                    "uuid": item.uuid,
                    "timestamp": item.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "source": item.source,
                    "content": item.content,
                    "type": item.type,
                    "meta_data": item.meta_data,
                    "local_date": item.local_date or local_date,
                    "timezone": item.timezone or timezone_name,
                }
                for item in kept
            ],
        }

    async def retrieve_context(
        self,
        db: Session,
        vector_store: VectorStore,
        user_id: str,
        queries: Sequence[str],
        *,
        k: int | None = None,
        search_mode: str = "embedding",
    ) -> List[str]:
        cleaned_queries = [_clean_text(item, 1000) for item in queries if _clean_text(item, 1000)]
        if not cleaned_queries:
            return []
        k = max(1, int(k or self.max_prompt_memories))
        query_text = "\n".join(cleaned_queries)
        temporal_dates = self._resolve_temporal_dates(db, user_id, query_text)
        if temporal_dates:
            temporal_hits = self._retrieve_temporal(db, user_id, temporal_dates, k)
            if temporal_hits:
                return temporal_hits

        mode = "precise" if str(search_mode or "").lower() == "precise" else "embedding"
        if mode == "precise":
            return await self._retrieve_precise_summaries(
                db=db,
                user_id=user_id,
                query_text=query_text,
                k=k,
            )

        preferred_kinds = self._preferred_kinds(query_text)
        candidates: Dict[str, Dict[str, Any]] = {}
        for query in cleaned_queries:
            try:
                vector_hits = await vector_store.search(
                    user_id,
                    query,
                    k=self.max_retrieval_candidates,
                )
            except Exception as exc:
                self.logger.debug("Layered vector search failed: %s", exc)
                vector_hits = []
            for doc, vector_score in vector_hits:
                metadata = doc.get_metadata() if hasattr(doc, "get_metadata") else {}
                memory_id = str(metadata.get("long_term_memory_id") or "")
                if memory_id:
                    canonical = (
                        db.query(LongTermMemory)
                        .filter(
                            LongTermMemory.uuid == memory_id,
                            LongTermMemory.user_id == user_id,
                        )
                        .first()
                    )
                    if canonical is None or canonical.status != "active":
                        continue
                content = _clean_text(doc.get_content() if hasattr(doc, "get_content") else "", 1600)
                key = memory_id or f"legacy:{getattr(doc, 'id', '') or _fingerprint(content)}"
                candidates[key] = {
                    "id": key,
                    "memory_id": memory_id,
                    "content": content,
                    "kind": str(metadata.get("memory_kind") or metadata.get("memory_type") or "legacy"),
                    "local_date": str(metadata.get("local_date") or metadata.get("event_date") or metadata.get("timestamp") or ""),
                    "vector_score": float(vector_score or 0.0),
                    "importance": _clamp(metadata.get("importance"), 0.4),
                    "emotional_salience": _clamp(metadata.get("emotional_salience"), 0.0),
                    "pinned": bool(metadata.get("pinned")),
                }

        sql_query = db.query(LongTermMemory).filter(
            LongTermMemory.user_id == user_id,
            LongTermMemory.status == "active",
        )
        if preferred_kinds:
            sql_query = sql_query.filter(LongTermMemory.kind.in_(preferred_kinds))
        sql_memories = sql_query.order_by(
            LongTermMemory.pinned.desc(),
            LongTermMemory.importance.desc(),
            LongTermMemory.updated_at.desc(),
        ).limit(500).all()
        terms = self._query_terms(query_text)
        for memory in sql_memories:
            lexical_score = self._lexical_score(memory.content, terms)
            key = memory.uuid
            existing = candidates.get(key, {})
            if not existing and lexical_score <= 0 and not memory.pinned:
                continue
            candidates[key] = {
                "id": key,
                "memory_id": memory.uuid,
                "content": memory.content,
                "kind": memory.kind,
                "local_date": memory.local_date or "",
                "vector_score": float(existing.get("vector_score", 0.0)),
                "lexical_score": lexical_score,
                "importance": float(memory.importance or 0.0),
                "emotional_salience": float(memory.emotional_salience or 0.0),
                "pinned": bool(memory.pinned),
            }

        ranked = list(candidates.values())
        for item in ranked:
            kind_bonus = 0.10 if item.get("kind") in preferred_kinds else 0.0
            item["score"] = (
                0.38 * float(item.get("vector_score", 0.0))
                + 0.26 * float(item.get("lexical_score", 0.0))
                + 0.17 * float(item.get("importance", 0.0))
                + 0.09 * float(item.get("emotional_salience", 0.0))
                + (0.05 if item.get("pinned") else 0.0)
                + kind_bonus
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)
        ranked = ranked[: self.max_retrieval_candidates]
        selected = await self._rerank(query_text, ranked, k)
        if not selected:
            selected = ranked[:k]
        if not selected:
            if self.allow_raw_conversation_fallback:
                return self._raw_conversation_fallback(db, user_id, terms, k)
            return []

        memory_ids = [item.get("memory_id") for item in selected if item.get("memory_id")]
        if memory_ids:
            now = _utc_now()
            for memory in db.query(LongTermMemory).filter(LongTermMemory.uuid.in_(memory_ids)).all():
                memory.access_count = (memory.access_count or 0) + 1
                memory.last_accessed_at = now
            db.commit()
        return [self._render_memory(item) for item in selected]

    async def _retrieve_precise_summaries(
        self,
        *,
        db: Session,
        user_id: str,
        query_text: str,
        k: int,
    ) -> List[str]:
        """Search only AI-authored journals, episodes, and canonical memories."""
        terms = self._query_terms(query_text)
        candidates: List[Dict[str, Any]] = []

        long_term_rows = (
            db.query(LongTermMemory)
            .filter(
                LongTermMemory.user_id == user_id,
                LongTermMemory.status == "active",
            )
            .order_by(
                LongTermMemory.pinned.desc(),
                LongTermMemory.importance.desc(),
                LongTermMemory.updated_at.desc(),
            )
            .limit(1000)
            .all()
        )
        for row in long_term_rows:
            lexical = self._lexical_score(row.content, terms)
            score = (
                0.56 * lexical
                + 0.23 * float(row.importance or 0.0)
                + 0.13 * float(row.emotional_salience or 0.0)
                + (0.08 if row.pinned else 0.0)
            )
            candidates.append({
                "id": f"long_term:{row.uuid}",
                "memory_id": row.uuid,
                "content": row.content,
                "kind": row.kind,
                "local_date": row.local_date or "",
                "score": score,
                "lexical_score": lexical,
                "importance": float(row.importance or 0.0),
                "emotional_salience": float(row.emotional_salience or 0.0),
                "pinned": bool(row.pinned),
            })

        episode_rows = (
            db.query(MemoryEpisode)
            .filter(
                MemoryEpisode.user_id == user_id,
                MemoryEpisode.status == "active",
            )
            .order_by(MemoryEpisode.importance.desc(), MemoryEpisode.started_at.desc())
            .limit(2000)
            .all()
        )
        for row in episode_rows:
            content = self._episode_retrieval_content(row)
            lexical = self._lexical_score(content, terms)
            score = (
                0.62 * lexical
                + 0.23 * float(row.importance or 0.0)
                + 0.15 * float(row.emotional_salience or 0.0)
            )
            candidates.append({
                "id": f"episode:{row.uuid}",
                "content": content,
                "kind": "episode",
                "local_date": row.local_date or "",
                "score": score,
                "lexical_score": lexical,
                "importance": float(row.importance or 0.0),
                "emotional_salience": float(row.emotional_salience or 0.0),
                "pinned": False,
            })

        journal_rows = (
            db.query(DailyMemoryJournal)
            .filter(
                DailyMemoryJournal.user_id == user_id,
                DailyMemoryJournal.status == "active",
            )
            .order_by(DailyMemoryJournal.local_date.desc())
            .limit(1000)
            .all()
        )
        for row in journal_rows:
            content = self._journal_retrieval_content(row)
            lexical = self._lexical_score(content, terms)
            candidates.append({
                "id": f"journal:{row.uuid}",
                "content": content,
                "kind": "daily_journal",
                "local_date": row.local_date or "",
                "score": 0.82 * lexical + 0.08,
                "lexical_score": lexical,
                "importance": 0.4,
                "emotional_salience": 0.0,
                "pinned": False,
            })

        candidates.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        shortlist = candidates[: self.max_retrieval_candidates]
        selected = await self._rerank(
            query_text,
            shortlist,
            k,
            require_llm=True,
            fallback_on_error=False,
        )

        memory_ids = [item.get("memory_id") for item in selected if item.get("memory_id")]
        if memory_ids:
            now = _utc_now()
            for memory in db.query(LongTermMemory).filter(LongTermMemory.uuid.in_(memory_ids)).all():
                memory.access_count = (memory.access_count or 0) + 1
                memory.last_accessed_at = now
            db.commit()

        self.logger.info(
            "Precise summary search selected %s/%s candidates without raw conversations",
            len(selected),
            len(shortlist),
        )
        return [self._render_memory(item) for item in selected]

    async def _rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        k: int,
        *,
        require_llm: bool = False,
        fallback_on_error: bool = True,
    ) -> List[Dict[str, Any]]:
        if self.rerank_llm is None:
            return candidates[:k]
        if len(candidates) <= k and not require_llm:
            return candidates[:k]
        compact = [
            {
                "id": item["id"],
                "kind": item.get("kind"),
                "date": item.get("local_date"),
                "content": item.get("content"),
                "score": round(float(item.get("score", 0.0)), 4),
            }
            for item in candidates
        ]
        try:
            response = await asyncio.wait_for(
                self.rerank_llm.generate_response(
                    use_json=True,
                    query=query,
                    max_results=k,
                    candidates=_json_dumps(compact),
                ),
                timeout=self.rerank_timeout_seconds,
            )
            payload = self._parse_json_object(response)
            selected_ids = _clean_string_list(payload.get("selected_ids"), limit=k)
            by_id = {item["id"]: item for item in candidates}
            return [by_id[item_id] for item_id in selected_ids if item_id in by_id][:k]
        except Exception as exc:
            self.logger.debug(
                "Memory rerank failed%s: %s",
                ", using hybrid order" if fallback_on_error else ", returning no precise evidence",
                exc,
            )
            return candidates[:k] if fallback_on_error else []

    def _retrieve_temporal(self, db: Session, user_id: str, dates: Sequence[str], k: int) -> List[str]:
        results: List[str] = []
        for local_date in dates:
            journal = (
                db.query(DailyMemoryJournal)
                .filter(
                    DailyMemoryJournal.user_id == user_id,
                    DailyMemoryJournal.local_date == local_date,
                    DailyMemoryJournal.status == "active",
                )
                .first()
            )
            if journal:
                results.append(
                    f"[每日记忆][{local_date}][共同经历] "
                    f"{self._journal_retrieval_content(journal)}"
                )
            episodes = (
                db.query(MemoryEpisode)
                .filter(
                    MemoryEpisode.user_id == user_id,
                    MemoryEpisode.local_date == local_date,
                    MemoryEpisode.status == "active",
                )
                .order_by(MemoryEpisode.importance.desc(), MemoryEpisode.started_at.asc())
                .limit(k)
                .all()
            )
            for episode in episodes:
                results.append(
                    f"[话题事件][{local_date}][共同经历] "
                    f"{self._episode_retrieval_content(episode)}"
                )
        return results[:k]

    @classmethod
    def _episode_retrieval_content(cls, episode: MemoryEpisode) -> str:
        return cls._with_emotional_context(
            episode.summary,
            _json_loads(episode.emotional_beats_json, []),
        )

    @classmethod
    def _journal_retrieval_content(cls, journal: DailyMemoryJournal) -> str:
        return cls._with_emotional_context(
            journal.narrative,
            _json_loads(journal.emotional_arc_json, []),
        )

    @staticmethod
    def _with_emotional_context(content: str, beats: Any) -> str:
        text = _clean_text(content, 8000)
        if not isinstance(beats, list):
            return text
        owner_labels = {
            "user": "用户",
            "luotianyi": "洛天依",
            "shared": "双方",
        }
        details: List[str] = []
        for beat in beats[:4]:
            if not isinstance(beat, dict):
                continue
            feeling = _clean_text(beat.get("feeling"), 240)
            if not feeling:
                continue
            owner = owner_labels.get(str(beat.get("owner") or ""), "情绪")
            detail = f"{owner}：{feeling}"
            cause = _clean_text(beat.get("cause"), 320)
            change = _clean_text(beat.get("change"), 240)
            relationship_effect = _clean_text(beat.get("relationship_effect"), 320)
            if cause:
                detail += f"；原因：{cause}"
            if change:
                detail += f"；变化：{change}"
            if relationship_effect:
                detail += f"；关系影响：{relationship_effect}"
            details.append(detail)
        if not details:
            return text
        return f"{text}\n情绪脉络：{' | '.join(details)}"

    def _raw_conversation_fallback(self, db: Session, user_id: str, terms: List[str], k: int) -> List[str]:
        if not terms:
            return []
        conditions = [Conversation.content.contains(term) for term in terms[:8] if len(term) >= 2]
        if not conditions:
            return []
        rows = (
            db.query(Conversation)
            .filter(Conversation.user_id == user_id, or_(*conditions))
            .order_by(Conversation.timestamp.desc())
            .limit(k)
            .all()
        )
        return [
            f"[原始对话][{row.local_date or row.timestamp.strftime('%Y-%m-%d')}][{'用户曾说' if row.source == 'user' else '洛天依曾说'}] {row.content}"
            for row in rows
        ]

    def pin_memory(
        self,
        db: Session,
        user_id: str,
        content: str,
        source_conversation_ids: Sequence[str] | None = None,
        *,
        commit: bool = True,
    ) -> LongTermMemory:
        text = _clean_text(content, 1200)
        fingerprint = _fingerprint(user_id, "pinned", _normalise_content(text))
        existing = (
            db.query(LongTermMemory)
            .filter(
                LongTermMemory.user_id == user_id,
                LongTermMemory.content_fingerprint == fingerprint,
            )
            .first()
        )
        if existing is not None:
            existing.pinned = True
            existing.status = "active"
            existing.importance = 1.0
            if commit:
                db.commit()
            return existing
        memory = LongTermMemory(
            user_id=user_id,
            kind="pinned",
            content=text,
            content_fingerprint=fingerprint,
            local_date=self.current_local_date(db, user_id),
            importance=1.0,
            emotional_salience=0.8,
            confidence=1.0,
            importance_reason="用户明确要求记住",
            pinned=True,
            status="active",
            source_episode_ids_json="[]",
            source_conversation_ids_json=_json_dumps(list(source_conversation_ids or [])),
        )
        db.add(memory)
        if commit:
            db.commit()
        else:
            db.flush()
        return memory

    @staticmethod
    def supersede_memory(db: Session, memory_id: str, replacement_id: str, *, commit: bool = True) -> bool:
        memory = db.query(LongTermMemory).filter(LongTermMemory.uuid == memory_id).first()
        replacement = db.query(LongTermMemory).filter(LongTermMemory.uuid == replacement_id).first()
        if memory is None or replacement is None or memory.user_id != replacement.user_id:
            return False
        memory.status = "superseded"
        memory.superseded_by = replacement.uuid
        if commit:
            db.commit()
        return True

    def _resolve_temporal_dates(self, db: Session, user_id: str, query: str) -> List[str]:
        current = date.fromisoformat(self.current_local_date(db, user_id))
        dates: List[str] = []
        if "昨天" in query or "昨日" in query:
            dates.append((current - timedelta(days=1)).isoformat())
        if "前天" in query:
            dates.append((current - timedelta(days=2)).isoformat())
        if "今天" in query or "今日" in query:
            dates.append(current.isoformat())
        for year, month, day in re.findall(r"(20\d{2})[年\-/.](\d{1,2})[月\-/.](\d{1,2})日?", query):
            try:
                dates.append(date(int(year), int(month), int(day)).isoformat())
            except ValueError:
                continue
        return list(dict.fromkeys(dates))

    @staticmethod
    def _preferred_kinds(query: str) -> set[str]:
        kinds: set[str] = set()
        if re.search(r"(你当时|你以前|你说过|你说自己|天依当时|天依.*说|为什么想|你的愿望|你的想法|你的.*偏好|你那天为什么)", query):
            kinds.update({"assistant_self", "commitment", "relationship", "shared_episode"})
        if re.search(r"(我告诉|我以前|我的过去|小时候|以前发生|经历过|过去|高中|童年|旅行|家里)", query):
            kinds.update({"past_story", "profile_fact", "shared_episode"})
        if re.search(r"(我们|关系|恋人|纪念|第一次|承诺)", query):
            kinds.update({"relationship", "commitment", "shared_episode"})
        if re.search(r"(约好|答应|承诺)", query):
            kinds.add("commitment")
        if re.search(r"(明确.*记住|永久记住|别忘了|置顶)", query):
            kinds.add("pinned")
        if re.search(r"(工作|职业|专业|研究|研究方向|学业|读博|博士|喜欢.*歌|怎样聊天|聊天偏好|我的身份)", query):
            kinds.add("profile_fact")
        return kinds

    @staticmethod
    def _query_terms(query: str) -> List[str]:
        chunks = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", query)
        terms: List[str] = []
        stop = {"昨天", "今天", "前天", "什么", "怎么", "为什么", "记得", "以前", "当时", "说过"}
        boilerplate = ("我以前", "告诉", "关于", "什么", "事情", "记得", "当时", "说过", "聊过")
        aliases = {
            "工作": ["职业", "研究", "专业", "学业", "博士"],
            "职业": ["工作", "研究", "专业"],
            "研究": ["工作", "专业", "博士", "课题"],
            "专业": ["研究", "学业", "博士"],
            "读博": ["博士", "研究", "专业"],
        }
        for trigger, related in aliases.items():
            if trigger in query:
                terms.append(trigger)
                terms.extend(related)
        for chunk in chunks:
            if chunk not in stop and not any(word in chunk for word in boilerplate):
                terms.append(chunk)
            if re.fullmatch(r"[\u4e00-\u9fff]+", chunk) and len(chunk) > 4:
                ngrams = [chunk[i : i + 2] for i in range(len(chunk) - 1)]
                ngrams.extend(chunk[i : i + 3] for i in range(len(chunk) - 2))
                terms.extend(
                    term for term in ngrams
                    if term not in stop and not any(word in term for word in boilerplate)
                )
        normalised_terms = {_normalise_content(term) for term in terms}
        for trigger, related in aliases.items():
            if trigger in normalised_terms:
                terms.extend(related)
        return list(dict.fromkeys(terms))[:30]

    @staticmethod
    def _lexical_score(content: str, terms: Sequence[str]) -> float:
        text = _normalise_content(content)
        matches = sum(1 for term in terms if _normalise_content(term) in text)
        return min(1.0, matches / max(1, min(4, len(terms))))

    @staticmethod
    def _render_memory(item: Dict[str, Any]) -> str:
        kind = str(item.get("kind") or "legacy")
        category, speaker = MEMORY_LABELS.get(kind, ("历史记忆", "历史记录"))
        local_date = str(item.get("local_date") or "日期不详")
        return f"[{category}][{local_date}][{speaker}] {item.get('content', '')}"

    @staticmethod
    def _parse_json_object(response: str) -> Dict[str, Any]:
        raw = (response or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("layered memory response must be a JSON object")
        return payload

    @staticmethod
    def _apply_importance_floor(importance: float, kinds: Iterable[str]) -> float:
        result = importance
        for kind in kinds:
            result = max(result, HIGH_PRIORITY_FLOORS.get(kind, 0.0))
        return _clamp(result)

    @staticmethod
    def _fallback_summary(dialogue: str) -> str:
        compact = re.sub(r"\s+", " ", dialogue).strip()
        return compact[:500] or "本轮对话没有可用文本。"

    def _fallback_episode_payload(self, dialogue: str) -> Dict[str, Any]:
        return {
            "summary": self._fallback_summary(dialogue),
            "topics": [],
            "participants": ["用户", "洛天依"],
            "primary_emotion": "",
            "emotional_salience": 0.1,
            "emotional_beats": [],
            "importance": 0.2,
            "importance_reasons": ["LLM分析失败，保留完整话题以供后续重建"],
            "memory_kinds": [],
            "long_term_memories": [],
            "timezone_update": {"should_update": False},
        }


class MemoryJobQueue:
    """Persisted single-worker queue; jobs survive restarts and are idempotent."""

    def __init__(
        self,
        service: LayeredMemoryService,
        sql_session_factory: Callable[[], Session],
        vector_store: VectorStore,
        config: Dict[str, Any] | None = None,
    ):
        self.service = service
        self.sql_session_factory = sql_session_factory
        self.vector_store = vector_store
        self.config = config or {}
        self.logger = logging.getLogger("MemoryJobQueue")
        self.poll_seconds = float(self.config.get("poll_seconds", 0.5))
        self.worker_task: asyncio.Task | None = None
        self._stop_requested = False

    def start(self) -> None:
        if self.worker_task is not None and not self.worker_task.done():
            return
        self._recover_interrupted_jobs()
        self._enqueue_startup_catchup()
        self._stop_requested = False
        self.worker_task = asyncio.create_task(self._run(), name="layered-memory-worker")
        self.logger.info("Layered memory worker started")

    async def stop(self, timeout: float = 5.0) -> None:
        self._stop_requested = True
        task = self.worker_task
        if task is None:
            return
        try:
            await asyncio.wait_for(task, timeout=max(0.1, timeout))
        except asyncio.TimeoutError:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            self.worker_task = None
        self.logger.info("Layered memory worker stopped")

    def enqueue_episode(
        self,
        user_id: str,
        current_dialogue: str,
        source_conversation_ids: Sequence[str],
        related_memories: Sequence[str],
    ) -> str:
        source_ids = sorted({str(item) for item in source_conversation_ids if str(item)})
        source_key = "|".join(source_ids) if source_ids else _normalise_content(current_dialogue)
        dedupe_key = f"episode:{_fingerprint(user_id, source_key)}"
        return self._enqueue(
            user_id=user_id,
            job_type="record_episode",
            dedupe_key=dedupe_key,
            payload={
                "current_dialogue": current_dialogue,
                "source_conversation_ids": source_ids,
                "related_memories": list(related_memories),
            },
        )

    def enqueue_catchup(self, user_id: str) -> str:
        local_date = datetime.now().strftime("%Y-%m-%d")
        return self._enqueue(
            user_id=user_id,
            job_type="catch_up_days",
            dedupe_key=f"catchup:{user_id}:{local_date}",
            payload={},
        )

    def _enqueue(self, user_id: str, job_type: str, dedupe_key: str, payload: Dict[str, Any]) -> str:
        db = self.sql_session_factory()
        try:
            existing = db.query(MemoryJob).filter(MemoryJob.dedupe_key == dedupe_key).first()
            if existing is not None:
                return existing.uuid
            job = MemoryJob(
                user_id=user_id,
                job_type=job_type,
                dedupe_key=dedupe_key,
                payload_json=_json_dumps(payload),
                status="pending",
                attempts=0,
                max_attempts=int(self.config.get("max_attempts", 3)),
                next_attempt_at=_utc_now(),
            )
            db.add(job)
            db.commit()
            return job.uuid
        except IntegrityError:
            db.rollback()
            return db.query(MemoryJob).filter(MemoryJob.dedupe_key == dedupe_key).one().uuid
        finally:
            db.close()

    async def _run(self) -> None:
        while not self._stop_requested:
            job_id = self._claim_next_job()
            if not job_id:
                await asyncio.sleep(self.poll_seconds)
                continue
            await self._execute_job(job_id)

    def _claim_next_job(self) -> str:
        db = self.sql_session_factory()
        try:
            now = _utc_now()
            job = (
                db.query(MemoryJob)
                .filter(
                    MemoryJob.status == "pending",
                    MemoryJob.next_attempt_at <= now,
                )
                .order_by(MemoryJob.created_at.asc())
                .first()
            )
            if job is None:
                return ""
            job.status = "processing"
            job.attempts = (job.attempts or 0) + 1
            job.updated_at = now
            db.commit()
            return job.uuid
        finally:
            db.close()

    async def _execute_job(self, job_id: str) -> None:
        db = self.sql_session_factory()
        try:
            job = db.query(MemoryJob).filter(MemoryJob.uuid == job_id).first()
            if job is None:
                return
            payload = _json_loads(job.payload_json, {})
            if job.job_type == "record_episode":
                await self.service.record_episode(
                    db=db,
                    vector_store=self.vector_store,
                    user_id=job.user_id,
                    current_dialogue=str(payload.get("current_dialogue") or ""),
                    source_conversation_ids=payload.get("source_conversation_ids") or [],
                    related_memories=payload.get("related_memories") or [],
                    commit=True,
                )
                await self.service.catch_up_user_days(db, job.user_id)
            elif job.job_type == "catch_up_days":
                await self.service.catch_up_user_days(db, job.user_id)
            else:
                raise ValueError(f"unknown memory job type: {job.job_type}")
            job = db.query(MemoryJob).filter(MemoryJob.uuid == job_id).first()
            if job is not None:
                job.status = "completed"
                job.error_message = None
                job.updated_at = _utc_now()
                db.commit()
        except asyncio.CancelledError:
            db.rollback()
            raise
        except Exception as exc:
            db.rollback()
            failed_db = self.sql_session_factory()
            try:
                job = failed_db.query(MemoryJob).filter(MemoryJob.uuid == job_id).first()
                if job is not None:
                    job.error_message = _clean_text(exc, 2000)
                    job.updated_at = _utc_now()
                    if (job.attempts or 0) >= (job.max_attempts or 3):
                        job.status = "failed"
                    else:
                        job.status = "pending"
                        job.next_attempt_at = _utc_now() + timedelta(seconds=2 ** (job.attempts or 1))
                    failed_db.commit()
            finally:
                failed_db.close()
            self.logger.warning("Layered memory job %s failed: %s", job_id, exc)
        finally:
            db.close()

    def _recover_interrupted_jobs(self) -> None:
        db = self.sql_session_factory()
        try:
            db.query(MemoryJob).filter(MemoryJob.status == "processing").update(
                {
                    MemoryJob.status: "pending",
                    MemoryJob.next_attempt_at: _utc_now(),
                    MemoryJob.error_message: "recovered after process restart",
                },
                synchronize_session=False,
            )
            db.commit()
        finally:
            db.close()

    def _enqueue_startup_catchup(self) -> None:
        db = self.sql_session_factory()
        try:
            user_ids = [row[0] for row in db.query(User.uuid).all()]
        finally:
            db.close()
        for user_id in user_ids:
            self.enqueue_catchup(user_id)
