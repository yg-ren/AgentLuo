from datetime import datetime
import uuid

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    uuid = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    timezone = Column(String, default="America/New_York", nullable=False)
    timezone_updated_at = Column(DateTime, nullable=True)
    timezone_source = Column(String, default="default")

    conversations = relationship("Conversation", back_populates="user")


class Conversation(Base):
    __tablename__ = "conversations"

    uuid = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.uuid"), nullable=False)
    timestamp = Column(DateTime, default=datetime.now)
    source = Column(String, nullable=False) # 'user' or 'agent'
    type = Column(String, nullable=False) # 'text' or 'audio' or 'image'
    content = Column(Text, nullable=False)
    meta_data = Column(Text, nullable=True)
    occurred_at_utc = Column(DateTime, nullable=True, index=True)
    timezone = Column(String, nullable=True)
    local_date = Column(String, nullable=True, index=True)

    user = relationship("User", back_populates="conversations")


class MemoryEpisode(Base):
    __tablename__ = "memory_episodes"
    __table_args__ = (
        UniqueConstraint("user_id", "source_fingerprint", name="uq_memory_episode_source"),
        Index("ix_memory_episode_user_date", "user_id", "local_date"),
    )

    uuid = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.uuid"), nullable=False, index=True)
    local_date = Column(String, nullable=False, index=True)
    timezone = Column(String, nullable=False, default="America/New_York")
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    summary = Column(Text, nullable=False)
    topics_json = Column(Text, default="[]")
    participants_json = Column(Text, default="[]")
    primary_emotion = Column(String, default="")
    emotional_salience = Column(Float, default=0.0)
    emotional_beats_json = Column(Text, default="[]")
    importance = Column(Float, default=0.2)
    importance_reasons_json = Column(Text, default="[]")
    memory_kinds_json = Column(Text, default="[]")
    source_conversation_ids_json = Column(Text, default="[]")
    source_fingerprint = Column(String, nullable=False)
    status = Column(String, default="active", index=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    user = relationship("User")


class DailyMemoryJournal(Base):
    __tablename__ = "daily_memory_journals"
    __table_args__ = (
        UniqueConstraint("user_id", "local_date", name="uq_daily_memory_journal"),
        Index("ix_daily_memory_user_date", "user_id", "local_date"),
    )

    uuid = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.uuid"), nullable=False, index=True)
    local_date = Column(String, nullable=False, index=True)
    timezone = Column(String, nullable=False, default="America/New_York")
    narrative = Column(Text, nullable=False)
    key_emotions_json = Column(Text, default="[]")
    emotional_arc_json = Column(Text, default="[]")
    past_stories_json = Column(Text, default="[]")
    relationship_changes_json = Column(Text, default="[]")
    assistant_self_json = Column(Text, default="[]")
    open_threads_json = Column(Text, default="[]")
    episode_ids_json = Column(Text, default="[]")
    status = Column(String, default="active", index=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    user = relationship("User")


class LongTermMemory(Base):
    __tablename__ = "long_term_memories"
    __table_args__ = (
        UniqueConstraint("user_id", "content_fingerprint", name="uq_long_term_memory_content"),
        Index("ix_long_term_memory_user_kind", "user_id", "kind"),
        Index("ix_long_term_memory_user_date", "user_id", "local_date"),
    )

    uuid = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.uuid"), nullable=False, index=True)
    kind = Column(String, nullable=False, index=True)
    content = Column(Text, nullable=False)
    content_fingerprint = Column(String, nullable=False)
    local_date = Column(String, nullable=True, index=True)
    importance = Column(Float, default=0.5)
    emotional_salience = Column(Float, default=0.0)
    confidence = Column(Float, default=0.7)
    importance_reason = Column(Text, default="")
    access_count = Column(Integer, default=0)
    last_accessed_at = Column(DateTime, nullable=True)
    pinned = Column(Boolean, default=False, index=True)
    status = Column(String, default="active", index=True)
    superseded_by = Column(String, ForeignKey("long_term_memories.uuid"), nullable=True)
    source_episode_ids_json = Column(Text, default="[]")
    source_conversation_ids_json = Column(Text, default="[]")
    vector_document_id = Column(String, nullable=True, index=True)
    metadata_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    user = relationship("User")


class MemoryJob(Base):
    __tablename__ = "memory_jobs"
    __table_args__ = (
        UniqueConstraint("dedupe_key", name="uq_memory_job_dedupe_key"),
        Index("ix_memory_job_status_next", "status", "next_attempt_at"),
    )

    uuid = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey("users.uuid"), nullable=False, index=True)
    job_type = Column(String, nullable=False, index=True)
    dedupe_key = Column(String, nullable=False)
    payload_json = Column(Text, nullable=False)
    status = Column(String, default="pending", index=True)
    attempts = Column(Integer, default=0)
    max_attempts = Column(Integer, default=3)
    next_attempt_at = Column(DateTime, default=datetime.now)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    user = relationship("User")
