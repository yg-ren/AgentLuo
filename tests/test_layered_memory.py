from __future__ import annotations

import asyncio
import json
import unittest
from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agentluo.models import (
    Base,
    Conversation,
    DailyMemoryJournal,
    LongTermMemory,
    MemoryEpisode,
    MemoryJob,
    User,
)
from agentluo.layered_memory import LayeredMemoryService, MemoryJobQueue


class FakeVectorStore:
    def __init__(self):
        self.documents = []
        self.search_calls = []

    def add_documents(self, documents):
        ids = []
        for document in documents:
            doc_id = f"doc-{len(self.documents) + 1}"
            document.id = doc_id
            self.documents.append(document)
            ids.append(doc_id)
        return ids

    async def search(self, user_id, query, k=5, **_kwargs):
        self.search_calls.append((user_id, query, k))
        hits = []
        for document in self.documents:
            if document.metadata.get("user_id") != user_id:
                continue
            score = 0.95 if any(term in document.content for term in query.split()) else 0.55
            hits.append((document, score))
        return hits[:k]


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload

    async def generate_response(self, **_kwargs):
        return json.dumps(self.payload, ensure_ascii=False)


class LayeredMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        self.db = self.Session()
        self.user = User(
            uuid="user-1",
            timezone="America/New_York",
        )
        self.db.add(self.user)
        self.db.commit()
        self.service = LayeredMemoryService()
        self.vector = FakeVectorStore()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    async def test_every_topic_is_stored_when_llm_analysis_fails_or_is_disabled(self):
        episode = await self.service.record_episode(
            db=self.db,
            vector_store=self.vector,
            user_id=self.user.uuid,
            current_dialogue="user: 今天吃了面\nagent: 听起来不错。",
            source_conversation_ids=["u1", "a1"],
        )
        self.assertEqual(self.db.query(MemoryEpisode).count(), 1)
        self.assertIn("今天吃了面", episode.summary)
        self.assertAlmostEqual(episode.importance, 0.2)

    async def test_episode_source_ids_make_writes_idempotent(self):
        kwargs = dict(
            db=self.db,
            vector_store=self.vector,
            user_id=self.user.uuid,
            current_dialogue="user: 同一个话题",
            source_conversation_ids=["same-message"],
        )
        first = await self.service.record_episode(**kwargs)
        second = await self.service.record_episode(**kwargs)
        self.assertEqual(first.uuid, second.uuid)
        self.assertEqual(self.db.query(MemoryEpisode).count(), 1)

    async def test_episode_persists_structured_emotional_beats_with_real_sources(self):
        self.service.episode_llm = FakeLLM({
            "summary": "用户担心赶不上车，得到洛天依安抚后稍微放松。",
            "topics": ["旅途安排"],
            "participants": ["用户", "洛天依"],
            "primary_emotion": "焦虑后缓和",
            "emotional_salience": 0.8,
            "emotional_beats": [{
                "owner": "user",
                "feeling": "焦虑但稍有缓和",
                "cause": "担心赶不上车",
                "change": "在洛天依安抚后稍微放松",
                "relationship_effect": "形成一次被安抚的共同经历",
                "persistence": "day",
                "resolution": "partially_resolved",
                "confidence": 0.92,
                "evidence": "用户先表示担心，随后说放心一些",
                "evidence_source_ids": ["invented-id"],
            }],
            "importance": 0.65,
            "importance_reasons": ["明显情绪变化"],
            "memory_kinds": [],
            "long_term_memories": [],
            "timezone_update": {"should_update": False},
        })

        episode = await self.service.record_episode(
            self.db,
            self.vector,
            self.user.uuid,
            "user: 我很担心赶不上车\nagent: 我陪你一起确认\nuser: 好像放心一点了",
            ["user-worry", "agent-comfort", "user-relief"],
        )

        beats = json.loads(episode.emotional_beats_json)
        self.assertEqual(len(beats), 1)
        self.assertEqual(beats[0]["owner"], "user")
        self.assertEqual(beats[0]["persistence"], "day")
        self.assertEqual(beats[0]["resolution"], "partially_resolved")
        self.assertEqual(
            beats[0]["evidence_source_ids"],
            ["agent-comfort", "user-relief", "user-worry"],
        )
        self.assertNotIn("invented-id", beats[0]["evidence_source_ids"])

    async def test_precise_recall_searches_emotional_causes_not_only_episode_summary(self):
        self.db.add(MemoryEpisode(
            user_id=self.user.uuid,
            local_date="2026-08-07",
            timezone="America/New_York",
            summary="用户谈起当天的旅途安排。",
            emotional_salience=0.8,
            emotional_beats_json=json.dumps([{
                "owner": "user",
                "feeling": "明显焦虑",
                "cause": "担心赶不上去机场的车",
                "change": "确认路线后稍微缓和",
                "relationship_effect": "洛天依参与安抚",
                "persistence": "day",
                "resolution": "partially_resolved",
                "confidence": 0.9,
                "evidence": "用户明确表达担心",
                "evidence_source_ids": ["travel-message"],
            }], ensure_ascii=False),
            importance=0.7,
            source_fingerprint="travel-emotion",
        ))
        self.db.commit()

        hits = await self.service.retrieve_context(
            self.db,
            self.vector,
            self.user.uuid,
            ["为什么焦虑，担心赶不上车"],
            search_mode="precise",
            k=3,
        )

        self.assertTrue(hits)
        self.assertIn("担心赶不上去机场的车", hits[0])
        self.assertIn("情绪脉络", hits[0])

    async def test_daily_journal_persists_structured_emotional_arc(self):
        episode = MemoryEpisode(
            user_id=self.user.uuid,
            local_date="2026-08-07",
            timezone="America/New_York",
            started_at=datetime(2026, 8, 7, 14, 0),
            ended_at=datetime(2026, 8, 7, 14, 5),
            summary="用户因旅途安排焦虑，随后稍微缓和。",
            emotional_salience=0.8,
            emotional_beats_json="[]",
            importance=0.7,
            source_fingerprint="daily-emotion",
        )
        self.db.add(episode)
        self.db.flush()
        self.service.daily_llm = FakeLLM({
            "narrative": "下午，用户因旅途安排焦虑，在洛天依安抚后稍微缓和。",
            "key_emotions": ["焦虑后缓和"],
            "emotional_arc": [{
                "owner": "user",
                "feeling": "焦虑逐渐缓和",
                "cause": "担心旅途安排",
                "change": "得到安抚后缓和",
                "relationship_effect": "形成一次安抚经历",
                "persistence": "day",
                "resolution": "partially_resolved",
                "confidence": 0.9,
                "source_episode_ids": [episode.uuid, "invented-episode"],
            }],
            "past_stories": [],
            "relationship_changes": [],
            "assistant_self": [],
            "open_threads": [],
        })

        journal = await self.service.close_day(
            self.db,
            self.user.uuid,
            "2026-08-07",
            force=True,
        )

        self.assertIsNotNone(journal)
        arc = json.loads(journal.emotional_arc_json)
        self.assertEqual(len(arc), 1)
        self.assertEqual(arc[0]["owner"], "user")
        self.assertEqual(arc[0]["source_episode_ids"], [episode.uuid])

    async def test_assistant_self_memory_is_canonical_sql_then_chroma_projection(self):
        self.service.episode_llm = FakeLLM({
            "summary": "洛天依解释自己想站上舞台的原因。",
            "topics": ["登台愿望"],
            "participants": ["用户", "洛天依"],
            "primary_emotion": "感动",
            "emotional_salience": 0.9,
            "importance": 0.85,
            "importance_reasons": ["重要自述"],
            "memory_kinds": ["assistant_self"],
            "long_term_memories": [{
                "kind": "assistant_self",
                "content": "洛天依想站上舞台，因为希望亲自把歌声和心意传达给喜欢她的人。",
                "importance": 0.9,
                "emotional_salience": 0.9,
                "confidence": 0.95,
                "reason": "明确且符合人设的愿望",
                "persona_consistent": True,
                "pinned": False,
            }],
            "timezone_update": {"should_update": False},
        })
        await self.service.record_episode(
            db=self.db,
            vector_store=self.vector,
            user_id=self.user.uuid,
            current_dialogue="agent: 我想站上舞台。",
            source_conversation_ids=["a-stage"],
        )
        memory = self.db.query(LongTermMemory).one()
        self.assertEqual(memory.kind, "assistant_self")
        self.assertEqual(memory.status, "active")
        self.assertTrue(memory.vector_document_id)
        self.assertEqual(len(self.vector.documents), 1)

    async def test_inconsistent_assistant_self_memory_waits_for_review(self):
        self.service.episode_llm = FakeLLM({
            "summary": "一次不稳定的自述。",
            "memory_kinds": ["assistant_self"],
            "long_term_memories": [{
                "kind": "assistant_self",
                "content": "洛天依声称了与人设冲突的背景。",
                "importance": 0.8,
                "confidence": 0.7,
                "persona_consistent": False,
            }],
            "timezone_update": {"should_update": False},
        })
        await self.service.record_episode(
            self.db, self.vector, self.user.uuid, "agent: 不稳定自述", ["a2"]
        )
        memory = self.db.query(LongTermMemory).one()
        self.assertEqual(memory.status, "pending_review")
        self.assertEqual(self.vector.documents, [])

    async def test_yesterday_uses_daily_sql_before_vector_search(self):
        yesterday = (
            datetime.fromisoformat(self.service.current_local_date(self.db, self.user.uuid)).date() - timedelta(days=1)
        ).isoformat()
        self.db.add(DailyMemoryJournal(
            user_id=self.user.uuid,
            local_date=yesterday,
            timezone="America/New_York",
            narrative="洛天依谈到自己为什么想站上舞台。",
        ))
        self.db.commit()
        hits = await self.service.retrieve_context(
            self.db, self.vector, self.user.uuid, ["昨天聊了什么"], k=6
        )
        self.assertTrue(hits)
        self.assertIn(yesterday, hits[0])
        self.assertIn("站上舞台", hits[0])

    async def test_precise_search_uses_only_ai_authored_memory_layers(self):
        self.db.add_all([
            DailyMemoryJournal(
                user_id=self.user.uuid,
                local_date="2026-05-21",
                timezone="America/New_York",
                narrative="用户与洛天依在示例展馆初次见面。",
            ),
            MemoryEpisode(
                user_id=self.user.uuid,
                local_date="2026-05-21",
                timezone="America/New_York",
                summary="初次见面时，两人在示例展馆聊天。",
                importance=0.9,
                emotional_salience=0.8,
                source_fingerprint="first-meeting",
            ),
            LongTermMemory(
                user_id=self.user.uuid,
                kind="shared_episode",
                content="用户与洛天依的初次见面发生在示例展馆。",
                content_fingerprint="first-meeting-memory",
                local_date="2026-05-21",
                importance=0.9,
                emotional_salience=0.8,
            ),
        ])
        self.db.commit()

        hits = await self.service.retrieve_context(
            self.db,
            self.vector,
            self.user.uuid,
            ["用户与洛天依初次见面的物理地点"],
            search_mode="precise",
            k=6,
        )

        self.assertEqual(self.vector.search_calls, [])
        self.assertTrue(any("[每日记忆]" in hit for hit in hits))
        self.assertTrue(any("[话题事件]" in hit for hit in hits))
        self.assertTrue(any("示例展馆" in hit for hit in hits))

    async def test_raw_conversation_is_not_a_recall_fallback(self):
        self.db.add(Conversation(
            uuid="raw-only",
            user_id=self.user.uuid,
            timestamp=datetime.now(),
            source="user",
            type="text",
            content="只有原始聊天包含这个独特秘密地点。",
            local_date=self.service.current_local_date(self.db, self.user.uuid),
            timezone="America/New_York",
        ))
        self.db.commit()

        embedding_hits = await self.service.retrieve_context(
            self.db,
            self.vector,
            self.user.uuid,
            ["独特秘密地点"],
            search_mode="embedding",
        )
        precise_hits = await self.service.retrieve_context(
            self.db,
            self.vector,
            self.user.uuid,
            ["独特秘密地点"],
            search_mode="precise",
        )

        self.assertEqual(embedding_hits, [])
        self.assertEqual(precise_hits, [])

    async def test_precise_reranker_can_reject_all_candidates_without_fallback(self):
        self.db.add(LongTermMemory(
            user_id=self.user.uuid,
            kind="relationship",
            content="这是一条重要但与查询无关的关系记忆。",
            content_fingerprint="unrelated-important-memory",
            local_date="2026-07-01",
            importance=1.0,
            emotional_salience=1.0,
        ))
        self.db.commit()
        self.service.rerank_llm = FakeLLM({"selected_ids": []})

        hits = await self.service.retrieve_context(
            self.db,
            self.vector,
            self.user.uuid,
            ["初次见面的精确物理地点"],
            search_mode="precise",
        )

        self.assertEqual(hits, [])

    def test_daily_context_preserves_reply_source_metadata(self):
        metadata = json.dumps({"source_message_ids": ["u1"]})
        self.db.add(Conversation(
            uuid="late-action", user_id=self.user.uuid, timestamp=datetime.now(),
            source="agent", type="action", content="Completed earlier action",
            meta_data=metadata, local_date=self.service.current_local_date(self.db, self.user.uuid),
        ))
        self.db.commit()
        context = self.service.build_daily_context(self.db, self.user.uuid)
        self.assertEqual(context["conversations"][0]["meta_data"], metadata)

    def test_daily_context_keeps_today_raw_and_yesterday_journal(self):
        today = self.service.current_local_date(self.db, self.user.uuid)
        yesterday = (datetime.fromisoformat(today).date() - timedelta(days=1)).isoformat()
        self.db.add(DailyMemoryJournal(
            user_id=self.user.uuid,
            local_date=yesterday,
            timezone="America/New_York",
            narrative="昨日记忆",
        ))
        self.db.add(Conversation(
            uuid="today-1",
            user_id=self.user.uuid,
            timestamp=datetime.now(),
            source="user",
            type="text",
            content="今日原始消息",
            local_date=today,
            timezone="America/New_York",
        ))
        self.db.add(Conversation(
            uuid="today-excluded",
            user_id=self.user.uuid,
            timestamp=datetime.now(),
            source="agent",
            type="context_excluded",
            content="不应重新注入的模板回复",
            local_date=today,
            timezone="America/New_York",
        ))
        self.db.commit()
        context = self.service.build_daily_context(self.db, self.user.uuid)
        self.assertIn("昨日记忆", context["summary"])
        self.assertEqual(context["conversations"][0]["content"], "今日原始消息")
        self.assertEqual(len(context["conversations"]), 1)

    def test_persisted_job_queue_deduplicates_source_messages(self):
        queue = MemoryJobQueue(self.service, self.Session, self.vector, {})
        first = queue.enqueue_episode(self.user.uuid, "user: hello", ["msg-1"], [])
        second = queue.enqueue_episode(self.user.uuid, "user: changed text", ["msg-1"], [])
        self.assertEqual(first, second)
        self.assertEqual(self.db.query(MemoryJob).count(), 1)

    def test_explicit_timezone_update_requires_valid_iana_name(self):
        self.assertFalse(self.service.update_timezone(self.db, self.user.uuid, "Rome", "explicit"))
        self.assertTrue(self.service.update_timezone(self.db, self.user.uuid, "Europe/Rome", "我现在在罗马"))
        self.db.refresh(self.user)
        self.assertEqual(self.user.timezone, "Europe/Rome")

    async def test_episode_recomputes_local_date_after_explicit_timezone_update(self):
        self.service.episode_llm = FakeLLM({
            "summary": "用户明确表示现在在罗马。",
            "memory_kinds": [],
            "long_term_memories": [],
            "timezone_update": {
                "should_update": True,
                "timezone": "Europe/Rome",
                "confidence": 0.98,
                "explicit_evidence": "我现在在罗马",
            },
        })
        episode = await self.service.record_episode(
            self.db,
            self.vector,
            self.user.uuid,
            "user: 我现在在罗马",
            ["rome-arrival"],
            ended_at=datetime(2026, 7, 19, 2, 30),
        )
        self.assertEqual(episode.timezone, "Europe/Rome")
        self.assertEqual(episode.local_date, "2026-07-19")

    def test_new_york_dst_transition_resolves_local_dates(self):
        before_midnight = self.service.current_local_date(
            self.db, self.user.uuid, datetime(2026, 3, 8, 4, 30)
        )
        after_transition = self.service.current_local_date(
            self.db, self.user.uuid, datetime(2026, 3, 8, 7, 30)
        )
        self.assertEqual(before_midnight, "2026-03-07")
        self.assertEqual(after_transition, "2026-03-08")

    def test_work_query_routes_to_profile_and_expands_research_terms(self):
        query = "我以前告诉过你关于工作的什么事情"
        self.assertIn("profile_fact", self.service._preferred_kinds(query))
        terms = self.service._query_terms(query)
        self.assertIn("工作", terms)
        self.assertIn("研究", terms)
        self.assertIn("博士", terms)
        self.assertNotIn("以前", terms)
        self.assertNotIn("告诉", terms)
