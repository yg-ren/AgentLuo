from __future__ import annotations

import json
import time
import unittest

from agentluo.speculative_reply import (
    SpeculativeReplyCandidate,
    SpeculativeReplyManager,
)


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    async def generate_response(self, prompt: str, use_json: bool, **kwargs) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            return "{}"
        return self.responses.pop(0)


class FakeTTS:
    def __init__(self):
        self.calls = []

    async def synthesize_speech_with_tone(self, text: str, tone: str) -> bytes:
        self.calls.append((text, tone))
        return f"wav:{tone}:{text}".encode("utf-8")


def _prediction_payload():
    return json.dumps(
        {
            "intents": [
                {
                    "intent": "用户说没听清",
                    "possible_user_utterances": ["你刚才说什么", "没听清"],
                    "next_prediction_seed": "用户可能会继续确认",
                    "responses": [
                        {"candidate_id": "c1", "text": "我再慢慢说一遍哦。", "tone": "tender"},
                        {"candidate_id": "c2", "text": "好呀，我换个说法。", "tone": "happy"},
                    ],
                }
            ]
        },
        ensure_ascii=False,
    )


class SpeculativeReplyManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_predictions_synthesizes_variants(self):
        manager = SpeculativeReplyManager(
            {
                "enabled": True,
                "intents_per_turn": 3,
                "variants_per_intent": 2,
                "max_cached_audio_items": 6,
            },
            FakeLLM([_prediction_payload()]),
            FakeTTS(),
        )

        count = await manager.prepare_predictions(
            recent_context="agent: 电话接通啦",
            last_user_text="",
            last_agent_reply="电话接通啦",
        )

        self.assertEqual(count, 2)
        self.assertEqual(manager.cached_count, 2)
        self.assertEqual(manager._cache[0].wav_bytes, "wav:tender:我再慢慢说一遍哦。".encode("utf-8"))

    async def test_bad_prediction_json_returns_no_candidates(self):
        manager = SpeculativeReplyManager({"enabled": True}, FakeLLM(["not json"]), FakeTTS())
        manager._cache = [
            SpeculativeReplyCandidate("stale", "旧意图", [], "旧回复", "happy", b"old"),
        ]

        count = await manager.prepare_predictions(recent_context="", last_agent_reply="hello")

        self.assertEqual(count, 0)
        self.assertEqual(manager.cached_count, 0)

    async def test_match_rejects_low_confidence_and_full_pipeline(self):
        manager = SpeculativeReplyManager(
            {"enabled": True, "min_match_confidence": 0.75},
            FakeLLM(
                [
                    json.dumps({"use_cached_reply": True, "candidate_id": "c1", "confidence": 0.5}),
                    json.dumps(
                        {
                            "use_cached_reply": True,
                            "candidate_id": "c1",
                            "confidence": 0.99,
                            "requires_full_pipeline": True,
                        }
                    ),
                ]
            ),
            FakeTTS(),
        )
        manager._cache = [
            SpeculativeReplyCandidate(
                candidate_id="c1",
                intent="普通确认",
                possible_user_utterances=["嗯"],
                reply_text="嗯嗯。",
                tone="happy",
                wav_bytes=b"wav",
            )
        ]

        low = await manager.match_user_text("嗯", "")
        action = await manager.match_user_text("帮我设个闹钟", "")

        self.assertFalse(low.hit)
        self.assertEqual(low.reason, "low_confidence")
        self.assertFalse(action.hit)

    async def test_match_hit_rotates_same_intent_variants(self):
        manager = SpeculativeReplyManager(
            {"enabled": True, "min_match_confidence": 0.75},
            FakeLLM(
                [
                    json.dumps({"use_cached_reply": True, "candidate_id": "c1", "confidence": 0.9}),
                    json.dumps({"use_cached_reply": True, "candidate_id": "c1", "confidence": 0.9}),
                ]
            ),
            FakeTTS(),
        )
        manager._cache = [
            SpeculativeReplyCandidate("c1", "repeat", ["没听清"], "我再说一遍。", "tender", b"1"),
            SpeculativeReplyCandidate("c2", "repeat", ["没听清"], "那我换个说法。", "happy", b"2"),
        ]

        first = await manager.match_user_text("没听清", "")
        second = await manager.match_user_text("没听清", "")

        self.assertTrue(first.hit)
        self.assertTrue(second.hit)
        self.assertNotEqual(first.candidate.candidate_id, second.candidate.candidate_id)

    async def test_cache_prunes_ttl_and_max_items(self):
        manager = SpeculativeReplyManager(
            {"enabled": True, "cache_ttl_seconds": 30, "max_cached_audio_items": 2},
            FakeLLM([]),
            FakeTTS(),
        )
        now = time.monotonic()
        manager._cache = [
            SpeculativeReplyCandidate("expired", "a", [], "old", "happy", b"0", created_at=now - 60),
            SpeculativeReplyCandidate("older", "b", [], "older", "happy", b"1", created_at=now - 20),
            SpeculativeReplyCandidate("fresh", "c", [], "fresh", "happy", b"2", created_at=now - 1),
            SpeculativeReplyCandidate("fresh2", "d", [], "fresh2", "happy", b"3", created_at=now),
        ]

        self.assertEqual(manager.cached_count, 2)
        self.assertEqual([item.candidate_id for item in manager._cache], ["fresh", "fresh2"])
