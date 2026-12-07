from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from .adapters import VoiceModel


@dataclass
class SpeculativeReplyCandidate:
    candidate_id: str
    intent: str
    possible_user_utterances: list[str]
    reply_text: str
    tone: str
    wav_bytes: bytes
    next_prediction_seed: str = ""
    created_at: float = field(default_factory=time.monotonic)
    use_count: int = 0
    last_used_at: float = 0.0


@dataclass
class SpeculativeReplyMatch:
    hit: bool
    confidence: float = 0.0
    candidate: SpeculativeReplyCandidate | None = None
    reason: str = ""


class SpeculativeReplyManager:
    """Per-call speculative reply cache for Twilio voice chat."""

    def __init__(self, config: dict[str, Any], llm: VoiceModel, tts_module: Any):
        self.config = config or {}
        self.llm = llm
        self.tts_module = tts_module
        self.logger = logging.getLogger("VoiceSpeculativeReply")

        self.enabled = bool(self.config.get("enabled", False))
        self.intents_per_turn = max(1, int(self.config.get("intents_per_turn", 3)))
        self.variants_per_intent = max(1, int(self.config.get("variants_per_intent", 2)))
        self.min_match_confidence = float(self.config.get("min_match_confidence", 0.75))
        self.cache_ttl_seconds = max(5.0, float(self.config.get("cache_ttl_seconds", 90)))
        self.max_cached_audio_items = max(1, int(self.config.get("max_cached_audio_items", 6)))
        self.request_timeout_seconds = max(0.5, float(self.config.get("request_timeout_seconds", 2)))
        self.default_tone = str(self.config.get("default_tone") or "happy")

        self._cache: list[SpeculativeReplyCandidate] = []
        self._prepare_task: asyncio.Task | None = None
        self._prepare_lock = asyncio.Lock()
        self._tts_lock = asyncio.Lock()

    @property
    def cached_count(self) -> int:
        self._prune_cache()
        return len(self._cache)

    def clear(self) -> None:
        self._cache.clear()

    async def stop(self) -> None:
        self.cancel_pending()
        task = self._prepare_task
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        self.clear()

    def cancel_pending(self) -> None:
        if self._prepare_task is not None and not self._prepare_task.done():
            self._prepare_task.cancel()

    def start_prepare(
        self,
        *,
        recent_context: str,
        last_user_text: str = "",
        last_agent_reply: str = "",
        prediction_seed: str = "",
    ) -> None:
        if not self.enabled:
            return
        self.cancel_pending()
        self._prepare_task = asyncio.create_task(
            self.prepare_predictions(
                recent_context=recent_context,
                last_user_text=last_user_text,
                last_agent_reply=last_agent_reply,
                prediction_seed=prediction_seed,
            )
        )

    async def prepare_predictions(
        self,
        *,
        recent_context: str,
        last_user_text: str = "",
        last_agent_reply: str = "",
        prediction_seed: str = "",
    ) -> int:
        if not self.enabled:
            return 0
        async with self._prepare_lock:
            self.clear()
            try:
                payload = await self._generate_prediction_payload(
                    recent_context=recent_context,
                    last_user_text=last_user_text,
                    last_agent_reply=last_agent_reply,
                    prediction_seed=prediction_seed,
                )
                new_candidates = await self._build_candidates(payload)
                self._cache = new_candidates[: self.max_cached_audio_items]
                self.logger.info("voice_spec_prepare candidates=%s", len(new_candidates))
                return len(new_candidates)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.warning("Voice speculative prepare failed: %s", exc)
                return 0

    async def match_user_text(self, user_text: str, recent_context: str = "") -> SpeculativeReplyMatch:
        if not self.enabled:
            return SpeculativeReplyMatch(hit=False, reason="disabled")
        self._prune_cache()
        if not self._cache:
            return SpeculativeReplyMatch(hit=False, reason="empty_cache")

        prompt = self._build_match_prompt(user_text=user_text, recent_context=recent_context)
        try:
            raw = await asyncio.wait_for(
                self.llm.generate_response(prompt, use_json=True),
                timeout=self.request_timeout_seconds,
            )
        except Exception as exc:
            self.logger.info("Voice speculative match miss: llm_error=%s", exc)
            return SpeculativeReplyMatch(hit=False, reason="llm_error")

        payload = _loads_json_object(raw)
        if not payload:
            return SpeculativeReplyMatch(hit=False, reason="bad_json")
        if bool(payload.get("requires_full_pipeline")) or not bool(payload.get("use_cached_reply")):
            return SpeculativeReplyMatch(
                hit=False,
                confidence=_to_float(payload.get("confidence"), 0.0),
                reason=str(payload.get("reason") or "llm_rejected"),
            )

        confidence = _to_float(payload.get("confidence"), 0.0)
        if confidence < self.min_match_confidence:
            return SpeculativeReplyMatch(hit=False, confidence=confidence, reason="low_confidence")

        candidate_id = str(payload.get("candidate_id") or "").strip()
        candidate = self._candidate_by_id(candidate_id)
        if candidate is None:
            return SpeculativeReplyMatch(hit=False, confidence=confidence, reason="unknown_candidate")

        selected = self._select_variant_for_intent(candidate.intent)
        selected.use_count += 1
        selected.last_used_at = time.monotonic()
        return SpeculativeReplyMatch(
            hit=True,
            confidence=confidence,
            candidate=selected,
            reason=str(payload.get("reason") or ""),
        )

    async def _generate_prediction_payload(
        self,
        *,
        recent_context: str,
        last_user_text: str,
        last_agent_reply: str,
        prediction_seed: str,
    ) -> dict[str, Any]:
        prompt = self._build_prediction_prompt(
            recent_context=recent_context,
            last_user_text=last_user_text,
            last_agent_reply=last_agent_reply,
            prediction_seed=prediction_seed,
        )
        raw = await asyncio.wait_for(
            self.llm.generate_response(prompt, use_json=True),
            timeout=self.request_timeout_seconds,
        )
        return _loads_json_object(raw)

    async def _build_candidates(self, payload: dict[str, Any]) -> list[SpeculativeReplyCandidate]:
        candidates: list[SpeculativeReplyCandidate] = []
        intents = payload.get("intents")
        if not isinstance(intents, list):
            return []

        for intent_item in intents[: self.intents_per_turn]:
            if not isinstance(intent_item, dict) or bool(intent_item.get("requires_full_pipeline")):
                continue
            intent = str(intent_item.get("intent") or "").strip()
            if not intent:
                continue
            utterances = _string_list(intent_item.get("possible_user_utterances"))[:5]
            seed = str(intent_item.get("next_prediction_seed") or "").strip()
            responses = intent_item.get("responses") or intent_item.get("response_variants") or []
            if isinstance(responses, dict):
                responses = [responses]
            if not isinstance(responses, list):
                continue

            for response_item in responses[: self.variants_per_intent]:
                if not isinstance(response_item, dict):
                    continue
                reply_text = str(response_item.get("text") or response_item.get("reply_text") or "").strip()
                if not reply_text:
                    continue
                tone = str(response_item.get("tone") or self.default_tone).strip() or self.default_tone
                async with self._tts_lock:
                    synth_started = time.monotonic()
                    wav_bytes = await self.tts_module.synthesize_speech_with_tone(reply_text, tone)
                synth_ms = (time.monotonic() - synth_started) * 1000
                if not wav_bytes:
                    continue
                candidate_id = str(response_item.get("candidate_id") or uuid4())
                self.logger.info(
                    "voice_spec_synth candidate_id=%s intent=%s synth_ms=%.1f",
                    candidate_id,
                    intent,
                    synth_ms,
                )
                candidates.append(
                    SpeculativeReplyCandidate(
                        candidate_id=candidate_id,
                        intent=intent,
                        possible_user_utterances=utterances,
                        reply_text=reply_text,
                        tone=tone,
                        wav_bytes=wav_bytes,
                        next_prediction_seed=seed,
                    )
                )
                if len(candidates) >= self.max_cached_audio_items:
                    return candidates
        return candidates

    def _candidate_by_id(self, candidate_id: str) -> SpeculativeReplyCandidate | None:
        for candidate in self._cache:
            if candidate.candidate_id == candidate_id:
                return candidate
        return None

    def _select_variant_for_intent(self, intent: str) -> SpeculativeReplyCandidate:
        variants = [candidate for candidate in self._cache if candidate.intent == intent]
        if not variants:
            raise ValueError(f"No speculative variants for intent: {intent}")
        min_use_count = min(candidate.use_count for candidate in variants)
        least_used = [candidate for candidate in variants if candidate.use_count == min_use_count]
        if len(least_used) == 1:
            return least_used[0]
        return random.choice(least_used)

    def _prune_cache(self) -> None:
        now = time.monotonic()
        self._cache = [
            candidate
            for candidate in self._cache
            if now - candidate.created_at <= self.cache_ttl_seconds
        ]
        overflow = len(self._cache) - self.max_cached_audio_items
        if overflow > 0:
            self._cache = self._cache[overflow:]

    def _build_prediction_prompt(
        self,
        *,
        recent_context: str,
        last_user_text: str,
        last_agent_reply: str,
        prediction_seed: str,
    ) -> str:
        return f"""你是电话实时对话的预测缓存模块。请预测用户下一轮最可能说的普通聊天内容，并提前写好洛天依的简短回复。

重要规则：
- 只预测普通闲聊、确认、追问、情绪回应、重复/没听清等低风险内容。
- 遇到闹钟、提醒、打电话、付款、医疗、法律、安全、账号、现实动作确认等请求，不要生成缓存回复，设置 requires_full_pipeline=true。
- 不要声称已经创建、修改、删除、拨打、支付或执行任何现实动作。
- 回复要短，适合电话里直接说出来，最多一句到两句。
- 每个 intent 给 {self.variants_per_intent} 个不同但意思一致的 responses，避免重复播放同一段音频。

返回 JSON：
{{
  "intents": [
    {{
      "intent": "用户可能意图",
      "possible_user_utterances": ["用户可能说法1", "用户可能说法2"],
      "requires_full_pipeline": false,
      "next_prediction_seed": "如果命中该回复，下一层预测可以参考的状态",
      "responses": [
        {{"text": "洛天依回复", "tone": "happy"}}
      ]
    }}
  ]
}}

最近对话：
{recent_context or "无"}

上一轮用户：
{last_user_text or "无"}

上一轮洛天依：
{last_agent_reply or "电话刚接通，还没有上一轮回复"}

上一层预测种子：
{prediction_seed or "无"}"""

    def _build_match_prompt(self, *, user_text: str, recent_context: str) -> str:
        candidates = [
            {
                "candidate_id": item.candidate_id,
                "intent": item.intent,
                "possible_user_utterances": item.possible_user_utterances,
                "reply_text": item.reply_text,
            }
            for item in self._cache
        ]
        return f"""你是电话实时对话的缓存命中仲裁器。判断用户刚说的话是否可以直接使用某个预生成回复。

严格规则：
- 只有语义高度匹配且回复不会错位时，才 use_cached_reply=true。
- 用户要求闹钟、提醒、打电话、付款、医疗、法律、安全、账号、现实动作确认，或任何需要当前事实/工具/记忆判断的内容，必须 requires_full_pipeline=true。
- 如果用户只是重复、没听清、简单确认、普通闲聊，且候选回复合适，可以命中。
- 不确定就 miss。

返回 JSON：
{{
  "use_cached_reply": false,
  "candidate_id": "",
  "confidence": 0.0,
  "requires_full_pipeline": false,
  "reason": "简短原因"
}}

最近对话：
{recent_context or "无"}

用户刚说：
{user_text}

候选缓存：
{json.dumps(candidates, ensure_ascii=False)}"""


def _loads_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
