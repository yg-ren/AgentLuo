"""A persistent terminal client for the public memory and history modules."""
import argparse
import asyncio
import http.client
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import URL, create_engine
from sqlalchemy.orm import Session

from .adapters import EmptyVectorIndex
from .conversation_history import public_page
from .layered_memory import LayeredMemoryService
from .models import Base, Conversation, User

USER_ID = "local-reader"
HELP = "/history 查看最近 20 条消息，/recall 关键词 检索记忆，/exit 退出。"


def generate_with_ollama(model, recent, memories, question):
    prompt = "你是对话助手。用用户使用的语言回答，根据以下检索记录和近期对话回答关于过去的问题。"
    if memories:
        prompt += "\n检索记录：\n" + "\n".join(memories)
    messages = [{"role": "system", "content": prompt}]
    for row in recent:
        role = "user" if row["role"] == "user" else "assistant"
        messages.append({"role": role, "content": row["text"]})
    messages.append({"role": "user", "content": question})
    body = json.dumps({"model": model, "messages": messages, "stream": False}).encode("utf-8")
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        connection.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Ollama HTTP {response.status}，请确认本机已安装并启动所选模型。")
        data = json.load(response)
        reply = data["message"]["content"].strip()
        if not reply:
            raise ValueError("本机模型返回了空回复。")
        return reply
    finally:
        connection.close()


async def run_chat(database: Path, model: str | None):
    database.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(database)))
    service = LayeredMemoryService()
    index = EmptyVectorIndex()
    print(f"模式：{'Ollama / ' + model if model else '离线回放（固定回复）'}")
    print(HELP)
    try:
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            if db.get(User, USER_ID) is None:
                db.add(User(uuid=USER_ID, timezone="UTC"))
                db.commit()
            await service.catch_up_user_days(db, USER_ID)
            while True:
                try:
                    message = input("你> ").strip()
                except EOFError:
                    return
                if not message:
                    continue
                command, _, query = message.partition(" ")
                if command == "/exit":
                    return
                if command == "/history":
                    for row in public_page(db, USER_ID, count=20)["rows"]:
                        print(f"{row['role']}> {row['text']}")
                    continue
                if command == "/recall":
                    if query.strip():
                        hits = await service.retrieve_context(db, index, USER_ID, [query], search_mode="precise", k=3)
                        print("\n".join(hits) or "没有匹配记录。")
                    else:
                        print("用法：/recall 关键词或日期")
                    continue
                if command.startswith("/"):
                    print(HELP)
                    continue
                recent = public_page(db, USER_ID, count=12)["rows"]
                if model:
                    memories = await service.retrieve_context(db, index, USER_ID, [message], search_mode="precise", k=3)
                    try:
                        reply = generate_with_ollama(model, recent, memories, message)
                    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError) as error:
                        print(f"本轮未保存。{error}")
                        continue
                else:
                    previous = next((row["text"] for row in reversed(recent) if row["role"] == "user"), "")
                    reply = f"本轮已记录。你上次说的是「{previous}」。" if previous else "第一轮已记录。"
                now = datetime.now(timezone.utc).replace(tzinfo=None)
                identifiers = [str(uuid4()), str(uuid4())]
                for role, content, identifier in zip(("user", "agent"), (message, reply), identifiers):
                    db.add(Conversation(
                        uuid=identifier, user_id=USER_ID, source=role, type="text", content=content,
                        timestamp=now, occurred_at_utc=now, timezone="UTC", local_date=now.date().isoformat(),
                    ))
                await service.record_episode(db, index, USER_ID, f"user: {message}\nagent: {reply}",
                                             source_conversation_ids=identifiers, ended_at=now, commit=False)
                db.commit()
                print(f"AgentLuo> {reply}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path(".agentluo-demo/chat.sqlite3"))
    parser.add_argument("--model", help="Ollama model installed on this machine; omit for offline replay.")
    args = parser.parse_args()
    asyncio.run(run_chat(args.database, args.model))
