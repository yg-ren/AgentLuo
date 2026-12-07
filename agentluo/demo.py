"""Replay one fabricated exchange through the memory service and print its journal."""
import asyncio
from datetime import datetime

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from .adapters import EmptyVectorIndex
from .layered_memory import LayeredMemoryService
from .models import Base, MemoryEpisode, User


async def main():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    service = LayeredMemoryService()
    index = EmptyVectorIndex()
    with Session(engine) as db:
        db.add(User(uuid="demo-reader", timezone="UTC"))
        db.commit()
        exchange = dict(
            db=db,
            vector_store=index,
            user_id="demo-reader",
            current_dialogue="user: 样品瓶放在蓝色盒子里。\nagent: 好，我记住了。",
            source_conversation_ids=["demo-message-1", "demo-message-2"],
            started_at=datetime(2024, 6, 1, 12, 0),
            ended_at=datetime(2024, 6, 1, 12, 1),
        )
        await service.record_episode(**exchange)
        await service.record_episode(**exchange)
        print("Episodes after replay:", db.scalar(select(func.count()).select_from(MemoryEpisode)))
        await service.close_day(db, "demo-reader", "2024-06-01", force=True)
        hits = await service.retrieve_context(db, index, "demo-reader", ["2024年6月1日聊了什么？"])
        if not hits:
            raise RuntimeError("Expected the journal for the requested date.")
        print(hits[0])
    engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
