"""Silent desktop-history projection into one explicitly configured private chat.

Only cursor/chunk progress is stored locally. Canonical history is never edited.
Telegram has no sendMessage idempotency key: an ambiguous network timeout can
still duplicate a chunk; confirmed chunks and completed rows are not replayed.
"""
import asyncio
import hashlib
import json
from pathlib import Path
from .conversation_history import read_page, latest_cursor, is_desktop_record, metadata


class TelegramHistorySync:
    def __init__(self, factory, user_id, chat_id, state_dir, send_chunk):
        self.factory = factory; self.user_id = user_id; self.chat_id = chat_id
        self.send_chunk = send_chunk
        key = hashlib.sha256(f'{user_id}:{chat_id}'.encode()).hexdigest()
        self.path = Path(state_dir) / (key + '.json')
        self.state = None

    def initialize(self):
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding='utf8'))
            if (state.get('version') != 1 or any(type(state.get(k)) is not int or state[k] < 0
                    for k in ('cursor', 'chunk'))):
                raise ValueError('Invalid Telegram history progress')
            self.state = state
        else:
            with self.factory() as db:
                cursor = latest_cursor(db, self.user_id)
            self.state = dict(version=1, cursor=cursor, chunk=0)
            self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.state), encoding='utf8')
        temporary.replace(self.path)

    def batch(self):
        with self.factory() as db:
            rows, _ = read_page(db, self.user_id, after=self.state['cursor'], count=50)
            return [(row, is_desktop_record(db, self.user_id, row)) for row in rows]

    async def step(self):
        if self.state is None:
            await asyncio.to_thread(self.initialize)
        for row, mirror in await asyncio.to_thread(self.batch):
            if mirror:
                # Keep full text, including action narration, split without truncation.
                label = '我 · 电脑' if row['source'] == 'user' else '天依 · 电脑'
                content = row['content'] or ''
                if row['type'] == 'image':
                    data = metadata(row['meta_data'])
                    content = '[图片]' + (' ' + str(data['caption']) if data.get('caption') else '')
                # 1800 code points stays below Telegram's UTF-16 limit even with emoji.
                chunks = [f'{label}\n{content[i:i+1800]}' for i in range(0, len(content), 1800)]
                for index in range(self.state['chunk'], len(chunks)):
                    await self.send_chunk(self.chat_id, chunks[index])
                    self.state['chunk'] = index + 1
                    self.save()
                    await asyncio.sleep(1.1)
            self.state.update(cursor=row['cursor'], chunk=0)
            self.save()
