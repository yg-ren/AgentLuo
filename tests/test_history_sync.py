"""Cross-channel synchronization with SQLite fixtures and fake Telegram only."""
import asyncio
import json
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from agentluo.conversation_history import public_page, is_desktop_record
from agentluo.history_sync import TelegramHistorySync


class HistorySyncTests(unittest.TestCase):
    def setUp(self):
        self.engine=create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool)
        self.factory=sessionmaker(bind=self.engine)
        with self.engine.begin() as db:
            db.execute(text('CREATE TABLE conversations (uuid TEXT PRIMARY KEY, user_id TEXT, source TEXT, '
                'type TEXT, content TEXT, timestamp TEXT, meta_data TEXT)'))
        self.temp=tempfile.TemporaryDirectory(); self.sent=[]

    def tearDown(self):
        self.engine.dispose(); self.temp.cleanup()

    def add(self,identifier,role='user',channel='desktop',user='fixture',content='hello',sources=None):
        data=dict(channel=channel,client_msg_id='request-'+identifier)
        if sources is not None: data['source_message_ids']=sources
        with self.engine.begin() as db:
            db.execute(text('INSERT INTO conversations VALUES (:uuid,:user,:source,:type,:content,:timestamp,:metadata)'),
                dict(uuid=identifier,user=user,source=role,type='text',content=content,
                    timestamp='2026-10-04 10:00:00',metadata=json.dumps(data)))

    def sync(self,sender=None):
        async def send(chat,content): self.sent.append(content)
        return TelegramHistorySync(self.factory,'fixture','123',self.temp.name,sender or send)

    def test_cursor_catches_more_than_one_page_and_equal_timestamps_without_duplicates(self):
        self.add('foreign',user='other')
        for i in range(45): self.add(str(i))
        collected=[]; cursor=0
        with self.factory() as db:
            while True:
                page=public_page(db,'fixture',after=cursor,count=20)
                collected.extend(row['uuid'] for row in page['rows']); cursor=page['cursor']
                if not page['has_more']: break
            self.assertEqual(collected,[str(i) for i in range(45)])
            self.assertEqual(public_page(db,'fixture',after=cursor)['rows'],[])
            latest=public_page(db,'fixture',count=20)
            older=public_page(db,'fixture',before=latest['oldest'],count=20)
            self.assertEqual(older['rows'][-1]['uuid'],'24')

    def test_source_resolution_is_account_scoped_and_uses_client_ids(self):
        self.add('desktop'); self.add('phone',channel='telegram'); self.add('foreign',user='other')
        self.add('answer',role='agent',channel='',sources=['request-desktop'])
        self.add('phone-answer',role='agent',channel='',sources=['request-phone'])
        self.add('foreign-answer',role='agent',channel='',sources=['request-foreign'])
        from agentluo.conversation_history import read_page
        with self.factory() as db:
            rows,_=read_page(db,'fixture',after=0)
            flags={r['uuid']:is_desktop_record(db,'fixture',r) for r in rows}
        self.assertTrue(flags['answer']); self.assertFalse(flags['phone-answer']); self.assertFalse(flags['foreign-answer'])

    def test_initial_cutoff_and_persisted_progress_do_not_replay_existing_or_phone_chat(self):
        self.add('old'); sync=self.sync(); sync.initialize()
        self.add('new'); self.add('phone',channel='telegram')
        self.add('reply',role='agent',channel='',sources=['request-new'])
        with patch('agentluo.history_sync.asyncio.sleep',new=AsyncMock()):
            asyncio.run(sync.step()); asyncio.run(self.sync().step())
        self.assertEqual(len(self.sent),2)
        self.assertTrue(self.sent[0].startswith('我 · 电脑')); self.assertTrue(self.sent[1].startswith('天依 · 电脑'))

    def test_failed_chunk_resumes_after_last_confirmed_chunk_across_restart(self):
        sync=self.sync(); sync.initialize(); self.add('long',content='x'*4000)
        calls=[]
        async def send(chat,content):
            calls.append(content)
            if len(calls)==2: raise RuntimeError('offline')
            self.sent.append(content)
        sync.send_chunk=send
        with patch('agentluo.history_sync.asyncio.sleep',new=AsyncMock()):
            with self.assertRaises(RuntimeError): asyncio.run(sync.step())
            asyncio.run(self.sync().step())
        self.assertEqual(len(self.sent),3)
        self.assertEqual(''.join(part.split('\n',1)[1] for part in self.sent),'x'*4000)

    def test_bad_state_is_not_silently_reset_to_latest(self):
        sync=self.sync(); sync.initialize(); sync.path.write_text('{}',encoding='utf8')
        with self.assertRaises(ValueError): self.sync().initialize()

    def test_complete_archive_keeps_all_pages_and_excludes_other_account_and_metadata(self):
        import io
        from agentluo.conversation_history import export_text
        for i in range(205): self.add(str(i),content='message-'+str(i))
        self.add('private-other',user='other',content='must not export')
        output=io.BytesIO()
        with self.factory() as db: self.assertEqual(export_text(db,'fixture',output),205)
        result=output.getvalue().decode('utf8')
        self.assertIn('message-204',result); self.assertNotIn('must not export',result)
        self.assertNotIn('client_msg_id',result)
