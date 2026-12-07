"""Read-only, account-scoped pages of the canonical SQLite conversation log.

Insertion cursors use SQLite rowid (the raw log is append-only in normal use),
not timestamps: delayed replies and equal timestamps must not lose messages.
No model, memory update or transport side effects belong in this module.
"""
import json
from sqlalchemy import text


def metadata(value):
    try:
        result = json.loads(value or '{}')
        return result if isinstance(result, dict) else {}
    except (TypeError, ValueError):
        return {}


def read_page(db, user_id, *, after=None, before=None, count=50):
    if not 1 <= count <= 100 or (after is not None and before is not None):
        raise ValueError('Invalid history page')
    for cursor in (after, before):
        if cursor is not None and (type(cursor) is not int or not 0 <= cursor < 2**63):
            raise ValueError('Invalid history cursor')
    params = dict(user_id=user_id, count=count + 1)
    condition = ''
    if after is not None:
        condition = ' AND rowid > :cursor'; params['cursor'] = after
    elif before is not None:
        condition = ' AND rowid < :cursor'; params['cursor'] = before
    order = 'ASC' if after is not None else 'DESC'
    rows = db.execute(text(
        'SELECT rowid AS cursor, uuid, source, type, content, timestamp, meta_data '
        'FROM conversations WHERE user_id=:user_id' + condition +
        ' ORDER BY rowid ' + order + ' LIMIT :count'), params).mappings().all()
    more = len(rows) > count
    rows = [dict(row) for row in rows[:count]]
    if after is None:
        rows.reverse()
    return rows, more


def public_page(db, user_id, **options):
    records, more = read_page(db, user_id, **options)
    rows = []
    for row in records:
        data = metadata(row['meta_data'])
        content = row['content'] or ''
        if row['type'] == 'image':
            content = '[图片]' + (' ' + str(data['caption']) if data.get('caption') else '')
        rows.append(dict(cursor=row['cursor'], uuid=row['uuid'], role=row['source'],
            text=content, type=row['type'], timestamp=str(row['timestamp']),
            channel=data.get('channel', ''), request_id=data.get('client_msg_id')))
    return dict(rows=rows, has_more=more,
        cursor=records[-1]['cursor'] if records else options.get('after', 0) or 0,
        oldest=records[0]['cursor'] if records else 0)


def latest_cursor(db, user_id):
    return db.execute(text('SELECT coalesce(max(rowid),0) FROM conversations '
        'WHERE user_id=:user_id'), dict(user_id=user_id)).scalar_one()


def export_text(db, user_id, output):
    """Write a complete UTF-8 snapshot in bounded pages; no credentials/metadata."""
    cutoff = latest_cursor(db, user_id)
    cursor = 0; count = 0
    output.write('洛天依 · 共同聊天记录\n按服务器保存顺序排列；图片保留文字描述。\n\n'.encode('utf8'))
    while cursor < cutoff:
        rows, _ = read_page(db, user_id, after=cursor, count=100)
        if not rows:
            break
        for row in rows:
            if row['cursor'] > cutoff:
                return count
            data = metadata(row['meta_data'])
            label = '我' if row['source'] == 'user' else '天依'
            channel = {'desktop':'电脑', 'telegram':'Telegram'}.get(data.get('channel'), '')
            image = '[图片描述] ' if row['type'] == 'image' else ''
            output.write(f"[{row['timestamp']}] {label} {channel}\n{image}{row['content'] or ''}\n\n".encode('utf8'))
            count += 1; cursor = row['cursor']
    return count


def is_desktop_record(db, user_id, row):
    data = metadata(row['meta_data'])
    if row['source'] == 'user':
        return data.get('channel') == 'desktop'
    if row['source'] != 'agent':
        return False
    # Topic source IDs are client message IDs, not stored conversation UUIDs.
    # Support both for old imports without guessing from the message text.
    for identifier in data.get('source_message_ids', []):
        if not isinstance(identifier, str):
            continue
        found = db.execute(text(
            "SELECT meta_data FROM conversations WHERE user_id=:user_id AND source='user' "
            "AND (uuid=:identifier OR CASE WHEN json_valid(meta_data) THEN "
            "json_extract(meta_data,'$.client_msg_id') END=:identifier) LIMIT 1"),
            dict(user_id=user_id, identifier=identifier)).scalar()
        if metadata(found).get('channel') == 'desktop':
            return True
    return False
