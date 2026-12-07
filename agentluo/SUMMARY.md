# Python 模块

`python -m agentluo.chat` 默认使用固定回复，在本地 SQLite 保存多轮交流，支持重启后回看历史及检索。可选的 `--model` 参数使用本机 Ollama。 `python -m agentluo.demo` 会创建内存 SQLite、回放同一条事件、生成日记并按日期检索。进程退出时演示数据库释放。

`models.py` 定义 SQLite 表。`layered_memory.py` 提供记忆写入、归档、检索和任务队列，模型和向量接口在 `adapters.py`。`conversation_history.py` 与 `history_sync.py` 实现按账户读取和分段同步。`speculative_reply.py` 提供语音候选缓存。

测试使用 SQLite 和模拟的模型、语音及发送接口。
