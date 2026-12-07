# 离线回归

在仓库根目录运行 `python -m unittest discover -s tests -v`。套件包括 18 个分层记忆、6 个历史同步、5 个语音候选缓存和 3 个终端集成用例。终端用例验证 SQLite 文件重启回读、模拟 Ollama 消息传递和请求失败时不落库；其余用例使用内存 SQLite 或模拟接口。
