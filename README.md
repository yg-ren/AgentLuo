# AgentLuo · 个人维护版核心模块

我日常使用并维护一个洛天依对话助手。桌面和 Telegram 都能接入同一段对话。这个仓库从我维护的版本中抽出三个可以独立运行和测试的模块，展示助手怎样记住一件事、跨端接续对话，以及在语音通话中预先准备回复。

## 跑一次记忆回放

需要 Python 3.10 或以上版本。以下命令在仓库根目录运行。

```shell
python -m pip install -r requirements.txt
python -m agentluo.chat
```

可以输入“样品瓶放在蓝色盒子里”和“明天要检查标签”，再输入 `/exit`。重新运行后用 `/history` 查看四条往返消息，或用 `/recall 蓝色盒子` 搜索事件。默认模式使用固定回复，历史和事件保存在当前目录的 `.agentluo-demo/chat.sqlite3`。如果本机 Ollama 已有模型，把 `ollama list` 中的模型名传给 `python -m agentluo.chat --model 模型名`，即可让模型依据近期对话和检索到的记忆作答。[Ollama 本机对话接口](https://docs.ollama.com/api/chat)

以下两条命令可分别验证去重和运行回归用例。

```shell
python -m agentluo.demo
python -m unittest discover -s tests -v
```

示例把同一段虚构对话写入内存 SQLite 两次。第一行应显示 `Episodes after replay: 1`。随后程序归档当天的事件，按日期查询日记，并打印包含“蓝色盒子”的记录。整个过程只使用本地数据；模型接口可以通过构造函数接入。

## 我维护的扩展

| 模块 | 解决的问题 | 如何验证 |
| --- | --- | --- |
| [分层记忆](agentluo/layered_memory.py) | 将对话组织为事件、按用户时区划分的日记和长期记忆，保留源消息标识。精确检索可让重排模型拒绝全部候选。 | 回放重复消息，检查同一事件只写入一次。给重排器无关候选，检查它能返回空结果。[回归用例](tests/test_layered_memory.py) |
| [跨端历史同步](agentluo/history_sync.py) | 根据消息来源识别桌面回复，按 SQLite 插入游标同步到指定会话。每个已确认的长消息分段单独保存进度。 | 构造相同时间戳的多页数据、不同账户和发送中断，检查同步顺序与重启位置。[回归用例](tests/test_history_sync.py) |
| [语音回复缓存](agentluo/speculative_reply.py) | 根据上一轮对话预测普通闲聊意图并提前合成多个候选。下一轮通过模型判断、置信度和有效期决定能否复用。 | 用模拟模型和 TTS 检查过期、低置信度、需要完整流程的请求，以及同意图候选轮换。[回归用例](tests/test_speculative_reply.py) |

同步进度以发送方收到确认为准。消息已送达、确认却在网络中丢失时，重试仍可能重复发送。语音测试衡量缓存策略是否按约定执行，实际通话时延取决于接入的模型和 TTS 服务。

## 来源与署名

- 本项目直接派生自 Haoyang Liu（SheepLiu712）及贡献者维护的洛天依对话项目。上游提供角色对话、桌面及移动客户端、记忆与歌声等基础。Git 共同祖先为 `b24588a`。作者的公开主页标注其为清华大学博士生。[上游仓库](https://github.com/SheepLiu712/Agent-LuoTianyi) · [派生基点](https://github.com/SheepLiu712/Agent-LuoTianyi/commit/b24588af3ec4e958ff0b51db9a1b9918ceab5573) · [作者主页](https://github.com/SheepLiu712)
- 上游语音合成使用 GPT-SoVITS，并集成轻量推理实现 GSV-TTS-Lite。我维护的完整应用还接入了 IndexTTS2 合成和 Qwen3-ASR 识别。此处发布语音缓存算法和模拟接口。[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) · [GSV-TTS-Lite](https://github.com/chinokikiss/GSV-TTS-Lite) · [IndexTTS](https://github.com/index-tts/index-tts) · [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- 上游另在 README 中致谢 VCPedia 知识库及火爆鸡王制作的 Live2D 模型。这些资源由各自权利人管理。此仓库只含 Python 源码、合成示例与测试，并保留上游 MIT 声明。[上游资源说明](https://github.com/SheepLiu712/Agent-LuoTianyi#readme) · [LICENSE](LICENSE)

发布代码取自个人分支的 `c039f88` 快照。为方便复现，这个版本增加了 SQLite 终端客户端与回放示例，采用显式注入的模型与向量库接口，精简账户表，并从原测试套件选择能独立运行的用例。个人日用部署还包括桌宠、Telegram、作息和语音服务。上游桌面应用的入口与资源获取方式见上游仓库。
