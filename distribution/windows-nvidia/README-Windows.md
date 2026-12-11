# AYAKA 独立显卡版（仅 NVIDIA CUDA，AMD 独显不能用）

本安装目录包括游戏、Node.js、网页依赖、摄像头定位模型和 NVIDIA CUDA 13.0 语音环境。双击 `Start_AYAKA.bat` 启动。需要能运行对应 PyTorch CUDA 程序的 NVIDIA 显卡和驱动；AMD 独显或只有核显时用 CPU 推理版。

启动文件同级已有 `ayaka-galgame`、`ayaka-tts` 和 `Genshin_bert`。不要只移动启动文件，或在已有安装里额外套一层 `AYAKA`。安装器不会更改系统 Python 或显卡驱动。

## 添加角色和音色

- **角色**：获取有权使用的 PMX 与完整贴图，把它们放在 `ayaka-galgame/assets/character/`，保持贴图的相对位置，将模型入口改名为 `model.pmx`。你可以查看[作者的模型配布介绍](https://www.bilibili.com/video/BV1x3411h7cx/)。
- **音色权重及配置**：把获准使用的 Bert-VITS2 v2.3 音色及其配套配置分别放到 `Genshin_bert/models/Genshin_bert_v23.pth` 和 `Genshin_bert/models/config_new.json`。
- **中文 BERT 基础权重**：只有使用本地合成音色才需要。运行同目录的 `Download_Chinese_BERT.bat`，从 HFL 的[官方发布](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large/tree/a25cc9e05974bd9687e528edd516f2cfdb3f5db9)下载并校验 `pytorch_model.bin`（约 1.31 GB）。已有同一文件时，可以把它放进 `Genshin_bert/bert/chinese-roberta-wwm-ext-large/`。

发包时没有附带限制二次分发的角色和贴图，也没有附带授权不明的专属音色。未添加这些资源也能启动游戏，用内置体验角色和系统语音或纯文字游玩。谈心的 AI 后端需在设置中选择自己的 API 或本机服务。

本包没有 Ollama、本地聊天模型、个人存档或 API 密钥。要退出可以运行 `Stop_AYAKA.bat`。

第三方说明见 `runtime/node/LICENSE.txt`、各网页依赖的许可、`ayaka-galgame/assets/models/NOTICE.txt` 与 `VOICE-SOURCES.md`。

本版使用 [PyTorch 2.11.0 CUDA 13.0 官方 Windows 构建](https://download.pytorch.org/whl/cu130/torch/)与[对应 TorchAudio](https://download.pytorch.org/whl/cu130/torchaudio/)，安装时校验文件，不把你本机的 CUDA 环境复制上网。驱动兼容范围可参考 [NVIDIA 官方说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。
