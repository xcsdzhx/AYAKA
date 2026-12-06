# AYAKA 本地语音服务

语音合成通过环回地址 `127.0.0.1:7863` 提供，用于接入你自己准备的兼容音色。首次安装可直接进入游戏，浏览器能使用已有的本机普通话音色，也可以用文字游玩。

## 使用现有的 Bert-VITS2 环境

在你的兼容 Python 环境中，从 AYAKA 仓库根目录执行。将 `GENSHIN_BERT_DIR` 改为你的 Bert-VITS2 推理目录。

```powershell
$env:GENSHIN_BERT_DIR = 'C:\path\to\Genshin_bert'
python ayaka-tts/tts_server.py --port 7863
```

默认检查点是推理目录中的 `models/Genshin_bert_v23.pth`，默认模型配置是 `models/config_new.json`，说话人是配置中的“神里绫华”。也可以设置 `AYAKA_TTS_MODEL`、`AYAKA_TTS_CONFIG`、`AYAKA_TTS_SPEAKER`，使用其他有权使用的兼容 v2.3 中文模型。

## 使用仓库中的推理源码

使用 Python 3.11。按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装适用于你的 CPU 或 CUDA 的 PyTorch 和匹配的 TorchAudio，再安装其余依赖。

```powershell
python -m pip install -r ayaka-tts/requirements.txt
python ayaka-tts/tts_server.py --port 7863
```

将使用的检查点和对应配置放到 `Genshin_bert/models/`，并按 [BERT 清单](../Genshin_bert/bert/bert_models.json) 准备 `Genshin_bert/bert/` 下对应的模型目录。目录内应包含各模型的权重和 tokenizer 配置。CPU 推理可通过 `AYAKA_TTS_DEVICE=cpu` 选用；默认自动选择可用的 CUDA 或 CPU。

服务状态可访问 [本机健康接口](http://127.0.0.1:7863/health)。语速和合成预算可以在游戏设置中保存。

语音服务及随仓库提供的推理代码依据 [AGPL-3.0](../Genshin_bert/LICENSE) 发布。
