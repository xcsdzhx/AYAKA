# AYAKA · 雪霁初逢

使用 Three.js 和 MMD 模型的非官方 3D 同人游戏。剧情模式有分支结局。谈心模式支持本地 Ollama 和在线模型 API，带对话记忆、情绪动作与可选语音。摄像头视角追踪和全息视差在本机浏览器处理。

## Windows 首次启动

Windows x64 只需选一个联网安装包：

- [CPU 推理版（无独立显卡下这个，含绫华音色）](https://github.com/xcsdzhx/AYAKA/releases/download/v1.2.1/AYAKA_1.2.1_CPU_With_Ayaka_Voice_Windows_x64.zip)：语音由 CPU 推理，首次下载约 2.44 GB。AMD 独显也选这个版本，3D 画面仍可用兼容显卡渲染。
- [独立显卡版（仅 NVIDIA CUDA，AMD 独显不能用；含绫华音色）](https://github.com/xcsdzhx/AYAKA/releases/download/v1.2.1/AYAKA_1.2.1_NVIDIA_With_Ayaka_Voice_Windows_x64.zip)：需要支持 CUDA 13 的 NVIDIA 显卡及驱动。CUDA 依赖取自 PyTorch 官方，首次下载总量约 4.36 GB。

解压到新文件夹，双击 `Install_AYAKA.bat`。两版都会自动下载、校验并安装神里绫华音色、配套配置和中文 BERT；无需手动下载素材分卷或另装 Python。安装完成后双击 `AYAKA/Start_AYAKA.bat`。

已有旧版语音运行环境、只缺音色的人可以用 [旧安装补齐音色（CPU / NVIDIA 通用）](https://github.com/xcsdzhx/AYAKA/releases/download/v1.2.1/AYAKA_1.2.1_Voice_Assets_Repair_Windows_x64.zip)。把补齐包的文件放到现有 `Start_AYAKA.bat` 同一层，运行 `Install_Voice_Assets.bat`。它会保留已配置的其他音色、密钥和存档。

原版神里绫华 PMX 和贴图仍需另备获准使用的素材；谈心需要自己的 AI 后端。历史组件见 [v1.2.1 发布页](https://github.com/xcsdzhx/AYAKA/releases/tag/v1.2.1)。

如果需要开发源码，可以按以下方式启动：

1. 安装 [Node.js 22 或更新版本](https://nodejs.org/)，并使用支持 WebGL 的浏览器。
2. 在 GitHub 的 **Code → Download ZIP** 下载并完整解压源码，也可以克隆仓库。
3. 双击仓库根目录的 `Start_AYAKA.bat`。首次启动会通过 npm 下载锁定的网页依赖，随后打开游戏。

初次进入可用内置的原创 3D 雪灯体验角色游玩剧情。谈心模式需要在设置中选择自己的 Ollama 模型或在线 API。语音服务未配置时，浏览器会尝试用系统已安装的本机普通话音色朗读；缺少本机音色时可用文字继续。

也可以在 PowerShell 中手动启动。

```powershell
npm.cmd --prefix ayaka-galgame ci
npm.cmd --prefix ayaka-galgame start
```

手动启动后打开 [本机游戏](http://127.0.0.1:8737/ayaka-galgame/)。谈心记录与密钥保存在本机的 `.private/`，设置保存在 `ayaka-galgame/ai-config.json`。

## 添加角色、音色和摄像头

- **角色**。将有权使用的 PMX 放到 `ayaka-galgame/assets/character/model.pmx`，保持贴图相对路径，刷新页面。表情和动作依赖模型的骨骼与表情名称。
- **自备音色**。需要有权使用的 Bert-VITS2 音色权重、对应配置和 Python 环境。[语音服务文档](ayaka-tts/README.md)
- **摄像头追踪**。配置 MediaPipe 任务文件后，在游戏中点击“视角追踪”并授权摄像头。[人脸定位模型安装](ayaka-galgame/assets/models/README.md)

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `ayaka-galgame/` | 界面、剧情、3D 渲染、动作、摄像头、AI 和记忆服务 |
| `ayaka-tts/` | Python 语音合成服务、语速和显卡预算 |
| `Genshin_bert/` | Bert-VITS2 推理源码与文本处理 |
| `updater/` | Windows 更新打包、校验、安装和回退工具 |

已有便携版的玩家可以通过版本页获取对应的累计更新包。解压更新包后执行 `Install_Update.bat` 并选择原 AYAKA 目录。首次安装请选择上面对应的 Windows 版本。[历史更新包](https://github.com/xcsdzhx/AYAKA/releases/tag/v1.2.0)

## 许可

游戏、Node.js 服务和更新工具沿用 [ISC](LICENSE)。Bert-VITS2 推理代码和直接使用它的语音服务按 [AGPL-3.0](Genshin_bert/LICENSE) 分发。第三方说明见 [Genshin_bert/NOTICE.md](Genshin_bert/NOTICE.md)。

摄像头依赖由 [MediaPipe](https://github.com/google-ai-edge/mediapipe) 提供，渲染和 MMD 加载依赖 [Three.js](https://github.com/mrdoob/three.js)。角色和原作素材归各自权利人所有。PMX、贴图及音色权重由使用者按各自许可准备。
