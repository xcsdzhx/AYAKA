# AYAKA · 雪霁初逢

使用 Three.js 和 MMD 模型的非官方 3D 同人游戏。剧情模式有分支结局。谈心模式支持本地 Ollama 和在线模型 API，带对话记忆、情绪动作与可选语音。摄像头视角追踪和全息视差在本机浏览器处理。

## 从源码启动

安装 Node.js 22 或更新版本，并使用支持 WebGL 的浏览器。将有权使用的 PMX 放到 `ayaka-galgame/assets/character/model.pmx`，保留模型引用的贴图相对路径。骨骼和表情名称会影响动作与口型的兼容性。

在仓库根目录运行以下命令。

```powershell
npm --prefix ayaka-galgame ci
npm --prefix ayaka-galgame start
```

打开 [本机游戏](http://127.0.0.1:8737/ayaka-galgame/)。在游戏设置里选择 Ollama 或 API 服务。在线模式使用你在设置中填入的密钥。谈心记录与密钥保存在本机的 `.private/`，配置保存在 `ayaka-galgame/ai-config.json`。

使用摄像头追踪前，请准备 [MediaPipe 人脸定位模型](ayaka-galgame/assets/models/README.md)。已拥有兼容的 Bert-VITS2 音色和模型配置时，可以按 [语音服务文档](ayaka-tts/README.md) 启动本地 TTS。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `ayaka-galgame/` | 界面、剧情、3D 渲染、动作、摄像头、AI 和记忆服务 |
| `ayaka-tts/` | Python 语音合成服务、语速和显卡预算 |
| `Genshin_bert/` | Bert-VITS2 推理源码与文本处理 |
| `updater/` | Windows 更新打包、校验、安装和回退工具 |

已有 Windows 安装的玩家可从 [Releases](https://github.com/xcsdzhx/AYAKA/releases) 下载相应的累计更新包。解压后执行 `Install_Update.bat` 并选择原 AYAKA 目录。便携版的启动脚本和更新助手也保留在源码中。

## 许可

游戏、Node.js 服务和更新工具沿用 [ISC](LICENSE)。Bert-VITS2 推理代码和直接使用它的语音服务按 [AGPL-3.0](Genshin_bert/LICENSE) 分发。第三方说明见 [Genshin_bert/NOTICE.md](Genshin_bert/NOTICE.md)。

摄像头依赖由 [MediaPipe](https://github.com/google-ai-edge/mediapipe) 提供，渲染和 MMD 加载依赖 [Three.js](https://github.com/mrdoob/three.js)。角色和原作素材归各自权利人所有。PMX、贴图及音色权重由使用者按各自许可准备。
