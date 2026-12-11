# AYAKA CPU 推理版（无独立显卡下这个）

完整解压安装包到新目录，双击 `Install_AYAKA.bat`。安装器从 GitHub 自动准备游戏、语音运行环境、神里绫华音色和中文 BERT，首次下载约 2.44 GB。看到安装成功后，双击生成的 `AYAKA/Start_AYAKA.bat`。

音色已经装好，可在游戏的「AI 与语音设置」里点「试听语速」。AMD 独显电脑也选此版；语音用 CPU 合成，画面仍可用兼容显卡渲染。

原 PMX 和贴图未包含。有权使用的角色素材放到 `ayaka-galgame/assets/character/`，保留贴图相对目录，将 PMX 入口文件命名为 `model.pmx`。谈心需要自行配置 AI 后端。

不覆盖旧安装，不改系统 Python，不含 Ollama、本地聊天模型、密钥和存档。语音资源来源见安装目录内 `VOICE-ASSETS-SOURCES.md`。
