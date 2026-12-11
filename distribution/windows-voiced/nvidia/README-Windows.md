# AYAKA 独立显卡版（仅 NVIDIA CUDA，AMD 独显不能用）

完整解压安装包到新目录，双击 `Install_AYAKA.bat`。它会检查 NVIDIA 显卡和驱动，安装游戏和 CUDA 语音环境，并从 GitHub 自动补齐神里绫华音色及中文 BERT。CUDA 组件取自 PyTorch 官方，下载总量约 4.36 GB，建议留出至少 20 GB 磁盘空间。

装好后双击生成的 `AYAKA/Start_AYAKA.bat`，可在「AI 与语音设置」中点「试听语速」。AMD 独显、核显或不支持本版 CUDA 的 NVIDIA 电脑请选择 CPU 推理版。

原 PMX 和贴图未包含。有权使用的角色素材放到 `ayaka-galgame/assets/character/`，保留贴图相对目录，将 PMX 入口文件命名为 `model.pmx`。谈心仍需自行配置 AI 后端。

本包不改显卡驱动或系统 Python，不覆盖旧游戏目录，也不含 Ollama、聊天模型、密钥或存档。语音资源来源见安装目录内 `VOICE-ASSETS-SOURCES.md`。
