# Bert-VITS2 推理源码

此目录保留 AYAKA 本地语音服务使用的 Bert-VITS2 v2.3 推理代码，包括兼容层、文本预处理与拼音映射。上游项目为 [Bert-VITS2](https://github.com/fishaudio/Bert-VITS2)，本目录沿用随源文件提供的 [GNU AGPL v3](LICENSE)。

随 AYAKA 公开的版本包含中文预处理的按需加载、独立的 BERT 设备选择、情绪参考特征缓存及适配本地发布的配置，见本仓库的 `Genshin_bert` 与 `ayaka-tts` 目录。

CMU Pronouncing Dictionary 由 Carnegie Mellon University 提供。如果要开发旧版英文推理，请下载 [与原分发文件内容一致的上游 cmudict.rep](https://raw.githubusercontent.com/fishaudio/Bert-VITS2/3e710e996f03d52476490c435899e76d688dcbf1/text/cmudict.rep)，放到调用它的 `text/english.py` 所在目录。该下载文件的 SHA-256 是 `d127b5ce8b8e695732701e8efde04b9b0fa11991218b1fb9d21bd0c9264636aa`。AYAKA 游戏内的中文合成使用拼音映射。

检查点、模型配置和 BERT 文件按其各自的许可准备。运行步骤见 [语音服务文档](../ayaka-tts/README.md)。
