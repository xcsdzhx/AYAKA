# AYAKA voice assets

`Genshin_bert/models/Genshin_bert_v23.pth` and its paired `config_new.json` are the Bert-VITS2 voice resources for the 神里绫华 speaker, supplied for public distribution with AYAKA by the repository owner after confirming permission. This notice does not change any underlying rights or license terms.

The companion text encoder is the original `hfl/chinese-roberta-wwm-ext-large` PyTorch weights at revision `a25cc9e05974bd9687e528edd516f2cfdb3f5db9`, with SHA-256 `4ac62d49144d770c5ca9a5d1d3039c4995665a080febe63198189857c6bd11cd`. [Upstream model card and files](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large/tree/a25cc9e05974bd9687e528edd516f2cfdb3f5db9). The text encoder is licensed Apache-2.0; its license and upstream model card accompany the weight file.

The CPU and NVIDIA CUDA installations use the same voice and text encoder. The installers download and verify the shared release parts automatically. The main setup provides the accompanying tokenizer files and inference runtime.

No PMX or textures, Ollama, chat models, credentials, or user save data are included in these asset bundles.
