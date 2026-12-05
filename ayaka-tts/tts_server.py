# -*- coding: utf-8 -*-
# SPDX-License-Identifier: AGPL-3.0-only
"""
神里绫华 语音合成 HTTP 服务（Bert-VITS2 v2.3）
- 使用便携包内的 Genshin_bert 环境与已训练模型。
- 对外提供:  GET /health   GET|POST /tts?text=...&emotion=...&lang=ZH  ->  audio/wav
用法（由 start_tts.bat 调起）:
    <便携 Python> tts_server.py [--port 7863] [--selftest "你好"]
"""
import os
import sys
import io
import re
import json
import math
import wave
import time
import argparse
import threading
import traceback
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

# ---- 定位包内 Genshin_bert 项目（仍可用环境变量覆盖）----
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENSHIN_DIR = os.path.abspath(
    os.environ.get("GENSHIN_BERT_DIR", os.path.join(PACKAGE_DIR, "Genshin_bert"))
)
MODEL_PATH = os.path.abspath(os.environ.get(
    "AYAKA_TTS_MODEL", os.path.join(GENSHIN_DIR, "models", "Genshin_bert_v23.pth")
))
CONFIG_PATH = os.path.abspath(os.environ.get(
    "AYAKA_TTS_CONFIG", os.path.join(GENSHIN_DIR, "models", "config_new.json")
))
SPEAKER = os.environ.get("AYAKA_TTS_SPEAKER", "神里绫华").strip()
SOURCE_URL = "https://github.com/xcsdzhx/AYAKA"
DEVICE_REQUEST = os.environ.get("AYAKA_TTS_DEVICE", "auto").strip().lower()
DEVICE = "cpu"
TORCH_VERSION = None
CUDA_VERSION = None
GPU_NAME = None
BERT_DEVICE = "cpu"


def _env_int(name, default, low, high):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _env_float(name, default, low, high):
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


# “画面优先”模式：不是全局降频，而是缩短连续计算并在语音块之间让出 GPU。
# 100 表示不节流；推荐 45~70。数值越低，3D 越流畅，但语音等待越久。
GPU_DUTY_PERCENT = _env_int("AYAKA_TTS_GPU_DUTY", 45, 20, 100)
GPU_YIELD_MIN_MS = _env_int("AYAKA_TTS_GPU_YIELD_MS", 60, 0, 500)
GPU_CHUNK_MAX = _env_int("AYAKA_TTS_GPU_CHUNK", 18, 10, 55)
CPU_THREADS = _env_int("AYAKA_TTS_CPU_THREADS", 6, 1, 12)
# Bert-VITS2 的 length_scale 越大语速越慢。1.03 只放慢约 3%，保留各情绪原有节奏。
SPEECH_LENGTH_MULTIPLIER = _env_float("AYAKA_TTS_LENGTH_MULTIPLIER", 1.03, 0.90, 1.20)
BERT_DEVICE_REQUEST = os.environ.get("AYAKA_TTS_BERT_DEVICE", "auto").strip().lower()
PROCESS_PRIORITY = "normal"

# 这个便携 Python 的扩展模块依赖 Library\bin。显式注册后，AYAKA 里的
# gpu-runtime 可以使用随包附带的 Python 包和动态链接库。
_dll_handles = []
if os.name == "nt" and hasattr(os, "add_dll_directory"):
    for _dll_dir in (
        os.path.join(GENSHIN_DIR, "bertvenv", "Library", "bin"),
        os.path.join(GENSHIN_DIR, "bertvenv"),
    ):
        if os.path.isdir(_dll_dir):
            _dll_handles.append(os.add_dll_directory(_dll_dir))

# 关键：切到项目根目录，让 ./bert ./text 等相对路径能被解析；并加入 import 路径
os.chdir(GENSHIN_DIR)
sys.path.insert(0, GENSHIN_DIR)

_net_g = None
_hps = None
_infer = None
_gpu_stream = None
_gpu_next_slot = 0.0
_lock = threading.Lock()
_cache = {}          # text -> wav bytes（简单内存缓存）
_cache_order = []
_CACHE_MAX = 64
PROSODY_VERSION = "natural-v8-dynamic-gpu-length-%.3f" % SPEECH_LENGTH_MULTIPLIER
_style_bert_cache = {}
_last_gpu_policy = None


def log(*a):
    print("[TTS]", *a, flush=True)


def prefer_graphics_priority():
    """降低 TTS 的 CPU 调度优先级，避免文本预处理抢占 3D 主线程。"""
    global PROCESS_PRIORITY
    if os.name != "nt":
        return
    try:
        import ctypes
        below_normal_priority_class = 0x00004000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.SetPriorityClass.restype = ctypes.c_int
        process = kernel32.GetCurrentProcess()
        if kernel32.SetPriorityClass(process, below_normal_priority_class):
            PROCESS_PRIORITY = "below-normal"
    except Exception as e:
        log("无法降低进程优先级，将继续使用普通优先级:", e)


def load_model():
    global _net_g, _hps, _infer, DEVICE, BERT_DEVICE, TORCH_VERSION, CUDA_VERSION, GPU_NAME, _gpu_stream
    log("加载配置与模型中……（首次较慢，请稍候）")
    t0 = time.time()
    import torch  # noqa
    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    TORCH_VERSION = torch.__version__
    CUDA_VERSION = torch.version.cuda
    if DEVICE_REQUEST in ("", "auto"):
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    elif DEVICE_REQUEST.startswith("cuda") and not torch.cuda.is_available():
        log("请求使用 CUDA，但当前不可用；自动回退到 CPU")
        DEVICE = "cpu"
    else:
        DEVICE = DEVICE_REQUEST
    BERT_DEVICE = DEVICE if BERT_DEVICE_REQUEST in ("", "auto") else BERT_DEVICE_REQUEST
    if BERT_DEVICE.startswith("cuda") and not torch.cuda.is_available():
        BERT_DEVICE = "cpu"
    if DEVICE.startswith("cuda"):
        GPU_NAME = torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark = True
        try:
            least_priority, _ = torch.cuda.get_stream_priority_range()
            _gpu_stream = torch.cuda.Stream(priority=least_priority)
        except Exception:
            _gpu_stream = None
        log("CUDA 已启用: %s (PyTorch %s, CUDA %s)" % (
            GPU_NAME, TORCH_VERSION, CUDA_VERSION))
        if GPU_DUTY_PERCENT < 100:
            log("画面优先模式: GPU 占空比约 %d%%，语音块上限 %d 字" % (
                GPU_DUTY_PERCENT, GPU_CHUNK_MAX))
            log("资源分流: 中文 BERT=%s (%d 个 CPU 线程)，声码器=%s" % (
                BERT_DEVICE, CPU_THREADS, DEVICE))
    else:
        log("当前使用 CPU；可设置 AYAKA_TTS_DEVICE=cuda 强制检查显卡")
    from utils import HParams
    from infer import get_net_g, infer, latest_version
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        _hps = HParams(**json.loads(f.read()))
    _net_g = get_net_g(MODEL_PATH, latest_version, DEVICE, _hps)
    _infer = infer
    install_style_bert_cache()
    # 确认说话人存在
    spk2id = _hps.data.spk2id
    if SPEAKER not in spk2id:
        log("警告: 说话人 '%s' 不在模型中，可用: %s" % (SPEAKER, list(spk2id.keys())[:10]))
        sid = None
    else:
        sid = spk2id[SPEAKER]
    log("模型就绪，用时 %.1fs，设备=%s，说话人=%s(id=%s)" % (
        time.time() - t0, DEVICE, SPEAKER, sid))


def install_style_bert_cache():
    """只在本进程中缓存情绪参考句向量；不修改 Genshin_bert 的任何文件。"""
    import torch
    import text.chinese_bert as cb
    if getattr(cb.get_bert_feature, "_ayaka_cached", False):
        return
    original = cb.get_bert_feature

    def cached_feature(text, word2ph, device=DEVICE, style_text=None, style_weight=0.7):
        # 原算法对主文本和 style_text 分别跑一次 BERT，再做线性混合。
        # 先让原函数只计算主文本；相同情绪参考句的均值向量则复用。
        actual_device = BERT_DEVICE
        base = original(text, word2ph, actual_device, None, style_weight)
        if not style_text:
            return base
        key = (str(actual_device), style_text)
        mean = _style_bert_cache.get(key)
        if mean is None:
            model = cb.models[actual_device]
            with torch.no_grad():
                inputs = cb.tokenizer(style_text, return_tensors="pt")
                for name in inputs:
                    inputs[name] = inputs[name].to(actual_device)
                result = model(**inputs, output_hidden_states=True)
                style_result = torch.cat(result["hidden_states"][-3:-2], -1)[0].cpu()
                mean = style_result.mean(0)
            _style_bert_cache[key] = mean
        return base * (1 - style_weight) + mean.unsqueeze(1) * style_weight

    cached_feature._ayaka_cached = True
    cb.get_bert_feature = cached_feature


# ---- 文本清洗：去掉【情绪】标签、*动作*、emoji 等 TTS 不支持的字符 ----
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF←-⇿⌀-⏿️]",
    flags=re.UNICODE,
)
# 允许：中日文、字母数字、常见标点与空白
_KEEP = re.compile(
    r"[^0-9A-Za-z一-鿿぀-ヿ㐀-䶿"
    r"，。！？、；：,\.!\?;:…~—\-—— 　\n]"
)


def sanitize(text):
    text = re.sub(r"^\s*【[^】]{1,8}】", "", text)      # 开头情绪标签
    text = re.sub(r"[（(][^）)]{0,10}[）)]", "", text)   # 圆括号内动作/情绪
    text = re.sub(r"\*[^*]{0,40}\*", "", text)           # *动作*
    text = _EMOJI.sub("", text)
    text = _KEEP.sub("", text)
    text = re.sub(r"[ 　]{2,}", " ", text).strip()
    return text


# ---- 情绪 → (情绪引导句, 韵律参数) ----
# style_text 用一句"带情绪的话"给 BERT 做语义参考，比单个情绪词效果强得多；
# sdp 高=语调更有起伏(更生动)，noise 高=情感更丰富，length>1=更慢更柔，weight=情绪引导强度
def _S(sdp, noise, noise_w, length, weight):
    return dict(sdp=sdp, noise=noise, noise_w=noise_w, length=length, weight=weight)

EMO_STYLE = {
    "微笑": ("嗯，能这样和你说说话，绫华觉得很温暖呢。", _S(0.48, 0.60, 0.85, 1.03, 0.62)),
    "平静": ("嗯，今天也是平静而美好的一天呢。",       _S(0.45, 0.58, 0.83, 1.05, 0.58)),
    "眨眼": ("呵呵，你看，绫华在对你眨眼睛哦。",       _S(0.52, 0.62, 0.86, 1.00, 0.68)),
    "开心": ("呀，太好了！绫华现在真的好开心呀！",     _S(0.60, 0.67, 0.90, 0.97, 0.82)),
    "温柔": ("别急，慢慢来，绫华会一直陪在你身边的。", _S(0.50, 0.60, 0.85, 1.10, 0.70)),
    "害羞": ("那个……你别这样看着绫华啦，好害羞的……", _S(0.52, 0.61, 0.86, 1.06, 0.78)),
    "脸红": ("讨、讨厌啦，突然说这种话，绫华的脸好烫……", _S(0.54, 0.63, 0.87, 1.05, 0.82)),
    "惊讶": ("诶？！怎么会这样，是真的吗？！",         _S(0.62, 0.70, 0.92, 0.92, 0.82)),
    "难过": ("对不起……绫华心里有点难受，鼻子酸酸的。", _S(0.44, 0.55, 0.80, 1.15, 0.78)),
    "伤心": ("呜……绫华的眼泪，快要忍不住了……",       _S(0.44, 0.55, 0.80, 1.16, 0.80)),
    "认真": ("请你认真听绫华说，这件事绫华是当真的。", _S(0.40, 0.52, 0.80, 1.00, 0.60)),
    "严肃": ("绫华有一件很重要的事，必须郑重地告诉你。", _S(0.40, 0.50, 0.80, 1.00, 0.58)),
    "撒娇": ("嘛~人家就要嘛，你就答应绫华好不好呀~",   _S(0.62, 0.68, 0.91, 1.04, 0.86)),
    "得意": ("哼哼，怎么样，绫华是不是很厉害呀？",     _S(0.56, 0.65, 0.88, 0.98, 0.76)),
    "星星眼": ("哇——好漂亮！绫华的眼睛都亮起来了！",   _S(0.62, 0.70, 0.91, 0.95, 0.84)),
    "调皮": ("嘻嘻，被绫华骗到了吧，逗你玩的啦~",     _S(0.60, 0.67, 0.90, 0.99, 0.80)),
    "吐舌": ("哔——绫华就要逗逗你，你能拿我怎么样呀？", _S(0.60, 0.67, 0.90, 0.98, 0.80)),
    "无奈": ("唉……真是拿你没办法呢，好吧好吧。",       _S(0.46, 0.58, 0.82, 1.09, 0.70)),
    "嗔怪": ("真是的！你这个人怎么这样啦，讨厌！",     _S(0.58, 0.67, 0.90, 0.99, 0.80)),
    "生气": ("绫华生气了！你要好好向绫华道歉才行！",   _S(0.58, 0.68, 0.91, 0.98, 0.80)),
    "感动": ("谢谢你……能听到这句话，绫华真的好感动。", _S(0.50, 0.60, 0.85, 1.12, 0.80)),
    "思考": ("唔……让绫华想想看，这个嘛……",           _S(0.50, 0.60, 0.85, 1.06, 0.65)),
}
DEF_STYLE = EMO_STYLE["微笑"]


def pick_style(emotion):
    if not emotion:
        return DEF_STYLE
    return EMO_STYLE.get(emotion.strip(), DEF_STYLE)


def split_sentences(text, max_len=55):
    parts = re.split(r"(?<=[。！？!?…\n])", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 过长的句子再按逗号切，避免 CPU 单句推理过久
        if len(p) > max_len:
            sub = re.split(r"(?<=[，,、；;：:])", p)
            buf = ""
            for s in sub:
                if len(s) > max_len:
                    if buf:
                        out.append(buf)
                        buf = ""
                    while len(s) > max_len:
                        out.append(s[:max_len])
                        s = s[max_len:]
                if len(buf) + len(s) > max_len and buf:
                    out.append(buf); buf = s
                else:
                    buf += s
            if buf:
                out.append(buf)
        else:
            out.append(p)
    return out or ([text] if text else [])


def group_inference_chunks(sentences, target_len=46, max_len=72):
    """把相邻短句合并，保留原标点交给模型处理，避免每个句号都重复跑一遍 BERT。"""
    chunks = []
    buf = ""
    for sent in sentences:
        if buf and len(buf) + len(sent) > max_len:
            chunks.append(buf)
            buf = sent
        else:
            buf += sent
        # 达到舒适长度后落一个块；短回复通常只需一次推理。
        if len(buf) >= target_len:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def normalize_gpu_allocation(value=None):
    """每次请求固定一份预算，不在合成过程中改变全局参数。占空比并非 GPU 硬限制。"""
    if not isinstance(value, dict):
        return {"enabled": GPU_DUTY_PERCENT < 100, "ttsShare": GPU_DUTY_PERCENT,
                "duty": GPU_DUTY_PERCENT, "chunk": GPU_CHUNK_MAX, "yieldMs": GPU_YIELD_MIN_MS}
    try:
        share = float(value.get("ttsShare", 45))
    except (TypeError, ValueError):
        share = 45
    share = int(round(max(20, min(80, share)))) if math.isfinite(share) else 45
    enabled = value.get("enabled") is not False
    return {"enabled": enabled, "ttsShare": share, "duty": share if enabled else 100,
            "chunk": int(round(10 + (share - 20) * 0.30)) if enabled else 72,
            "yieldMs": int(round(GPU_YIELD_MIN_MS * (100 - share) / 55)) if enabled else 0}


def wait_for_gpu_slot(policy):
    """按上一语音块的耗时留出空档，让 3D 渲染穿插执行。"""
    if not DEVICE.startswith("cuda") or policy["duty"] >= 100:
        return
    delay = _gpu_next_slot - time.perf_counter()
    if delay > 0:
        time.sleep(delay)


def account_gpu_time(active_seconds, policy):
    global _gpu_next_slot
    if not DEVICE.startswith("cuda") or policy["duty"] >= 100:
        _gpu_next_slot = 0.0
        return
    idle = active_seconds * (100.0 - policy["duty"]) / policy["duty"]
    idle = max(idle, policy["yieldMs"] / 1000.0)
    _gpu_next_slot = time.perf_counter() + idle


def normalize_speech_rate(value):
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return 1.0
    return round(max(0.70, min(1.30, rate)), 2) if math.isfinite(rate) else 1.0


def prosody_for(sent, base, index, total, speech_rate=1.0):
    """按句意和标点微调韵律；参数变化保持克制，避免每句像换了一个人。"""
    p = dict(base)
    tail = sent.rstrip()[-2:] if sent.rstrip() else ""
    if "？" in tail or "?" in tail:
        p["sdp"] += 0.055
        p["noise_w"] += 0.015
        p["length"] *= 0.965
        p["weight"] += 0.035
        gap = 0.22
    elif "！" in tail or "!" in tail:
        p["sdp"] += 0.07
        p["noise"] += 0.025
        p["length"] *= 0.94
        p["weight"] += 0.045
        gap = 0.15
    elif "…" in tail:
        p["sdp"] -= 0.025
        p["length"] *= 1.105
        p["weight"] += 0.02
        gap = 0.31
    elif re.search(r"[，,、；;：:]$", sent.rstrip()):
        p["length"] *= 1.015
        gap = 0.10
    else:
        gap = 0.18

    # 开头稍轻、结尾稍柔，形成完整的呼吸与落句，不再整段同一力度。
    if index == 0:
        p["weight"] *= 0.96
    if index == total - 1:
        p["length"] *= 1.025
        p["noise"] *= 0.985
        gap = max(gap, 0.22)
    elif not re.search(r"[。！？!?…，,、；;：:]$", sent.rstrip()):
        # 仅因 GPU 调度而切开的长句不要产生明显停顿。
        gap = 0.035
    # 很短的语气词需要多一点时值，否则会像被截断。
    if len(re.sub(r"\W", "", sent, flags=re.UNICODE)) <= 4:
        p["length"] *= 1.06

    p["sdp"] = min(0.72, max(0.34, p["sdp"]))
    p["noise"] = min(0.73, max(0.48, p["noise"]))
    p["noise_w"] = min(0.93, max(0.76, p["noise_w"]))
    p["length"] *= SPEECH_LENGTH_MULTIPLIER
    p["length"] = min(1.22, max(0.90, p["length"]))
    # 调整合成时值，保留音高；句间停顿也按同一倍率缩放。
    rate = normalize_speech_rate(speech_rate)
    p["length"] /= rate
    gap /= rate
    p["weight"] = min(0.90, max(0.48, p["weight"]))
    return p, gap


def to_wav_bytes(audio_float, sr):
    import numpy as np
    a = np.asarray(audio_float, dtype="float32")
    m = float(np.max(np.abs(a))) if a.size else 0.0
    if m > 1.0:
        a = a / m
    a = np.clip(a, -1.0, 1.0)
    pcm = (a * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def synth(text, emotion=None, language="ZH", speech_rate=1.0, gpu_allocation=None):
    import numpy as np
    import torch
    clean = sanitize(text)
    if not clean:
        raise ValueError("清洗后文本为空")
    sr = int(_hps.data.sampling_rate)
    style_text, p = pick_style(emotion)
    segments = []
    policy = normalize_gpu_allocation(gpu_allocation)
    if DEVICE.startswith("cuda") and policy["duty"] < 100:
        target_len = max(10, policy["chunk"] - 5)
        chunks = group_inference_chunks(
            split_sentences(clean, policy["chunk"]), target_len, policy["chunk"])
    else:
        chunks = group_inference_chunks(split_sentences(clean))
    for index, sent in enumerate(chunks):
        sp, gap_seconds = prosody_for(sent, p, index, len(chunks), speech_rate)
        wait_for_gpu_slot(policy)
        t_gpu = time.perf_counter()
        stream_context = torch.cuda.stream(_gpu_stream) if _gpu_stream is not None else nullcontext()
        with stream_context:
            audio = _infer(
                sent, emotion="中性",
                sdp_ratio=sp["sdp"], noise_scale=sp["noise"], noise_scale_w=sp["noise_w"],
                length_scale=sp["length"], sid=SPEAKER, language=language, hps=_hps, net_g=_net_g,
                device=DEVICE, reference_audio=None, skip_start=False, skip_end=False,
                style_text=style_text, style_weight=sp["weight"],
            )
        if _gpu_stream is not None:
            _gpu_stream.synchronize()
        account_gpu_time(time.perf_counter() - t_gpu, policy)
        part = np.asarray(audio, dtype="float32")
        # 极短淡入淡出可消除分句拼接处的爆音，同时不影响咬字。
        fade_n = min(int(sr * 0.008), max(0, part.size // 4))
        if fade_n:
            fade = np.linspace(0.0, 1.0, fade_n, dtype="float32")
            part[:fade_n] *= fade
            part[-fade_n:] *= fade[::-1]
        segments.append(part)
        segments.append(np.zeros(int(sr * gap_seconds), dtype="float32"))
    full = np.concatenate(segments) if segments else np.zeros(1, dtype="float32")
    return to_wav_bytes(full, sr), clean


def cached_synth(text, emotion, language, speech_rate=1.0, gpu_allocation=None):
    global _last_gpu_policy
    rate = normalize_speech_rate(speech_rate)
    policy = normalize_gpu_allocation(gpu_allocation)
    key = "%s|%s|%s|%.2f|%s|%s" % (PROSODY_VERSION, language, emotion, rate, json.dumps(policy, sort_keys=True), text)
    with _lock:
        _last_gpu_policy = policy
        if key in _cache:
            return _cache[key]
        t0 = time.time()
        wav, clean = synth(text, emotion, language, rate, gpu_allocation)
        log("合成 %.1fs  [%s, GPU duty=%s%%, chunk=%s] %s" % (
            time.time() - t0, emotion or "中性", policy["duty"], policy["chunk"], clean[:40]))
        _cache[key] = wav
        _cache_order.append(key)
        if len(_cache_order) > _CACHE_MAX:
            old = _cache_order.pop(0)
            _cache.pop(old, None)
        return wav


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def log_message(self, *a):
        pass

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _read_params(self):
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        params = {k: v[0] for k, v in q.items()}
        if self.command == "POST":
            ln = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(ln) if ln else b""
            if body:
                try:
                    params.update(json.loads(body.decode("utf-8")))
                except Exception:
                    pass
        return parsed.path, params

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()

    def _handle(self):
        path, params = self._read_params()
        if path == "/health":
            payload = json.dumps({
                "ok": _net_g is not None, "speaker": SPEAKER,
                "source": SOURCE_URL,
                "device": DEVICE, "sr": int(_hps.data.sampling_rate) if _hps else None,
                "gpu": GPU_NAME, "torch": TORCH_VERSION, "cuda": CUDA_VERSION,
                "gpuDuty": GPU_DUTY_PERCENT,
                "gpuChunk": GPU_CHUNK_MAX,
                "lastGPUAllocation": _last_gpu_policy,
                "bertDevice": BERT_DEVICE,
                "cpuThreads": CPU_THREADS,
                "lengthMultiplier": SPEECH_LENGTH_MULTIPLIER,
                "priority": PROCESS_PRIORITY,
                "prosody": PROSODY_VERSION,
                "cached_emotions": len(_style_bert_cache),
            }).encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if path == "/tts":
            text = (params.get("text") or "").strip()
            emotion = (params.get("emotion") or "").strip() or None
            language = (params.get("lang") or "ZH").strip().upper()
            rate = normalize_speech_rate(params.get("speechRate", 1.0))
            allocation = params.get("gpuAllocation")
            policy = normalize_gpu_allocation(allocation)
            if not text:
                self._err(400, "缺少 text 参数")
                return
            if _net_g is None:
                self._err(503, "模型尚未加载完成，请稍候再试")
                return
            try:
                wav = cached_synth(text, emotion, language, rate, allocation)
            except Exception as e:
                traceback.print_exc()
                self._err(500, "合成失败: %s" % e)
                return
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Ayaka-GPU-Duty", str(policy["duty"]))
            self.send_header("X-Ayaka-GPU-Chunk", str(policy["chunk"]))
            self.end_headers()
            self.wfile.write(wav)
            return
        self._err(404, "not found")

    def _err(self, code, msg):
        payload = json.dumps({"error": msg}).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7863)
    ap.add_argument("--selftest", type=str, default=None)
    args = ap.parse_args()

    prefer_graphics_priority()
    load_model()

    # 中文 BERT 在第一次 infer 时才真正载入。把这笔开销放到服务启动阶段，
    # 玩家看到“语音已就绪”后，第一句回复就不再承担懒加载等待。
    if args.selftest is None:
        try:
            t0 = time.time()
            synth("嗯，欢迎回来。", "微笑")
            log("中文语音预热完成，用时 %.1fs" % (time.time() - t0))
        except Exception as e:
            log("预热未完成（不影响继续使用）:", e)

    if args.selftest is not None:
        wav, clean = synth(args.selftest or "你好呀，我是神里绫华。")
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest.wav")
        with open(out, "wb") as f:
            f.write(wav)
        log("自测完成 -> %s (%d bytes)  文本=%s" % (out, len(wav), clean))
        return

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as e:
        log("端口 %d 无法监听——语音服务可能已经在运行了（直接玩即可）。%s" % (args.port, e))
        return
    log("语音服务已启动: http://127.0.0.1:%d  (/health, /tts)" % args.port)
    log("关闭此窗口即可停止。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
