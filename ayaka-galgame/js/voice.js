// 绫华语音：调用 /api/tts 合成，用 WebAudio 播放并按实时音量驱动口型
import { localChineseVoice, speakLocalChinese } from './system-voice.js';

export class Voice {
  constructor() {
    this.enabled = localStorage.getItem('ayaka_voice_off') !== '1';
    this.ctx = null;
    this.analyser = null;
    this.cur = null;      // 当前音源
    this.token = 0;       // 播放令牌，新的播放会作废旧的
    this.available = null; // null 未知 / true / false
    this._raf = null;
    this._env = 0;         // 音量包络(平滑)，避免口型/动作跟随原始 RMS 抖动
    this._shape = { round: 0, wide: 0 };
    this.pendingSynthesis = 0;
    this.speechRate = 1;
  }

  unlock() {
    if (!this.ctx) {
      try {
        this.ctx = new (window.AudioContext || window.webkitAudioContext)();
        this.analyser = this.ctx.createAnalyser();
        this.analyser.fftSize = 512;
        this.analyser.smoothingTimeConstant = 0.6;
        this._buf = new Uint8Array(this.analyser.frequencyBinCount);
        this._freq = new Uint8Array(this.analyser.frequencyBinCount);
        this.gain = this.ctx.createGain();
        this.gain.gain.value = 1.0;
        this.analyser.connect(this.gain);
        this.gain.connect(this.ctx.destination);
      } catch (e) { console.warn('voice ctx fail', e); }
    }
    if (this.ctx && this.ctx.state === 'suspended') this.ctx.resume().catch(() => {});
  }

  setEnabled(on) {
    this.enabled = on;
    localStorage.setItem('ayaka_voice_off', on ? '0' : '1');
    if (!on) this.stop();
  }

  async status() {
    try {
      const r = await fetch('/api/tts-status');
      const j = await r.json();
      this.available = !!j.ok;
      this.speechRate = Number(j.speechRate) || this.speechRate;
      return { ...j, localVoice: !!localChineseVoice() };
    } catch (e) {
      this.available = false;
      return { ok: false, localVoice: !!localChineseVoice(), error: String(e) };
    }
  }

  stop() {
    this.token++;
    this.systemPlayback?.abort();
    this.systemPlayback = null;
    if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
    if (this.cur) {
      try { this.cur.onended = null; this.cur.stop(); } catch {}
      this.cur = null;
    }
    this.finishWav?.();
  }

  /**
   * 合成并播放。handlers: { onSynthesisStart(), onSynthesisEnd(), onStart(durSec), onLevel(0..1), onEnd(reason), onError(err) }
   * 返回 Promise，播放结束/失败后 resolve。
   */
  async speak(text, emotion, handlers = {}) {
    if (!this.enabled) { handlers.onEnd && handlers.onEnd('disabled'); return; }
    this.unlock();
    this.stop();
    this._env = 0;
    this._shape.round = this._shape.wide = 0;
    const my = ++this.token;
    let synthesisBusy = true;
    this.pendingSynthesis++;
    const endSynthesis = () => {
      if (!synthesisBusy) return;
      synthesisBusy = false;
      this.pendingSynthesis = Math.max(0, this.pendingSynthesis - 1);
      handlers.onSynthesisEnd && handlers.onSynthesisEnd();
    };
    handlers.onSynthesisStart && handlers.onSynthesisStart();
    try {
      const r = await fetch('/api/tts', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, emotion }),
      });
      if (my !== this.token) return; // 已被新的播放取代
      this.speechRate = Number(r.headers.get('X-Ayaka-Speech-Rate')) || this.speechRate;
      if (!r.ok) {
        let msg = `TTS ${r.status}`;
        try { msg = (await r.json()).error || msg; } catch {}
        throw new Error(msg);
      }
      const arr = await r.arrayBuffer();
      if (my !== this.token) return;
      this.available = true;
      const audioBuf = await this.ctx.decodeAudioData(arr.slice(0));
      if (my !== this.token) return;
      endSynthesis();

      const src = this.ctx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(this.analyser);
      this.cur = src;
      handlers.onStart && handlers.onStart(audioBuf.duration);

      await new Promise((resolve) => {
        const finish = () => { this.finishWav = null; resolve(); };
        this.finishWav = finish;
        src.onended = () => {
          if (my !== this.token) return;
          if (this._raf) { cancelAnimationFrame(this._raf); this._raf = null; }
          handlers.onLevel && handlers.onLevel(0, { round: 0, wide: 0 });
          handlers.onEnd && handlers.onEnd('done');
          this.cur = null;
          finish();
        };
        const tick = () => {
          if (my !== this.token) { resolve(); return; }
          this.analyser.getByteTimeDomainData(this._buf);
          let sum = 0;
          for (let i = 0; i < this._buf.length; i++) {
            const v = (this._buf[i] - 128) / 128;
            sum += v * v;
          }
          const rms = Math.sqrt(sum / this._buf.length);
          const target = Math.min(1, rms * 3.0);
          // 包络跟随：张嘴较快(attack)、闭嘴慢(release)，输出平滑不抖也不顿挫
          const a = target > this._env ? 0.25 : 0.10;
          this._env += (target - this._env) * a;
          // 由低/中/高频比例估计“圆唇”和“扁唇”，只作缓慢形状变化，不追逐每个采样点。
          this.analyser.getByteFrequencyData(this._freq);
          const avg = (lo, hi) => {
            let s = 0; for (let i = lo; i < hi; i++) s += this._freq[i];
            return s / Math.max(1, hi - lo);
          };
          const low = avg(2, 10), mid = avg(10, 32), high = avg(32, 72);
          const voiced = this._env > 0.055;
          const roundTarget = voiced ? Math.max(0, Math.min(1, 0.34 + (low - mid) / 85)) : 0;
          const wideTarget = voiced ? Math.max(0, Math.min(1, 0.24 + (high - low) / 95)) : 0;
          this._shape.round += (roundTarget - this._shape.round) * 0.09;
          this._shape.wide += (wideTarget - this._shape.wide) * 0.08;
          handlers.onLevel && handlers.onLevel(this._env, this._shape);
          this._raf = requestAnimationFrame(tick);
        };
        this._raf = requestAnimationFrame(tick);
        src.start();
      });
    } catch (e) {
      if (my !== this.token) return;
      this.available = false;
      endSynthesis();
      const controller = new AbortController();
      this.systemPlayback = controller;
      const result = await speakLocalChinese(text, this.speechRate, {
        signal: controller.signal,
        onStart: () => { if (my === this.token) handlers.onStart?.(null, 'system'); },
      });
      if (my !== this.token || result === 'cancelled') return;
      this.systemPlayback = null;
      if (result === 'played') {
        handlers.onEnd?.('done');
        return;
      }
      handlers.onError && handlers.onError(e);
      handlers.onEnd && handlers.onEnd('error');
    } finally {
      endSynthesis();
    }
  }
}
