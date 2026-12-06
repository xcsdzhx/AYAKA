// 非技术化 AI 设置页：选择本地 Ollama 或云端 API，并自动发现 Ollama 全部模型。
import { speakLocalChinese } from './system-voice.js';

const $ = (s) => document.querySelector(s);

const MODEL_HINTS = {
  openai: ['gpt-5-mini', 'gpt-5.1', 'gpt-4.1-mini'],
  deepseek: ['deepseek-v4-flash', 'deepseek-v4-pro'],
  anthropic: ['claude-sonnet-5', 'claude-opus-4-8'],
  custom: [],
};

function sizeText(n) {
  if (!n) return '';
  const gb = n / 1024 / 1024 / 1024;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${(n / 1024 / 1024).toFixed(0)} MB`;
}

export class AISettingsUI {
  constructor({ onSaved, onPreviewStart, onPreviewBusy, onGPUChanged } = {}) {
    this.onSaved = onSaved;
    this.onPreviewStart = onPreviewStart;
    this.onPreviewBusy = onPreviewBusy;
    this.onGPUChanged = onGPUChanged;
    this.savedGPU = { enabled: true, ttsShare: 45 };
    this.data = null;
    this.current = 'ollama';
    this.lastCloud = 'openai';
    this.clearKey = false;
    this.ollamaModels = [];
    this.savedSpeechRate = 1.0;
    this.previewToken = 0;
    this.previewBusy = false;
    this.pendingPreviewSynthesis = 0;
    this._bind();
    this.loadGPU();
  }

  _bind() {
    $('#btn-ai-settings').onclick = () => this.open();
    $('#ai-settings-open').onclick = (e) => { e.stopPropagation(); this.open(); };
    $('#settings-local').onclick = () => this._switch('ollama');
    $('#settings-cloud').onclick = () => this._switch(this.lastCloud || 'openai');
    $('#settings-provider').onchange = (e) => this._switch(e.target.value);
    $('#settings-refresh-models').onclick = () => this.refreshOllama();
    $('#settings-model-search').oninput = () => this._renderOllamaModels();
    $('#settings-model').oninput = () => this._syncModelSelection();
    $('#settings-save').onclick = () => this.save(false);
    $('#settings-save-test').onclick = () => this.save(true);
    $('#settings-clear-key').onclick = () => {
      this.clearKey = true;
      $('#settings-api-key').value = '';
      $('#settings-api-key').placeholder = '保存后将清除已存密钥';
      this._status('密钥将在保存后清除。');
    };
    $('#ai-settings .overlay-close').onclick = () => this.close();
    $('#settings-backdrop').onclick = () => this.close();
    $('#settings-speech-rate').oninput = (e) => this._setSpeechRate(e.target.value);
    document.querySelectorAll('[data-speech-rate]').forEach((button) => {
      button.onclick = () => this._setSpeechRate(button.dataset.speechRate);
    });
    $('#settings-voice-save').onclick = () => this.saveVoice();
    $('#settings-voice-preview').onclick = () => this.previewVoice();
    $('#settings-gpu-enabled').onchange = () => this._setGPU(this._gpuDraft());
    $('#settings-gpu-share').oninput = () => this._setGPU(this._gpuDraft());
    document.querySelectorAll('[data-gpu-share]').forEach(button => {
      button.onclick = () => this._setGPU({ enabled: true, ttsShare: Number(button.dataset.gpuShare) });
    });
    $('#settings-gpu-save').onclick = () => this.saveGPU();
    window.addEventListener('keydown', (event) => {
      if ($('#ai-settings').classList.contains('hidden')) return;
      if (event.key === 'Escape') {
        event.preventDefault(); event.stopImmediatePropagation(); this.close();
      }
      if (event.key !== 'Tab') return;
      const focusable = [...$('#ai-settings').querySelectorAll('button,input,select,summary')]
        .filter((element) => !element.disabled && element.getClientRects().length);
      const first = focusable[0], last = focusable.at(-1);
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    }, true);
  }

  async open() {
    this.previousFocus = document.activeElement;
    $('#settings-backdrop').classList.remove('hidden');
    $('#ai-settings').classList.remove('hidden');
    $('#ai-settings .overlay-close').focus({ preventScroll: true });
    this._status('正在读取设置……');
    try {
      const r = await fetch('/api/settings');
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      this.data = await r.json();
      this.current = this.data.provider;
      if (this.current !== 'ollama') this.lastCloud = this.current;
      $('#settings-temperature').value = this.data.temperature;
      $('#settings-max-tokens').value = this.data.maxTokens;
      this.savedSpeechRate = Number(this.data.speechRate) || 1.0;
      this._setSpeechRate(this.savedSpeechRate);
      this.savedGPU = this.data.gpuAllocation || this.savedGPU;
      this._setGPU(this.savedGPU); this.onGPUChanged?.(this.savedGPU);
      this.clearKey = false;
      this._render();
      if (this.current === 'ollama') await this.refreshOllama(true);
      else this._status(`当前使用：${this.data.providerCatalog[this.current]?.label || this.current}`);
    } catch (e) {
      this._status(`读取失败：${e.message}`, false);
    }
  }

  close() {
    this._stopPreview();
    $('#ai-settings').classList.add('hidden');
    $('#settings-backdrop').classList.add('hidden');
    this.previousFocus?.focus({ preventScroll: true });
  }

  _gpuDraft() { return { enabled: $('#settings-gpu-enabled').checked, ttsShare: Number($('#settings-gpu-share').value) }; }
  _setGPU(value) {
    const share = Math.max(20, Math.min(80, Number(value.ttsShare) || 45)), enabled = value.enabled !== false;
    $('#settings-gpu-enabled').checked = enabled;
    const slider = $('#settings-gpu-share'); slider.value = share; slider.disabled = !enabled;
    slider.style.setProperty('--range-fill', `${(share - 20) / 60 * 100}%`);
    slider.setAttribute('aria-valuetext', `语音预算 ${share}%，渲染余量 ${100 - share}%`);
    $('#settings-gpu-value').textContent = enabled ? `语音 ${share}% / 渲染余量 ${100 - share}%` : '分配已关闭';
    document.querySelectorAll('[data-gpu-share]').forEach(button => {
      const active = enabled && Number(button.dataset.gpuShare) === share;
      button.classList.toggle('active', active); button.setAttribute('aria-pressed', String(active));
    });
    const dirty = enabled !== this.savedGPU.enabled || share !== this.savedGPU.ttsShare;
    this._gpuStatus(dirty ? '点击保存，下一次语音生成生效。' : (enabled ? '已启用协同预算，下一次语音生成生效。' : '已关闭主动分配，语音生成可能影响画面流畅度。'));
  }
  _gpuStatus(message, good = null) {
    const element = $('#settings-gpu-status'); element.textContent = message;
    element.classList.toggle('good', good === true); element.classList.toggle('bad', good === false);
  }
  async loadGPU() {
    try {
      const response = await fetch('/api/gpu-settings'); const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || '无法读取');
      this.savedGPU = result.gpuAllocation; this._setGPU(this.savedGPU); this.onGPUChanged?.(this.savedGPU);
    } catch (error) { this._gpuStatus(`预算读取失败：${error.message}`, false); }
  }
  async saveGPU() {
    const button = $('#settings-gpu-save'); button.disabled = true; button.textContent = '保存中…';
    try {
      const response = await fetch('/api/gpu-settings', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(this._gpuDraft()),
      });
      const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || `HTTP ${response.status}`);
      this.savedGPU = result.gpuAllocation;
      if (this.data) this.data.gpuAllocation = this.savedGPU;
      this._setGPU(this.savedGPU); this.onGPUChanged?.(this.savedGPU);
      this._gpuStatus('显卡预算已保存。当前生成中的语音保持原预算，下一句采用新设置。', true);
    } catch (error) { this._gpuStatus(`保存失败：${error.message}`, false); }
    finally { button.disabled = false; button.textContent = '保存显卡分配'; }
  }

  _setSpeechRate(value) {
    this._stopPreview();
    const rate = Math.max(0.70, Math.min(1.30, Number(value) || 1.0));
    const slider = $('#settings-speech-rate');
    slider.value = rate.toFixed(2);
    slider.style.setProperty('--range-fill', `${((rate - 0.70) / 0.60) * 100}%`);
    slider.setAttribute('aria-valuetext', `${rate.toFixed(2)} 倍语速`);
    $('#settings-speech-rate-value').textContent = `${rate.toFixed(2)}×`;
    document.querySelectorAll('[data-speech-rate]').forEach((button) => {
      const active = Math.abs(Number(button.dataset.speechRate) - rate) < 0.01;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    const dirty = Math.abs(rate - this.savedSpeechRate) > 0.01;
    this._voiceStatus(dirty ? '试听满意后，点击“保存语速”应用。' : '下一次语音回复会使用保存的语速。');
  }

  async saveVoice() {
    const button = $('#settings-voice-save');
    button.disabled = true;
    button.textContent = '保存中…';
    try {
      const r = await fetch('/api/voice-settings', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ speechRate: Number($('#settings-speech-rate').value) }),
      });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || `HTTP ${r.status}`);
      this.savedSpeechRate = j.speechRate;
      if (this.data) this.data.speechRate = j.speechRate;
      this._setSpeechRate(j.speechRate);
      this._voiceStatus(`已保存 ${j.speechRate.toFixed(2)}× 语速，下一句生效。`, true);
    } catch (e) {
      this._voiceStatus(`保存失败：${e.message}`, false);
    } finally {
      button.disabled = false;
      button.textContent = '保存语速';
    }
  }

  _stopPreview() {
    this.previewToken++;
    // 停止试听只取消播放意图；后台推理无法由浏览器 abort 中断，等待响应后再释放渲染预算。
    this.previewController = null;
    this.previewLocal?.abort();
    this.previewLocal = null;
    this.previewAudio?.pause();
    this.previewAudio = null;
    if (this.previewUrl) URL.revokeObjectURL(this.previewUrl);
    this.previewUrl = null;
    $('#settings-voice-preview').textContent = '▷ 试听语速';
    $('#settings-voice-preview').classList.remove('previewing');
  }

  async previewVoice() {
    if (this.previewController || this.previewAudio || this.previewLocal) {
      this._stopPreview(); this._voiceStatus('试听已停止。'); return;
    }
    const token = ++this.previewToken;
    this.previewController = new AbortController();
    this.onPreviewStart?.();
    this.pendingPreviewSynthesis++;
    this._setPreviewBusy(true);
    let synthesizing = true;
    const endSynthesis = () => {
      if (!synthesizing) return;
      synthesizing = false;
      this.pendingPreviewSynthesis = Math.max(0, this.pendingPreviewSynthesis - 1);
      this._setPreviewBusy(this.pendingPreviewSynthesis > 0);
    };
    const button = $('#settings-voice-preview');
    const text = '雪停了。想和我一起，到庭院里走走吗？';
    const rate = Number($('#settings-speech-rate').value);
    button.textContent = '■ 准备试听…';
    button.classList.add('previewing');
    this._voiceStatus('正在准备试听。');
    try {
      const r = await fetch('/api/tts', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, emotion: '微笑', speechRate: rate }),
        signal: this.previewController.signal,
      });
      if (!r.ok) {
        const error = await r.json().catch(() => ({}));
        const message = String(error.error || '');
        throw new Error(/语音服务未连接|fetch failed/i.test(message)
          ? '语音服务尚未就绪，请稍候再试听。'
          : (message || '语音服务尚未就绪'));
      }
      const blob = await r.blob();
      if (token !== this.previewToken) return;
      this.previewController = null;
      this.previewUrl = URL.createObjectURL(blob);
      this.previewAudio = new Audio(this.previewUrl);
      this.previewAudio.onended = () => {
        this._stopPreview(); this._voiceStatus('试听结束，可调整或保存这个语速。');
      };
      this.previewAudio.onerror = () => {
        this._stopPreview(); this._voiceStatus('试听播放失败，请重新尝试。', false);
      };
      await this.previewAudio.play();
      if (token !== this.previewToken) return;
      button.textContent = '■ 停止试听';
      this._voiceStatus(`正在试听 ${Number($('#settings-speech-rate').value).toFixed(2)}× 语速。`);
    } catch {
      if (token !== this.previewToken) return;
      endSynthesis();
      this._stopPreview();
      const fallbackToken = this.previewToken;
      const controller = new AbortController();
      this.previewLocal = controller;
      button.textContent = '■ 停止试听';
      button.classList.add('previewing');
      const result = await speakLocalChinese(text, rate, {
        signal: controller.signal,
        onStart: () => this._voiceStatus(`正在用本机普通话音色试听 ${rate.toFixed(2)}× 语速。`),
      });
      if (fallbackToken !== this.previewToken) return;
      this._stopPreview();
      this._voiceStatus(result === 'played' ? '本机普通话试听结束。'
        : '暂时无法试听。请安装系统普通话音色，或启动 Bert-VITS2。', result === 'played');
    } finally {
      endSynthesis();
    }
  }

  _setPreviewBusy(busy) {
    if (this.previewBusy === busy) return;
    this.previewBusy = busy;
    this.onPreviewBusy?.(busy);
  }

  _voiceStatus(text, good = null) {
    const el = $('#settings-voice-status');
    el.textContent = text;
    el.classList.toggle('good', good === true);
    el.classList.toggle('bad', good === false);
  }

  _capture(id = this.current) {
    if (!this.data?.providers?.[id]) return;
    this.data.providers[id] = {
      baseUrl: $('#settings-base-url').value.trim(),
      model: $('#settings-model').value.trim(),
    };
  }

  _switch(id) {
    if (!this.data || !this.data.providers[id]) return;
    this._capture(this.current);
    this.current = id;
    if (id !== 'ollama') this.lastCloud = id;
    this.clearKey = false;
    $('#settings-api-key').value = '';
    this._render();
    if (id === 'ollama') this.refreshOllama(true);
  }

  _render() {
    const local = this.current === 'ollama';
    $('#settings-local').classList.toggle('active', local);
    $('#settings-cloud').classList.toggle('active', !local);
    $('#provider-row').classList.toggle('hidden', local);
    $('#settings-provider').value = local ? this.lastCloud : this.current;
    $('#settings-refresh-models').classList.toggle('hidden', !local);
    $('#settings-local-models').classList.toggle('hidden', !local);
    $('#settings-model-count').classList.toggle('hidden', !local);

    const cat = this.data.providerCatalog[this.current];
    const p = this.data.providers[this.current];
    $('#settings-base-url').value = p.baseUrl || cat.baseUrl || '';
    $('#settings-model').value = p.model || cat.model || '';

    const keyRow = $('#api-key-row');
    keyRow.classList.toggle('hidden', local);
    const keyInput = $('#settings-api-key');
    const saved = !!this.data.keySaved[this.current];
    keyInput.placeholder = saved ? '已保存；留空则保持不变' : (cat.needsKey ? '请粘贴 API Key' : '可选：接口需要时填写');

    const modelInput = $('#settings-model');
    if (local) {
      modelInput.removeAttribute('list');
      this._renderOllamaModels();
    } else {
      modelInput.setAttribute('list', 'settings-model-list');
      const list = $('#settings-model-list');
      list.replaceChildren(...(MODEL_HINTS[this.current] || []).map((name) => {
        const o = document.createElement('option'); o.value = name; return o;
      }));
      $('#settings-model-note').textContent = '可从建议中选择，也可以直接填写服务商提供的模型名称。';
    }
  }

  _modelMeta(model) {
    return [model.parameters, model.quantization, sizeText(model.size), model.family]
      .filter(Boolean).join(' · ');
  }

  _syncModelSelection() {
    const selected = $('#settings-model').value.trim();
    for (const card of document.querySelectorAll('#settings-model-cards .settings-model-card')) {
      const on = card.dataset.model === selected;
      card.classList.toggle('selected', on);
      card.setAttribute('aria-selected', String(on));
    }
  }

  _renderOllamaModels() {
    if (this.current !== 'ollama') return;
    const query = $('#settings-model-search').value.trim().toLocaleLowerCase();
    const models = [...this.ollamaModels].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    const visible = models.filter((model) => {
      const haystack = `${model.name} ${this._modelMeta(model)}`.toLocaleLowerCase();
      return !query || haystack.includes(query);
    });
    const count = $('#settings-model-count');
    count.textContent = query ? `${visible.length} / ${models.length} 个` : `${models.length} 个`;

    const cards = visible.map((model) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'settings-model-card';
      button.dataset.model = model.name;
      button.setAttribute('role', 'option');

      const name = document.createElement('span');
      name.className = 'settings-model-name';
      name.textContent = model.name;
      name.title = model.name;
      const meta = document.createElement('span');
      meta.className = 'settings-model-meta';
      meta.textContent = this._modelMeta(model) || '本地 Ollama 模型';
      const check = document.createElement('span');
      check.className = 'settings-model-check';
      check.textContent = '✓';
      button.append(name, meta, check);
      button.onclick = () => {
        $('#settings-model').value = model.name;
        this._syncModelSelection();
        this._status(`已选择本地模型：${model.name}`, true);
      };
      return button;
    });

    if (!cards.length) {
      const empty = document.createElement('div');
      empty.className = 'settings-model-empty';
      empty.textContent = models.length ? `没有匹配“${$('#settings-model-search').value.trim()}”的模型` : '尚未发现本地模型，请确认 Ollama 已启动';
      cards.push(empty);
    }
    $('#settings-model-cards').replaceChildren(...cards);
    this._syncModelSelection();

    const selected = $('#settings-model').value.trim();
    const installed = models.some((model) => model.name === selected);
    $('#settings-model-note').textContent = models.length
      ? `已完整读取 ${models.length} 个本地模型。${installed ? '当前模型已选中。' : '点击列表中的模型进行选择。'}`
      : 'Ollama 启动后会在这里显示电脑中的全部模型。';
  }

  async refreshOllama(silent = false) {
    if (this.current !== 'ollama') return;
    const baseUrl = $('#settings-base-url').value.trim();
    if (!silent) this._status('正在扫描本机 Ollama……');
    const refresh = $('#settings-refresh-models');
    refresh.disabled = true;
    refresh.textContent = '扫描中…';
    $('#settings-model-count').textContent = '扫描中';
    try {
      const r = await fetch(`/api/models?provider=ollama&baseUrl=${encodeURIComponent(baseUrl)}`);
      const j = await r.json();
      if (!j.ok) throw new Error(j.error || '没有连接到 Ollama');
      this.ollamaModels = Array.isArray(j.models) ? j.models : [];
      const list = $('#settings-model-list');
      list.replaceChildren(...this.ollamaModels.map((m) => {
        const o = document.createElement('option');
        o.value = m.name;
        o.label = this._modelMeta(m);
        return o;
      }));
      if (this.ollamaModels.length && !$('#settings-model').value.trim()) {
        $('#settings-model').value = this.ollamaModels[0].name;
      }
      this._renderOllamaModels();
      this._status(this.ollamaModels.length ? `已找到并显示全部 ${this.ollamaModels.length} 个本地模型。` : 'Ollama 已连接，但还没有安装模型。');
    } catch (e) {
      this.ollamaModels = [];
      this._renderOllamaModels();
      this._status(`没有连接到 Ollama：${e.message}`, false);
    } finally {
      refresh.disabled = false;
      refresh.textContent = '扫描本地模型';
    }
  }

  async save(test) {
    if (!this.data) return;
    this._capture();
    const p = this.data.providers[this.current];
    const body = {
      provider: this.current,
      baseUrl: p.baseUrl,
      model: p.model,
      apiKey: $('#settings-api-key').value.trim(),
      clearApiKey: this.clearKey,
      temperature: Number($('#settings-temperature').value),
      maxTokens: Number($('#settings-max-tokens').value),
      speechRate: Number($('#settings-speech-rate').value),
      gpuAllocation: this._gpuDraft(),
    };
    this._status(test ? '正在保存并测试连接……' : '正在保存……');
    try {
      const r = await fetch('/api/settings', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      });
      const j = await r.json();
      if (!r.ok || !j.ok) throw new Error(j.error || `HTTP ${r.status}`);
      if (body.apiKey) this.data.keySaved[this.current] = true;
      if (this.clearKey) this.data.keySaved[this.current] = false;
      this.data.provider = this.current;
      this.savedSpeechRate = body.speechRate;
      this.data.speechRate = body.speechRate;
      this._setSpeechRate(body.speechRate);
      this.savedGPU = body.gpuAllocation; this.data.gpuAllocation = body.gpuAllocation;
      this._setGPU(this.savedGPU); this.onGPUChanged?.(this.savedGPU);
      this.clearKey = false;
      $('#settings-api-key').value = '';
      this._render();
      if (test) {
        const sr = await fetch('/api/status');
        const st = await sr.json();
        if (!st.ok) throw new Error(st.error || `没有找到模型 ${st.model}`);
        this._status(`连接成功：${st.providerLabel || st.provider} · ${st.model}`, true);
      } else {
        this._status('设置已保存，下一次回复立即使用。', true);
      }
      this.onSaved?.();
    } catch (e) {
      this._status(`连接失败：${e.message}`, false);
    }
  }

  _status(text, good = null) {
    const el = $('#settings-status');
    el.textContent = text;
    el.classList.toggle('good', good === true);
    el.classList.toggle('bad', good === false);
  }
}
