// galgame 引擎：剧情模式（打字机/选项/好感/存档/履历） + AI 相伴模式（自由对话/场景切换）
import { STORY, START, FREE_TALK } from './story.js';
import { AyakaAI, EMO } from './ai.js';
import { Voice } from './voice.js';
import { AISettingsUI } from './settings.js';
import { MemoryUI } from './memory.js';

const $ = (s) => document.querySelector(s);
const SAVE_KEY = (i) => `ayaka_glg_save_${i}`;
const CFG_KEY = 'ayaka_glg_cfg';

export class Engine {
  /**
   * stage 接口: { setMood, setScene, getScene, scenes, camTo, actor, fx, audio }
   */
  constructor(stage) {
    this.stage = stage;
    this.mode = 'title'; // title | story | ai | end
    this.node = START;
    this.idx = 0;
    this.favor = 0;
    this.name = '旅行者';
    this.typing = false;
    this.auto = false;
    this.backlog = [];
    this._typeTimer = null;
    this._autoTimer = null;
    this._patCount = 0;
    this._freePat = [];
    this.ai = new AyakaAI({ onMemory: state => this._memoryStatus(state) });
    this.voice = new Voice();
    this.aiOk = null;
    this.aiBusy = false;
    this.aiLoading = false;
    this._lastEmotion = null;
    const cfg = this._cfg();
    if (cfg.lastName) this.name = cfg.lastName;
    this._bindUI();
    this.memory = new MemoryUI({ ai: this.ai, isBusy: () => this.aiBusy || this.aiLoading,
      onNew: () => this._switchMemory(() => this.ai.newConversation({ name: this.name, scene: this.stage.getScene() })),
      onResume: id => this._switchMemory(() => this.ai.resumeSession(id)),
    });
    this.settings = new AISettingsUI({
      onSaved: () => this.refreshAI(true),
      onPreviewStart: () => {
        this.voice.stop();
        clearTimeout(this._restTimer);
        this.stage.actor.clearVoice();
        this.stage.actor.speak(false);
        this.stage.actor.setInteractionState('idle');
      },
      onPreviewBusy: () => this._syncTTSBudget(),
      onGPUChanged: value => this.stage.setGPUAllocation?.(value),
    });
    // 状态提示、窄窗口换行都会改变输入区高度，让对话框始终位于其上方。
    this._dockObserver = new ResizeObserver(([entry]) => {
      if (!entry.contentRect.height) return;
      $('#game-ui').style.setProperty('--ai-dock-height', `${Math.ceil(entry.target.getBoundingClientRect().height)}px`);
    });
    this._dockObserver.observe($('#ai-bar'));
  }

  _cfg() { try { return JSON.parse(localStorage.getItem(CFG_KEY)) || {}; } catch { return {}; } }
  _saveCfg(patch) { localStorage.setItem(CFG_KEY, JSON.stringify({ ...this._cfg(), ...patch })); }

  // ================= UI 绑定 =================
  _bindUI() {
    $('#btn-ai').onclick = () => { this.stage.audio.unlock(); this.voice.unlock(); this._askName(() => this.startAI()); };
    $('#btn-start').onclick = () => { this.stage.audio.unlock(); this._askName(() => this.startStory(), true); };
    $('#btn-continue').onclick = () => { this.stage.audio.unlock(); this.loadSlot(0); };
    $('#btn-load-title').onclick = () => { this.stage.audio.unlock(); this.openSaveload('load'); };
    $('#btn-about').onclick = () => $('#about').classList.remove('hidden');
    $('#name-ok').onclick = () => {
      const v = $('#name-input').value.trim() || '旅行者';
      this.name = v;
      this._saveCfg({ lastName: v });
      $('#name-modal').classList.add('hidden');
      const next = this._nameNext;
      this._nameNext = null;
      if (next) next();
    };
    $('#name-input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.stopPropagation(); $('#name-ok').click(); }
    });
    document.querySelectorAll('.overlay-close').forEach((b) => {
      b.onclick = (e) => e.target.closest('.overlay').classList.add('hidden');
    });
    $('#topbar').onclick = (e) => {
      const act = e.target.dataset.act;
      if (!act) return;
      e.stopPropagation();
      if (act === 'save') this.openSaveload('save');
      if (act === 'load') this.openSaveload('load');
      if (act === 'log') this.openBacklog();
      if (act === 'auto') this.toggleAuto(e.target);
      if (act === 'mute') this.toggleMute(e.target);
      if (act === 'title') this.toTitle();
    };
    $('#end-back').onclick = () => this.toTitle();

    // —— AI 相伴模式控件 ——
    $('#ai-send').onclick = (e) => { e.stopPropagation(); this.aiSend(); };
    $('#ai-input').addEventListener('keydown', (e) => {
      e.stopPropagation();
      if (e.key === 'Enter') { e.preventDefault(); this.aiSend(); }
    });
    $('#ai-input').addEventListener('click', (e) => e.stopPropagation());
    $('#scene-chips').onclick = (e) => {
      e.stopPropagation();
      const sc = e.target.dataset.scene;
      if (sc) this.aiScene(sc);
      if (e.target.id === 'ai-dance') this.aiDance();
      if (e.target.id === 'ai-clear') this.aiClear();
      if (e.target.id === 'ai-history') this.memory.open();
      if (e.target.id === 'ai-voice') this.toggleVoice(e.target);
      if (e.target.id === 'ai-camera') this.toggleFaceTracking(e.target);
      if (e.target.id === 'ai-hologram') this.toggleHolographicView(e.target);
      if (e.target.id === 'ai-inspect') this.toggleInspectionView(e.target);
      if (e.target.id === 'ai-exit') this.toTitle();
    };
    $('#ai-status').onclick = () => { this.refreshAI(true); this.refreshTTS(true); };
    $('#ai-memory-status').onclick = () => this.retryMemory();

    // 点击推进（仅剧情模式）
    document.body.addEventListener('click', (e) => {
      if (this.mode !== 'story') return;
      if (e.target.closest('#topbar,#choices,.overlay,.modal,#end-card,#ai-bar')) return;
      this.advance();
    });
    window.addEventListener('keydown', (e) => {
      if (document.querySelector('.overlay:not(.hidden),.modal:not(.hidden)')) return;
      if (e.code === 'Space' || e.code === 'Enter') {
        if (this.mode === 'story' && !e.repeat && !e.target.closest('input')) {
          e.preventDefault();
          this.advance();
        }
      }
    });
    this._refreshContinue();
  }

  _refreshContinue() {
    const has = !!localStorage.getItem(SAVE_KEY(0));
    $('#btn-continue').classList.toggle('disabled', !has);
  }

  _askName(next, force = false) {
    this._nameNext = next;
    if (!force && this._cfg().lastName) { next(); this._nameNext = null; return; }
    $('#name-input').value = this.name === '旅行者' ? '' : this.name;
    $('#name-modal').classList.remove('hidden');
    $('#name-input').focus();
  }

  // ================= 通用演出 =================
  _showLine(sp, text, { instant = false, action = false, record = true } = {}) {
    text = this._sub(text);
    const isAyaka = sp === '绫华';
    const spName = sp === '我' ? this.name : (sp === '旁白' ? '' : sp);
    const el = $('#speaker');
    el.textContent = isAyaka ? '神里绫华' : spName;
    el.style.visibility = spName || isAyaka ? 'visible' : 'hidden';
    el.classList.toggle('ayaka', isAyaka);
    $('#dialog').classList.remove('hidden');
    $('#text').classList.toggle('action', action);
    $('#next-hint').style.visibility = 'hidden';
    if (record) {
      this.backlog.push({ sp: isAyaka ? '神里绫华' : spName, text });
      if (this.backlog.length > 150) this.backlog.shift();
    }
    this._stopType();
    this._curLine = text;
    const box = $('#text');
    if (instant) { box.textContent = text; this.typing = false; return; }
    box.textContent = '';
    let i = 0;
    this.typing = true;
    if (isAyaka) this.stage.actor.speak(true);
    const tick = () => {
      i++;
      box.textContent = text.slice(0, i);
      if (i % 3 === 0) this.stage.audio.blip();
      if (i >= text.length) { this._finishLine(); return; }
      this._typeTimer = setTimeout(tick, 38);
    };
    this._typeTimer = setTimeout(tick, 38);
  }

  _finishLine() {
    this._stopType();
    $('#text').textContent = this._curLine || '';
    this.typing = false;
    this.stage.actor.speak(false);
    $('#next-hint').style.visibility = this.mode === 'story' ? 'visible' : 'hidden';
    if (this.auto && this.mode === 'story') {
      this._autoTimer = setTimeout(() => this.advance(), 1000 + (this._curLine || '').length * 45);
    }
  }

  _stopType() { if (this._typeTimer) { clearTimeout(this._typeTimer); this._typeTimer = null; } }
  _stopAuto() { if (this._autoTimer) { clearTimeout(this._autoTimer); this._autoTimer = null; } }
  _sub(t) { return t.replaceAll('{name}', this.name); }

  _toast(msg, good = true) {
    const t = document.createElement('div');
    t.className = 'toast' + (good ? '' : ' bad');
    t.textContent = msg;
    $('#toasts').appendChild(t);
    setTimeout(() => t.remove(), 2400);
  }

  // ================= AI 相伴模式 =================
  async startAI() {
    this.mode = 'ai';
    const token = this._memoryLoadToken = (this._memoryLoadToken || 0) + 1;
    this.aiLoading = true; this.memoryReady = false; this._lockAIInput();
    this._patCount = 0;
    $('#title').classList.add('hidden');
    $('#game-ui').classList.remove('hidden');
    $('#game-ui').classList.add('ai');
    $('#choices').classList.add('hidden');
    $('#ai-bar').classList.remove('hidden');
    $('#favor-chip').innerHTML = '❤ 好感 <b>MAX</b>';
    $('#favor-chip').classList.remove('hidden');
    const scene = this._cfg().lastScene || 'yuki';
    this.stage.setScene(scene);
    this._markScene(scene);
    this.stage.camTo('bust');
    this.stage.actor.setPose('stand');
    this.stage.actor.setExpression('smile');
    this.stage.actor.setInteractionState('listening');
    this.voice.unlock();
    this.refreshAI();
    this.refreshTTS();
    this._showLine('绫华', '正在找回与你的回忆…', { instant: true, record: false });
    try {
      await this.ai.init({ name: this.name, scene });
      if (this.mode !== 'ai' || token !== this._memoryLoadToken) return;
      this.memoryReady = true; this._restoreMemory();
    } catch (error) {
      if (this.mode === 'ai' && token === this._memoryLoadToken) {
        this._showLine('绫华', '记忆暂时没有读到。请点击下方记忆提示重试，原有记录不会被覆盖。', { instant: true, record: false });
      }
    } finally {
      if (token === this._memoryLoadToken) { this.aiLoading = false; this._lockAIInput(); }
    }
  }

  _memoryStatus({ state, message }) {
    const element = $('#ai-memory-status'); if (!element) return;
    element.textContent = `${state === 'error' ? '⚠' : state === 'saving' || state === 'loading' ? '◌' : '✓'} ${message}`;
    element.dataset.state = state;
    element.title = state === 'error' ? '点击重试加载或保存' : '记忆自动保存在 AYAKA/.private/chat-memory.json；点击可再次保存';
  }
  _lockAIInput() {
    $('#ai-input').disabled = this.aiLoading || !this.memoryReady;
    $('#ai-send').disabled = this.aiLoading || !this.memoryReady || this.aiBusy;
    $('#ai-clear').disabled = this.aiLoading || this.aiBusy;
  }
  _restoreMemory() {
    const session = this.ai.data?.active;
    if (session?.name) { this.name = session.name; this._saveCfg({ lastName: this.name }); }
    if (session?.scene && this.stage.scenes[session.scene]) {
      this.stage.setScene(session.scene); this._markScene(session.scene); this._saveCfg({ lastScene: session.scene });
    }
    this.backlog = this.ai.history.map(message => ({ sp: message.role === 'assistant' ? '神里绫华' : this.name, text: message.content }));
    const last = this.ai.history.at(-1);
    if (last) {
      this.stage.actor.setExpression((EMO[last.emotion] || EMO['微笑']).rest || 'calm');
      this.stage.actor.setPose('stand'); this.stage.actor.setInteractionState('listening');
      this._showLine('绫华', last.content, { instant: true, record: false });
    } else {
      this._say('绫华', '欢迎回来，{name}。……嗯？想绫华了？呵呵，正好——绫华也一直在等你哦。', '微笑');
    }
  }
  async retryMemory() {
    if (this.aiLoading || this.aiBusy) return;
    this.aiLoading = true; this._lockAIInput();
    try {
      if (this.memoryReady) await this.ai.flushPending();
      else { await this.ai.init({ name: this.name, scene: this.stage.getScene() }); this.memoryReady = true; this._restoreMemory(); }
    } catch (error) { this._toast(error.message, false); }
    finally { this.aiLoading = false; this._lockAIInput(); }
  }
  async _switchMemory(action) {
    this.aiLoading = true; this._lockAIInput();
    this.voice.stop(); this._streamAbort(); this._stopType(); clearTimeout(this._restTimer);
    this.stage.actor.clearVoice();
    try { await action(); this.memoryReady = true; if (this.mode === 'ai') this._restoreMemory(); }
    finally { this.aiLoading = false; this._lockAIInput(); }
  }
  _syncTTSBudget() { this.stage.setTTSBusy?.(this.voice.pendingSynthesis > 0 || !!this.settings?.previewBusy); }

  // 显示并（若开启）用绫华音色朗读一句本地台词；同时设置说话/余韵双阶段表情
  _say(sp, text, emotion) {
    this._showLine(sp, text);
    if (sp === '绫华') {
      const em = EMO[emotion] || EMO['微笑'];
      this.stage.actor.setExpression(em.expr);
      this._restExpr = em.rest || 'calm';
      this._speakVoice(this._sub(text), emotion || this._lastEmotion);
    }
  }

  // 朗读文本；说完(语音结束/估算时长到)后，表情从"说话表情"过渡到"余韵表情"，更自然
  _speakVoice(text, emotion) {
    const a = this.stage.actor;
    const rest = this._restExpr || 'calm';
    const softRest = ['微笑', '温柔', '害羞', '脸红', '撒娇', '感动', '眨眼'].includes(emotion);
    const toRest = () => {
      if (this.mode !== 'ai') return;
      a.setExpression(rest);
      a.setPose(softRest ? 'softTilt' : 'stand');
      a.setInteractionState('settling');
    };
    clearTimeout(this._restTimer);
    if (!this.voice.enabled) {
      a.setInteractionState('speaking');
      // 无语音：按文本长度估算"说完"的时间，再切到余韵表情
      this._restTimer = setTimeout(toRest, 900 + text.length * 140);
      return;
    }
    a.setInteractionState('thinking');
    this.voice.speak(text, emotion, {
      onSynthesisStart: () => this._syncTTSBudget(),
      onSynthesisEnd: () => this._syncTTSBudget(),
      onStart: (_duration, source) => {
        a.setInteractionState('speaking');
        if (source === 'system') a.speak(true);
      },
      onLevel: (lv, shape) => a.setVoiceLevel(lv, shape),
      // 说完不立刻切表情，隔一小段随机时间自然地"松弛"下来，别太规律
      onEnd: () => { a.clearVoice(); a.speak(false); clearTimeout(this._restTimer); this._restTimer = setTimeout(toRest, 350 + Math.random() * 400); },
      onError: () => { a.clearVoice(); toRest(); this.refreshTTS(); },
    });
  }

  toggleVoice(btn) {
    const on = !this.voice.enabled;
    this.voice.setEnabled(on);
    if (btn) { btn.classList.toggle('off', !on); btn.textContent = on ? '🔊 语音' : '🔇 语音'; }
    if (!on) { this.stage.actor.clearVoice(); this.stage.actor.speak(false); }
    else { this.voice.unlock(); this.refreshTTS(); }
  }

  async toggleFaceTracking(btn) {
    if (this.mode !== 'ai') return;
    if (btn) btn.disabled = true;
    try {
      const active = await this.stage.toggleFaceTracking();
      this._toast(active
        ? '📷 物理视角追踪已开启：移动头部即可像隔窗观察模型'
        : '摄像头视角追踪已关闭');
    } catch (error) {
      this._toast(error?.message || '摄像头视角追踪启动失败', false);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async toggleHolographicView(btn) {
    if (this.mode !== 'ai') return;
    const turningOn = !this.stage.isHolographicView();
    if (btn) {
      btn.disabled = true;
      btn.classList.add('busy');
    }
    try {
      // 全息视差依赖人脸位置；首次开启时仍由用户按钮手势明确请求摄像头授权。
      if (turningOn && !this.stage.isFaceTracking()) await this.stage.startFaceTracking();
      const active = this.stage.setHolographicView(turningOn);
      this._toast(active
        ? '◈ 全息增强已开启：角色保持居中，靠近放大、远离缩小'
        : '全息视差已关闭，保留普通视角追踪');
    } catch (error) {
      this.stage.setHolographicView(false);
      this._toast(error?.message || '全息视差启动失败', false);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.classList.remove('busy');
      }
    }
  }

  toggleInspectionView() {
    if (this.mode !== 'ai') return;
    const active = this.stage.setInspectionView(!this.stage.isInspectionView());
    this._toast(active
      ? '↻ 360°观察：拖动旋转，上下拖动看俯仰，滚轮缩放'
      : '360°观察已关闭，镜头已回到相伴视角');
  }

  async refreshTTS(manual = false) {
    const btn = $('#ai-voice');
    const bar = $('#tts-status');
    if (btn) { btn.classList.toggle('off', !this.voice.enabled); btn.textContent = this.voice.enabled ? '🔊 语音' : '🔇 语音'; }
    if (!bar || !this.voice.enabled) { bar?.classList.add('hidden'); return; }
    const st = await this.voice.status();
    if (!this.voice.enabled) return;
    if (st.ok) {
      bar.classList.add('hidden');
      if (manual) this._toast('❄ 语音已就绪');
    } else {
      bar.textContent = st.localVoice
        ? '🎤 使用本机普通话音色。配置 Bert-VITS2 后会优先使用自备音色。'
        : '暂用文字。安装系统普通话语音或启动 Bert-VITS2 后可朗读。';
      bar.classList.remove('hidden');
    }
  }

  async refreshAI(manual = false) {
    const st = await this.ai.status();
    this.aiOk = !!st.ok;
    const bar = $('#ai-status');
    if (st.ok) {
      bar.classList.add('hidden');
      if (manual) this._toast(`❄ AI 已连接：${st.model}`);
      if (st.provider === 'ollama' && st.installed && st.modelFound === false) {
        bar.textContent = `⚠ Ollama 已连接，但没找到模型「${st.model}」。已安装：${st.installed.join('、') || '无'}。请改 ai-config.json`;
        bar.classList.remove('hidden');
        this.aiOk = false;
      }
    } else {
      bar.textContent = `⚠ AI 未连接（${st.model} @ ${st.baseUrl}）。若用本机 Ollama 请先启动它；或编辑 ayaka-galgame/ai-config.json。点此重试`;
      bar.classList.remove('hidden');
    }
  }

  _sceneDesc() {
    const s = this.stage.scenes[this.stage.getScene()];
    return s ? s.desc : '神里家的庭院';
  }

  aiSend(presetText = null, { showMine = true, action = false } = {}) {
    if (this.mode !== 'ai' || this.aiBusy || this.aiLoading || !this.memoryReady) return;
    const input = $('#ai-input');
    const text = presetText ?? input.value.trim();
    if (!text) return;
    if (!presetText) input.value = '';
    this.voice.stop();
    this.stage.actor.clearVoice();
    this.stage.actor.speak(false);
    clearTimeout(this._restTimer);
    this.stage.actor.setExpression('calm');
    this.stage.actor.setPose('stand');
    this.stage.actor.setInteractionState('thinking');
    this._lastEmotion = null;
    this._restExpr = 'calm';
    this.aiBusy = true;
    this._lockAIInput();
    $('#ai-send').classList.add('busy');
    if (showMine) this._showLine('我', text, { instant: true, action });

    // 流式打字机
    let started = false;
    const startStream = () => {
      if (started) return;
      started = true;
      this._streamStart();
    };
    const t0 = setTimeout(() => { // 等第一个字超过 600ms 就先显示思考中
      if (!started && this.aiBusy) {
        $('#speaker').textContent = '神里绫华';
        $('#speaker').style.visibility = 'visible';
        $('#speaker').classList.add('ayaka');
        $('#text').classList.remove('action');
        $('#text').textContent = '……';
      }
    }, 600);

    this.ai.chat(text, { name: this.name, sceneDesc: this._sceneDesc(), scene: this.stage.getScene() }, {
      onEmotion: (word) => {
        this._lastEmotion = word || null;
        const e = EMO[word] || EMO['微笑'];
        this._restExpr = e.rest || 'calm';   // 说完后要过渡到的余韵表情
        this.stage.actor.setExpression(e.expr);
        // 只在情绪明确带姿势时才轻调姿势，其余保持——身体的生动交给说话手势，避免每句乱切
        if (e.pose) this.stage.actor.setPose(e.pose);
        // 会话镜头保持稳定，不再每句在特写/半身之间跳来跳去(那才显刻意)
      },
      onText: (full) => { startStream(); this._streamSet(full); },
      onDone: (final) => {
        clearTimeout(t0);
        startStream();
        this._streamEnd(final);
        this.aiBusy = false;
        this._lockAIInput();
        $('#ai-send').classList.remove('busy');
        input.focus();
        this._speakVoice(final, this._lastEmotion); // 用绫华音色朗读
      },
      onError: (err) => {
        clearTimeout(t0);
        console.error('AI error:', err);
        this._streamAbort();
        this.aiBusy = false;
        this._lockAIInput();
        $('#ai-send').classList.remove('busy');
        this.stage.actor.setExpression('shy');
        this.stage.actor.setInteractionState('settling');
        this._showLine('绫华', '唔……绫华好像走神了，方才的话没有听清。（AI 连接失败，请看下方提示）');
        this.refreshAI();
      },
    });
  }

  // 流式打字机：目标文本不断增长，显示追着跑
  _streamStart() {
    this._stopType();
    this._sTarget = '';
    this._sDone = false;
    const el = $('#speaker');
    el.textContent = '神里绫华';
    el.style.visibility = 'visible';
    el.classList.add('ayaka');
    $('#text').classList.remove('action');
    $('#text').textContent = '';
    $('#dialog').classList.remove('hidden');
    $('#next-hint').style.visibility = 'hidden';
    this.typing = true;
    this.stage.actor.setInteractionState(this.voice.enabled ? 'thinking' : 'speaking');
    this.stage.actor.speak(!this.voice.enabled);
    let n = 0;
    this._sTimer = setInterval(() => {
      const box = $('#text');
      const cur = box.textContent;
      if (!this._sTarget.startsWith(cur)) {
        box.textContent = this._sTarget; // 流内容被修正过，直接同步
      } else if (cur.length < this._sTarget.length) {
        box.textContent = this._sTarget.slice(0, cur.length + 1);
        if (++n % 3 === 0) this.stage.audio.blip();
      } else if (this._sDone) {
        this._streamFinish();
      }
    }, 34);
  }
  _streamSet(t) { this._sTarget = t; }
  _streamEnd(final) {
    this._sTarget = final;
    this._sDone = true;
    this.backlog.push({ sp: '神里绫华', text: final });
    if (this.backlog.length > 150) this.backlog.shift();
  }
  _streamFinish() {
    if (this._sTimer) { clearInterval(this._sTimer); this._sTimer = null; }
    this.typing = false;
    this.stage.actor.speak(false);
    if (!this.voice.enabled) this.stage.actor.setInteractionState('settling');
  }
  _streamAbort() {
    if (this._sTimer) { clearInterval(this._sTimer); this._sTimer = null; }
    this.typing = false;
    this.stage.actor.speak(false);
    this.stage.actor.setInteractionState('settling');
  }

  aiScene(id) {
    if (!this.stage.scenes[id]) return;
    this.stage.setScene(id);
    this._saveCfg({ lastScene: id });
    this._markScene(id);
    const label = this.stage.scenes[id].label;
    if (this.aiOk && !this.aiBusy) {
      this.aiSend(`*带着绫华来到了${label}*`, { showMine: true, action: true });
    } else {
      this._toast(`❄ 已切换到「${label}」`);
    }
  }

  _markScene(id) {
    document.querySelectorAll('#scene-chips button[data-scene]').forEach((b) => {
      b.classList.toggle('on', b.dataset.scene === id);
    });
  }

  aiDance() {
    if (this.mode !== 'ai') return;
    this.stage.fx('dance');
    this.stage.camTo('orbit');
    clearTimeout(this._danceTimer);
    this._danceTimer = setTimeout(() => {
      this.stage.fx('danceStop');
      this.stage.camTo('bust');
    }, 14000);
    if (this.aiOk && !this.aiBusy) {
      this.aiSend('*牵起绫华的手，邀她在这里共舞一曲*', { showMine: true, action: true });
    }
  }

  aiPat() {
    if (this.mode !== 'ai') return;
    this._patCount++;
    this.stage.actor.pat();
    if (this.aiOk && !this.aiBusy) {
      const acts = ['*轻轻摸了摸绫华的头*', '*揉了揉绫华的头发*', '*又摸了摸绫华的头*'];
      this.aiSend(acts[Math.min(this._patCount - 1, 2)], { showMine: true, action: true });
    } else if (!this.aiBusy) {
      // AI 不可用时的本地反应
      const item = this._patCount === 1
        ? FREE_TALK.patFirst
        : (this._patCount <= 5
          ? this._pick(FREE_TALK.pat, this._freePat)
          : FREE_TALK.patMany[this._patCount % FREE_TALK.patMany.length]);
      this.stage.actor.setExpression(item.expr || 'shy');
      if (item.pose) this.stage.actor.setPose(item.pose);
      this._say('绫华', item.text);
    }
  }

  aiClear() {
    this.memory.open({ newConversation: true });
  }

  _pick(pool, bag) {
    if (bag.length === 0) bag.push(...pool.map((_, i) => i).sort(() => Math.random() - 0.5));
    return pool[bag.pop()];
  }

  // ================= 剧情模式 =================
  startStory() {
    this.stage.stopFaceTracking?.();
    this.mode = 'story';
    this.stage.actor.setInteractionState('idle');
    this.favor = 0;
    this.backlog = [];
    $('#title').classList.add('hidden');
    $('#game-ui').classList.remove('hidden');
    $('#game-ui').classList.remove('ai');
    $('#ai-bar').classList.add('hidden');
    this.stage.setScene('yuki');
    this._updateFavor();
    this.enterNode(START);
  }

  toTitle() {
    if (this.mode === 'story') this.saveSlot(0, true);
    this.mode = 'title';
    this._memoryLoadToken = (this._memoryLoadToken || 0) + 1;
    this.ai.cancel(); this.aiLoading = false;
    this.ai.flushPending().catch(() => {});
    this.memory.close();
    this._stopType(); this._stopAuto(); this._streamAbort();
    this.voice.stop();
    this.stage.stopFaceTracking?.();
    this.stage.actor.clearVoice();
    this.aiBusy = false;
    $('#ai-send').classList.remove('busy');
    this.stage.fx('danceStop'); this.stage.fx('fireworksStop');
    this.stage.actor.setExpression('smile');
    this.stage.actor.setPose('stand');
    this.stage.actor.setInteractionState('idle');
    this.stage.setScene('yuki');
    this.stage.camTo('title');
    $('#game-ui').classList.add('hidden');
    $('#game-ui').classList.remove('ai');
    $('#ai-bar').classList.add('hidden');
    $('#end-card').classList.add('hidden');
    $('#dialog').classList.add('hidden');
    $('#choices').classList.add('hidden');
    $('#title').classList.remove('hidden');
    this._refreshContinue();
  }

  enterNode(id, startIdx = 0, replay = false) {
    if (!STORY[id]) { console.error('未知节点:', id); return; }
    this.node = id;
    this.idx = startIdx;
    if (!replay && startIdx === 0 && this.mode === 'story') this.saveSlot(0, true);
    this.step();
  }

  step() {
    const steps = STORY[this.node];
    if (this.idx >= steps.length) return;
    const s = steps[this.idx];
    if (s.goto) { this.enterNode(s.goto); return; }
    if (s.branch) {
      const ok = this.favor >= (s.branch.favorGte ?? 0);
      this.enterNode(ok ? s.branch.goto : s.branch.else);
      return;
    }
    if (s.end) { this._applyStage(s); this.showEnd(s.end); return; }
    if (s.choice) { this._showChoices(s.choice); return; }
    this._applyStage(s);
    if (s.favor) this.addFavor(s.favor);
    if (s.text !== undefined) {
      this._showLine(s.sp, s.text);
      if (s.expr) this.stage.actor.setExpression(s.expr);
    } else {
      this.idx++;
      this.step();
    }
  }

  _applyStage(s) {
    const st = this.stage;
    if (s.mood) st.setMood(s.mood);
    if (s.cam) st.camTo(s.cam);
    if (s.pose) st.actor.setPose(s.pose);
    if (s.expr) st.actor.setExpression(s.expr);
    if (s.fx) st.fx(s.fx);
  }

  advance() {
    if (this.mode !== 'story') return;
    if (!$('#choices').classList.contains('hidden')) return;
    this._stopAuto();
    if (this.typing) { this._finishLine(); return; }
    this.idx++;
    this.step();
  }

  _showChoices(list) {
    const wrap = $('#choices');
    wrap.innerHTML = '';
    $('#next-hint').style.visibility = 'hidden';
    for (const c of list) {
      const b = document.createElement('button');
      b.textContent = this._sub(c.t);
      b.onclick = (e) => {
        e.stopPropagation();
        wrap.classList.add('hidden');
        if (c.fav) this.addFavor(c.fav);
        this.backlog.push({ sp: '▶ 选择', text: this._sub(c.t) });
        this.enterNode(c.goto);
      };
      wrap.appendChild(b);
    }
    wrap.classList.remove('hidden');
  }

  addFavor(n) {
    this.favor += n;
    this._updateFavor();
    this._toast(n > 0 ? `❄ 好感 +${n}` : `💧 好感 ${n}`, n > 0);
    if (n > 0) this.stage.audio.ding();
  }

  _updateFavor() {
    $('#favor-chip').classList.remove('hidden');
    $('#favor-chip').innerHTML = `❄ <span id="favor-num">${this.favor}</span>`;
  }

  showEnd(end) {
    this.mode = 'end';
    this._stopAuto();
    $('#dialog').classList.add('hidden');
    localStorage.removeItem(SAVE_KEY(0));
    if (end.kind === 'true') this.stage.fx('snowburst');
    $('#end-title').textContent = end.title;
    $('#end-sub').textContent = end.sub;
    $('#end-card').classList.remove('hidden');
  }

  // ================= 存读档 =================
  saveSlot(i, silent = false) {
    const data = {
      v: 1, node: this.node, idx: this.idx, favor: this.favor, name: this.name,
      ts: Date.now(), line: (this._curLine || '').slice(0, 24),
    };
    localStorage.setItem(SAVE_KEY(i), JSON.stringify(data));
    if (!silent) { this._toast('❄ 已存档'); this.openSaveload('save'); }
    this._refreshContinue();
  }

  loadSlot(i) {
    const raw = localStorage.getItem(SAVE_KEY(i));
    if (!raw) { this._toast('（空存档）', false); return; }
    const d = JSON.parse(raw);
    this.mode = 'story';
    this.favor = d.favor; this.name = d.name || this.name;
    $('#title').classList.add('hidden');
    $('#saveload').classList.add('hidden');
    $('#end-card').classList.add('hidden');
    $('#game-ui').classList.remove('hidden');
    $('#game-ui').classList.remove('ai');
    $('#ai-bar').classList.add('hidden');
    this.stage.setScene('yuki');
    this._updateFavor();
    const steps = STORY[d.node] || [];
    const end = Math.min(d.idx, steps.length - 1);
    for (let k = 0; k < end; k++) {
      const s = steps[k];
      if (s && !s.choice && !s.goto && !s.branch && !s.end) this._applyStage(s);
    }
    this.enterNode(d.node, end, true);
  }

  openSaveload(mode) {
    this._slMode = mode;
    $('#sl-title').textContent = mode === 'save' ? '存档（点击格子保存）' : '读档（点击格子读取）';
    const wrap = $('#slots');
    wrap.innerHTML = '';
    for (let i = 0; i <= 3; i++) {
      const raw = localStorage.getItem(SAVE_KEY(i));
      const d = raw ? JSON.parse(raw) : null;
      const div = document.createElement('div');
      div.className = 'slot' + (d ? '' : ' empty');
      const label = i === 0 ? '自动存档' : `存档 ${i}`;
      div.innerHTML = d
        ? `<b>${label}</b><span>${new Date(d.ts).toLocaleString()}</span><i>❄${d.favor} ${d.line || ''}…</i>`
        : `<b>${label}</b><span>—— 空 ——</span>`;
      div.onclick = () => {
        if (this._slMode === 'save') {
          if (i === 0) { this._toast('自动存档由游戏管理', false); return; }
          if (this.mode !== 'story') { this._toast('只有剧情中可以存档', false); return; }
          this.saveSlot(i);
        } else this.loadSlot(i);
      };
      wrap.appendChild(div);
    }
    $('#saveload').classList.remove('hidden');
  }

  openBacklog() {
    if (this.mode === 'ai') { this.memory.open(); return; }
    const list = $('#backlog-list');
    list.innerHTML = '';
    for (const b of this.backlog) {
      const div = document.createElement('div');
      div.className = 'log-item';
      const name = document.createElement('b'); name.textContent = b.sp || '';
      const content = document.createElement('p'); content.textContent = b.text;
      div.append(name, content);
      list.appendChild(div);
    }
    $('#backlog').classList.remove('hidden');
    list.scrollTop = list.scrollHeight;
  }

  toggleAuto(btn) {
    this.auto = !this.auto;
    btn.classList.toggle('on', this.auto);
    if (this.auto && !this.typing && this.mode === 'story') this.advance();
    if (!this.auto) this._stopAuto();
  }

  toggleMute(btn) {
    const m = !this.stage.audio.muted;
    this.stage.audio.setMuted(m);
    btn.classList.toggle('on', m);
    btn.textContent = m ? '♪̶' : '♪';
  }
}
