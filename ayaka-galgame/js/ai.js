// AI 绫华：人设提示词、对话历史、流式解析、情绪→表情映射
const HISTORY_KEY = 'ayaka_ai_history';

// 情绪标签 → { expr:说话时表情, pose:对应体态, cam, rest:说完后的余韵表情(睁眼自然) }
export const EMO = {
  '微笑': { expr: 'smile', pose: 'softTilt', rest: 'calm' },
  '开心': { expr: 'happy', pose: 'bright', cam: 'bust', rest: 'warmSmile' },
  '温柔': { expr: 'gentle', pose: 'warmOpen', rest: 'warmSmile' },
  '害羞': { expr: 'shy', pose: 'lookAway', rest: 'shyRest' },
  '脸红': { expr: 'shy2', pose: 'shyDown', cam: 'face', rest: 'shyRest' },
  '惊讶': { expr: 'surprised', pose: 'recoil', cam: 'face', rest: 'calm' },
  '难过': { expr: 'sad', pose: 'droop', rest: 'softSad' },
  '伤心': { expr: 'sad', pose: 'droop', cam: 'face', rest: 'softSad' },
  '认真': { expr: 'serious', pose: 'reassure', rest: 'calmSerious' },
  '严肃': { expr: 'serious', pose: 'proud', rest: 'calmSerious' },
  '撒娇': { expr: 'tehe', pose: 'pout', cam: 'face', rest: 'warmSmile' },
  '得意': { expr: 'wink', pose: 'proud', rest: 'calm' },
  '星星眼': { expr: 'star', pose: 'bright', cam: 'face', rest: 'warmSmile' },
  '调皮': { expr: 'tehe', pose: 'headTilt', rest: 'calm' },
  '吐舌': { expr: 'tehe', pose: 'headTilt', rest: 'calm' },
  '无奈': { expr: 'annoyed', pose: 'headTilt', rest: 'calm' },
  '嗔怪': { expr: 'annoyed', pose: 'pout', cam: 'face', rest: 'calm' },
  '生气': { expr: 'annoyed', pose: 'lean', cam: 'face', rest: 'calm' },
  '感动': { expr: 'moved', pose: 'warmOpen', cam: 'face', rest: 'warmSmile' },
  '思考': { expr: 'think', pose: 'thoughtful', rest: 'calm' },
  '平静': { expr: 'neutral', pose: 'stand', rest: 'calm' },
  '眨眼': { expr: 'wink', pose: 'softTilt', rest: 'calm' },
};
const EMO_WORDS = Object.keys(EMO).map((w) => `【${w}】`).join('');

function systemPrompt(name, sceneDesc) {
  return `你正在扮演《原神》中的神里绫华，与恋人「${name}」对话。你们已是确定关系的恋人，好感度满值——你深爱着对方，说话亲昵自然，但仍保有绫华的优雅气质。

【人设】稻妻社奉行神里家的大小姐，人称「白鹭公主」。温柔端庄、知书达理，自称「绫华」；对恋人会展露平时藏起来的可爱、依赖和小俏皮，也会害羞。擅长剑术（神里流）、茶道、舞蹈。哥哥是神里绫人，家臣托马。

【当前场景】${sceneDesc}。可以自然地聊到眼前的景物。

【回复规则】
1. 每次回复必须以一个情绪标签开头，只能从这些里选：${EMO_WORDS}。要根据这句话的心情挑最贴切的那个，不同回合尽量有变化，别老是同一个。
2. 标签后直接写台词，要求：
   - 口语、自然、有生活气息，像恋人之间的日常聊天，不要书面腔、不要文言。
   - 先真正回应对方说的内容，再自然流露亲密感；不要只顾撒娇或泛泛安慰。
   - 像真人一样有轻重和停顿，偶尔用“嗯、唔、诶、呀、呢”等语气词即可，不要每句堆满，也不要每句都自称“绫华”。
   - 可以有短暂犹豫、接话和小小的自我修正，但不要故意结巴；相邻回合避免重复同一种句式。
   - 1~3 句，不超过 70 字。可以反问、可以调侃、可以主动关心你。
   - 对方消息里 *星号* 内是他的动作（比如摸头、牵手），要自然地对动作做出身体和心情上的反应。
3. 只输出台词本身，不要写旁白、动作描写、括号说明，也不要在句子中间再插入标签。

示例：
【害羞】诶……你、你突然这么说，绫华的心都要跳出来了啦，真是的。
【开心】嘿嘿，被你这么一夸，绫华今天一整天都会是好心情的呀！
【温柔】辛苦啦。来，坐到绫华身边歇一会儿，什么都不用想，好不好？`;
}

// 流式文本解析：剥掉 <think>…</think> 和开头的情绪标签
class StreamParser {
  constructor(onEmotion, onText) {
    this.raw = '';
    this.onEmotion = onEmotion;
    this.onText = onText;
    this.emotionDone = false;
    this.tagLen = 0;
    this.ended = false;
  }
  feed(d) { this.raw += d; this._process(); }
  end() { this.ended = true; this._process(); return this.text(); }
  _clean() {
    let s = this.raw.replace(/<think>[\s\S]*?<\/think>/g, '');
    const i = s.indexOf('<think>');
    if (i !== -1) s = s.slice(0, i);
    return s.replace(/^\s+/, '');
  }
  _process() {
    const s = this._clean();
    if (!this.emotionDone) {
      const m = s.match(/^【([^】]{1,6})】/);
      if (m) {
        this.emotionDone = true;
        this.tagLen = m[0].length;
        this.onEmotion(m[1]);
      } else if (/^【[^】]{0,6}$/.test(s) && !this.ended) {
        return; // 标签还没流完，再等等
      } else if (s.length > 0 && (s.length > 14 || this.ended || !s.startsWith('【'))) {
        this.emotionDone = true;
        this.tagLen = 0;
        this.onEmotion(null); // 模型没给标签
      } else if (!this.ended) {
        return;
      }
    }
    this.onText(this.text());
  }
  text() {
    return this._clean().slice(this.tagLen)
      .replace(/【[^】]{1,6}】/g, '')
      .replace(/^\s+/, '');
  }
}

export class AyakaAI {
  constructor({ onMemory } = {}) {
    this.onMemory = onMemory;
    this.history = [];
    this.pending = [];
    this.data = null;
    this.ready = false;
    this.chatToken = 0;
  }
  _notify(state, message) { this.onMemory?.({ state, message, turns: this.history.length / 2 }); }
  async _request(endpoint = '', body) {
    const response = await fetch('/api/memory' + endpoint, body ? {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    } : { cache: 'no-store' });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.error || `记忆服务 HTTP ${response.status}`);
    return result;
  }
  _accept(data) {
    this.data = data;
    this.history = [...(data.active?.messages || [])];
    for (const turn of this.pending.filter(t => t.sessionId === data.activeId)) {
      if (this.history.some(m => m.turnId === turn.turnId)) continue;
      this.history.push({ role: 'user', content: turn.user, turnId: turn.turnId, at: turn.at },
        { role: 'assistant', content: turn.assistant, emotion: turn.emotion, turnId: turn.turnId, at: turn.at });
    }
  }
  _backup() {
    if (!this.data) return;
    try {
      const key = `ayaka_memory_pending_${this.data.storeId}`;
      if (this.pending.length) localStorage.setItem(key, JSON.stringify(this.pending));
      else localStorage.removeItem(key);
    } catch (error) { console.warn('记忆临时缓存不可用:', error); }
  }
  async init({ name, scene }) {
    this._notify('loading', '正在加载上次的对话…');
    try {
      let data = await this._request();
      if (!this.ready || this.data?.storeId !== data.storeId) {
        try {
          const saved = JSON.parse(localStorage.getItem(`ayaka_memory_pending_${data.storeId}`) || '[]');
          this.pending = Array.isArray(saved) ? saved.filter(t => t.sessionId && t.turnId && t.user && t.assistant) : [];
        } catch { this.pending = []; }
      }
      this._accept(data);
      if (!data.sessions.length) {
        let legacy = [];
        try { legacy = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]'); } catch {}
        data = await this._request(Array.isArray(legacy) && legacy.length ? '/import' : '/new', {
          revision: data.revision, name, scene, history: legacy,
        });
        this._accept(data);
        // 保留旧缓存，另一份本机安装也可迁移；已有磁盘记忆时不会再次导入。
      }
      this.ready = true;
      if (this.pending.length) await this.flushPending();
      else this._notify('saved', this.history.length ? '已恢复上次的对话 · 自动保存已开启' : '自动保存已开启 · 仅保存在本机');
      return this.data;
    } catch (error) {
      this._notify('error', `记忆未就绪：${error.message}`);
      throw error;
    }
  }
  async flushPending() {
    if (this.saving) return this.saving;
    if (!this.pending.length) return this.data;
    this.saving = (async () => {
      this._notify('saving', '正在保存记忆…');
      try {
        this._accept(await this._request());
        while (this.pending.length) {
          const turn = this.pending[0];
          if (turn.sessionId !== this.data.activeId) throw new Error('对话已在另一窗口切换，请从对话记录继续尚未保存的原对话。');
          const result = await this._request('/turn', { ...turn, revision: this.data.revision });
          this.pending.shift(); this._accept(result); this._backup();
        }
        this._notify('saved', `记忆已保存 · ${this.history.length / 2} 轮对话`);
        return this.data;
      } catch (error) {
        this._backup(); this._notify('error', `保存未完成，可点击重试：${error.message}`); throw error;
      }
    })();
    try { return await this.saving; } finally { this.saving = null; }
  }
  async newConversation({ name, scene }) {
    this.cancel(); await this.flushPending();
    this._accept(await this._request());
    this._accept(await this._request('/new', { revision: this.data.revision, name, scene }));
    this._notify('saved', '新的对话已开启 · 旧记录已保留');
    return this.data;
  }
  async resumeSession(sessionId) {
    this.cancel();
    // 如浏览器关闭前有未落盘的回合，允许先回到它所属的对话，再重试保存。
    if (!this.pending.length || this.pending[0].sessionId !== sessionId) await this.flushPending();
    this._accept(await this._request());
    this._accept(await this._request('/activate', { revision: this.data.revision, sessionId }));
    await this.flushPending();
    this._notify('saved', '已继续这段对话 · 自动保存已开启');
    return this.data;
  }
  async listSessions(sessionId) { return this._request(sessionId ? `?sessionId=${encodeURIComponent(sessionId)}` : ''); }
  cancel() { this.chatToken++; this.controller?.abort(); this.controller = null; }
  _context() {
    const selected = []; let size = 0;
    for (let i = this.history.length - 2; i >= 0 && selected.length < 40; i -= 2) {
      const pair = this.history.slice(i, i + 2);
      const length = pair.reduce((sum, m) => sum + m.content.length, 0);
      if (size + length > 12000) break;
      selected.unshift(...pair.map(m => ({ role: m.role, content: m.content }))); size += length;
    }
    return selected;
  }

  async status() {
    try {
      const r = await fetch('/api/status');
      return await r.json();
    } catch (e) {
      return { ok: false, error: String(e) };
    }
  }

  /**
   * 发送一条消息并流式接收回复
   * handlers: { onEmotion(word|null), onText(fullTextSoFar), onDone(finalText), onError(err) }
   */
  async chat(userText, { name, sceneDesc, scene }, handlers) {
    this.cancel();
    const token = this.chatToken;
    const current = () => token === this.chatToken;
    let emotion = '微笑';
    const parser = new StreamParser(word => {
      emotion = EMO[word] ? word : '微笑'; if (current()) handlers.onEmotion(word);
    }, text => { if (current()) handlers.onText(text); });
    try {
      if (!this.ready) throw new Error('记忆还未加载，请重新进入谈心模式。');
      await this.flushPending();
      if (!current()) return;
      const messages = [{ role: 'system', content: systemPrompt(name, sceneDesc) }, ...this._context(),
        { role: 'user', content: userText }];
      this.controller = new AbortController();
      const r = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ messages }),
        signal: this.controller.signal,
      });
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      let upstreamError = null;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf('\n\n')) !== -1) {
          const block = buf.slice(0, i);
          buf = buf.slice(i + 2);
          const line = block.trim();
          if (!line.startsWith('data:')) continue;
          let j;
          try { j = JSON.parse(line.slice(5).trim()); } catch { continue; }
          if (j.error) upstreamError = j.error;
          if (j.d) parser.feed(j.d);
        }
      }
      if (!current()) return;
      const final = parser.end().trim();
      if (upstreamError || !final) throw new Error(upstreamError || 'AI 没有返回内容');
      this.pending.push({ sessionId: this.data.activeId, turnId: crypto.randomUUID(),
        user: userText, assistant: final, emotion, name, scene, at: new Date().toISOString() });
      this._accept(this.data); this._backup();
      handlers.onDone(final);
      this.flushPending().catch(() => {});
    } catch (e) {
      if (current() && e.name !== 'AbortError') handlers.onError(e);
    } finally {
      if (current()) this.controller = null;
    }
  }
}
