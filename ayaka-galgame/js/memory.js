// 对话记录只在用户打开时读取；内容一律使用 textContent，避免聊天文本变成 HTML。
const $ = selector => document.querySelector(selector);

export class MemoryUI {
  constructor({ ai, isBusy, onNew, onResume }) {
    Object.assign(this, { ai, isBusy, onNew, onResume });
    this.token = 0;
    $('#memory-close').onclick = () => this.close();
    $('#memory-backdrop').onclick = () => this.close();
    $('#memory-new').onclick = () => this.confirmNew();
    $('#memory-cancel-new').onclick = () => this.cancelNew();
    $('#memory-confirm-new').onclick = () => this._run(this.onNew);
    $('#memory-continue').onclick = () => this._run(() => this.onResume(this.selected?.id));
    $('#memory-older').onclick = () => { this.visibleCount += 120; this.renderMessages(); };
    window.addEventListener('keydown', event => {
      if ($('#chat-memory').classList.contains('hidden')) return;
      if (event.key === 'Escape') {
        event.preventDefault(); event.stopImmediatePropagation(); this.close();
      } else if (event.key === 'Tab') {
        const items = [...$('#chat-memory').querySelectorAll('button')].filter(el => !el.disabled && el.getClientRects().length);
        const first = items[0], last = items.at(-1);
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
      }
    }, true);
  }
  async open({ newConversation = false } = {}) {
    this.previousFocus = document.activeElement;
    $('#memory-backdrop').classList.remove('hidden');
    $('#chat-memory').classList.remove('hidden');
    $('#memory-close').focus({ preventScroll: true });
    this.cancelNew();
    await this.load();
    if (newConversation && !$('#chat-memory').classList.contains('hidden')) this.confirmNew();
  }
  close() {
    if (this.working) return;
    this.token++;
    $('#chat-memory').classList.add('hidden'); $('#memory-backdrop').classList.add('hidden');
    this.previousFocus?.focus({ preventScroll: true });
  }
  status(message, error = false) {
    $('#memory-status').textContent = message;
    $('#memory-status').classList.toggle('bad', error);
  }
  async load(sessionId = null) {
    const token = ++this.token;
    this.status('正在读取对话记录…');
    try {
      const data = await this.ai.listSessions(sessionId);
      if (token !== this.token) return;
      this.selected = data.active; this.activeId = data.activeId; this.visibleCount = 120;
      const list = $('#memory-sessions'); list.replaceChildren();
      for (const session of data.sessions) {
        const button = document.createElement('button'); button.type = 'button';
        button.className = 'memory-session';
        button.classList.toggle('selected', session.id === this.selected?.id);
        button.setAttribute('aria-pressed', String(session.id === this.selected?.id));
        const title = document.createElement('strong'); title.textContent = session.title;
        const info = document.createElement('span');
        info.textContent = `${session.current ? '当前 · ' : ''}${session.turns} 轮 · ${new Date(session.updatedAt).toLocaleDateString()}`;
        button.append(title, info); button.onclick = () => this.load(session.id); list.append(button);
      }
      this.renderMessages();
      $('#memory-continue').disabled = !this.selected || this.selected.id === data.activeId || this.isBusy();
      $('#memory-new').disabled = this.isBusy();
      this.status('每个完整回合自动保存。新对话不会删除旧记录；AI 会读取最近 20 轮（最多 12,000 字）。');
    } catch (error) { if (token === this.token) this.status(`读取失败：${error.message}`, true); }
  }
  renderMessages() {
    const messages = this.selected?.messages || [], list = $('#memory-messages');
    $('#memory-session-title').textContent = this.selected?.title || '还没有对话记录';
    list.replaceChildren();
    $('#memory-older').classList.toggle('hidden', messages.length <= this.visibleCount);
    if (!messages.length) {
      const empty = document.createElement('p'); empty.className = 'memory-empty';
      empty.textContent = '从一句问候开始吧。绫华的回复完成后，这里的记录会自动保存。'; list.append(empty);
    }
    for (const message of messages.slice(-this.visibleCount)) {
      const article = document.createElement('article'); article.className = `memory-message ${message.role}`;
      const name = document.createElement('small'); name.textContent = message.role === 'assistant' ? '神里绫华' : (this.selected.name || '我');
      const content = document.createElement('p'); content.textContent = message.content;
      article.append(name, content); list.append(article);
    }
    list.scrollTop = list.scrollHeight;
  }
  confirmNew() {
    if (this.isBusy()) { this.status('请等这一轮回复完成后再开始新对话。', true); return; }
    $('#memory-new-confirmation').classList.remove('hidden');
    $('#memory-confirm-new').focus({ preventScroll: true });
  }
  cancelNew() { $('#memory-new-confirmation').classList.add('hidden'); }
  async _run(action) {
    if (this.working || this.isBusy()) return;
    this.working = true;
    for (const button of $('#chat-memory').querySelectorAll('button')) button.disabled = true;
    this.status('正在保存并切换对话…');
    try {
      await action(); this.working = false; this.close();
    } catch (error) { this.status(error.message, true); }
    finally {
      this.working = false;
      for (const button of $('#chat-memory').querySelectorAll('button')) button.disabled = false;
    }
  }
}
