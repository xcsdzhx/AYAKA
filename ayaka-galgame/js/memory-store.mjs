// 仅由 Node.js 服务端使用。个人记忆不属于更新包，保存在 .private。
import fs from 'node:fs';
import path from 'node:path';
import { randomUUID, createHash } from 'node:crypto';

const scenes = new Set(['yuki', 'sakura', 'matsuri', 'yoru']);
const text = (value, max = 4000) => typeof value === 'string' ? value.trim().slice(0, max) : '';
const fail = (message, status = 400) => { const error = new Error(message); error.status = status; throw error; };

export class MemoryStore {
  constructor(directory) {
    this.file = path.join(directory, 'chat-memory.json');
    this.storeId = createHash('sha256').update(path.resolve(directory).toLowerCase()).digest('hex').slice(0, 20);
  }
  read() {
    if (!fs.existsSync(this.file)) return { schema: 1, storeId: this.storeId, revision: 0, activeId: null, sessions: [] };
    let data;
    try { data = JSON.parse(fs.readFileSync(this.file, 'utf8')); }
    catch { fail('记忆文件无法读取，已保留原文件和备份，请先备份后检查。', 500); }
    if (data.schema !== 1 || !data.storeId || !Number.isInteger(data.revision) || data.revision < 0 || !Array.isArray(data.sessions) ||
        new Set(data.sessions.map(s => s?.id)).size !== data.sessions.length ||
        (data.activeId !== null && !data.sessions.some(s => s?.id === data.activeId)) ||
        data.sessions.some(s => !s?.id || typeof s.title !== 'string' || typeof s.name !== 'string' ||
          typeof s.updatedAt !== 'string' || !Array.isArray(s.messages) || s.messages.length % 2 ||
          s.messages.some((m, i) => !m || m.role !== (i % 2 ? 'assistant' : 'user') || typeof m.content !== 'string'))) {
      fail('记忆文件格式异常，不会覆盖原记录。', 500);
    }
    return data;
  }
  write(data) {
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    const temp = `${this.file}.${randomUUID()}.tmp`;
    try {
      fs.writeFileSync(temp, JSON.stringify(data, null, 2) + '\n', 'utf8');
      if (fs.existsSync(this.file)) fs.copyFileSync(this.file, this.file + '.bak');
      fs.renameSync(temp, this.file);
    } finally { if (fs.existsSync(temp)) fs.unlinkSync(temp); }
  }
  view(data = this.read(), selectedId = null) {
    const active = data.sessions.find(s => s.id === (selectedId || data.activeId)) || null;
    return {
      ok: true, storeId: data.storeId, revision: data.revision, activeId: data.activeId, active,
      sessions: data.sessions.map(s => ({ id: s.id, title: s.title, name: s.name, scene: s.scene,
        createdAt: s.createdAt, updatedAt: s.updatedAt, turns: s.messages.length / 2, current: s.id === data.activeId }))
        .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt)),
    };
  }
  checkRevision(data, expected) {
    if (!Number.isInteger(expected) || data.revision !== expected) fail('记忆已在另一个窗口中改变，请重新加载后继续。', 409);
  }
  newSession(body, importing = false) {
    const data = this.read(); this.checkRevision(data, body.revision);
    if (importing && data.sessions.some(s => s.messages.length)) return this.view(data);
    const current = data.sessions.find(s => s.id === data.activeId);
    if (current && !current.messages.length && !importing) return this.view(data);
    const now = new Date().toISOString();
    const session = { id: randomUUID(), title: '新的相伴', name: text(body.name, 40) || '旅行者',
      scene: scenes.has(body.scene) ? body.scene : 'yuki', createdAt: now, updatedAt: now, messages: [] };
    if (importing) {
      const input = Array.isArray(body.history) ? body.history.slice(-2000) : [];
      for (let i = 0; i + 1 < input.length; i++) {
        if (input[i]?.role !== 'user' || input[i + 1]?.role !== 'assistant') continue;
        const user = text(input[i].content), assistant = text(input[i + 1].content);
        if (!user || !assistant) continue;
        const turnId = randomUUID();
        session.messages.push({ role: 'user', content: user, at: now, turnId },
          { role: 'assistant', content: assistant, emotion: '微笑', at: now, turnId }); i++;
      }
      if (session.messages.length) session.title = session.messages[0].content.slice(0, 22);
    }
    if (current && !current.messages.length) data.sessions = data.sessions.filter(s => s.id !== current.id);
    data.sessions.push(session); data.activeId = session.id; data.revision++;
    this.write(data); return this.view(data);
  }
  appendTurn(body) {
    const data = this.read();
    const session = data.sessions.find(s => s.id === body.sessionId);
    if (!session || session.id !== data.activeId) fail('当前对话已切换，未保存的内容仍保留在浏览器中，请重新打开原对话。', 409);
    const turnId = text(body.turnId, 80);
    if (!/^[a-zA-Z0-9_-]{8,80}$/.test(turnId)) fail('回合标识无效');
    if (session.messages.some(m => m.turnId === turnId)) return this.view(data); // 网络重试不会重复写入。
    this.checkRevision(data, body.revision);
    const user = text(body.user), assistant = text(body.assistant);
    if (!user || !assistant) fail('只保存完整的对话回合');
    const now = new Date().toISOString();
    const emotion = /^[\u3400-\u9fff]{1,6}$/.test(body.emotion || '') ? body.emotion : '微笑';
    session.messages.push({ role: 'user', content: user, at: now, turnId },
      { role: 'assistant', content: assistant, emotion, at: now, turnId });
    if (session.messages.length === 2) session.title = user.slice(0, 22);
    session.updatedAt = now; session.name = text(body.name, 40) || session.name;
    if (scenes.has(body.scene)) session.scene = body.scene;
    data.revision++; this.write(data); return this.view(data);
  }
  activate(body) {
    const data = this.read(); this.checkRevision(data, body.revision);
    if (!data.sessions.some(s => s.id === body.sessionId)) fail('找不到这段对话', 404);
    data.activeId = body.sessionId; data.revision++; this.write(data); return this.view(data);
  }
}
