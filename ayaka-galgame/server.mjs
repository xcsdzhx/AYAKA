// 本地服务器：静态文件 + 多模型 AI 代理 + 绫华 TTS 代理
// 用法: node server.mjs  →  http://127.0.0.1:8737/ayaka-galgame/
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MemoryStore } from './js/memory-store.mjs';
import { CHARACTER_FILES } from './js/character-files.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const PRIVATE_DIR = path.resolve(process.env.AYAKA_DATA_DIR || path.join(ROOT, '.private'));
const SECRET_FILE = path.join(PRIVATE_DIR, 'ai-secrets.json');
const CONFIG_FILE = path.resolve(process.env.AYAKA_CONFIG_FILE || path.join(HERE, 'ai-config.json'));
const PORT = Number(process.env.AYAKA_PORT || 8737);
const memories = new MemoryStore(PRIVATE_DIR);

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
  '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.bmp': 'image/bmp',
  '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.ico': 'image/x-icon',
};

const PROVIDERS = {
  ollama: {
    label: '本地 Ollama', mode: 'local', needsKey: false,
    baseUrl: 'http://127.0.0.1:11434', model: '',
  },
  openai: {
    label: 'ChatGPT / OpenAI', mode: 'cloud', needsKey: true,
    baseUrl: 'https://api.openai.com/v1', model: 'gpt-5-mini',
  },
  deepseek: {
    label: 'DeepSeek', mode: 'cloud', needsKey: true,
    baseUrl: 'https://api.deepseek.com', model: 'deepseek-v4-flash',
  },
  anthropic: {
    label: 'Claude / Anthropic', mode: 'cloud', needsKey: true,
    baseUrl: 'https://api.anthropic.com', model: 'claude-sonnet-5',
  },
  custom: {
    label: '其他 OpenAI 兼容接口', mode: 'cloud', needsKey: false,
    baseUrl: 'http://127.0.0.1:8000/v1', model: '',
  },
};

const DEFAULT_CFG = {
  provider: 'ollama', temperature: 0.86, maxTokens: 320,
  speechRate: 1.0,
  gpuAllocation: { enabled: true, ttsShare: 45 },
  ttsUrl: 'http://127.0.0.1:7863',
  providers: Object.fromEntries(Object.entries(PROVIDERS).map(([id, p]) => [
    id, { baseUrl: p.baseUrl, model: p.model },
  ])),
};

const cleanUrl = (s) => String(s || '').trim().replace(/\/+$/, '');
const endpoint = (base, suffix) => cleanUrl(base) + suffix;
const speechRate = (value) => {
  const n = Number(value);
  return Number.isFinite(n) ? Math.round(Math.max(0.70, Math.min(1.30, n)) * 100) / 100 : 1.0;
};
const gpuAllocation = (value = {}) => ({
  enabled: value?.enabled !== false,
  ttsShare: Math.round(Math.max(20, Math.min(80, Number(value?.ttsShare) || 45))),
});

function loadCfg() {
  try {
    const raw = JSON.parse(fs.readFileSync(CONFIG_FILE, 'utf8'));
    const providers = { ...DEFAULT_CFG.providers };
    for (const id of Object.keys(PROVIDERS)) providers[id] = { ...providers[id], ...(raw.providers?.[id] || {}) };
    // 兼容旧版扁平配置，用户无需手工迁移。
    if (!raw.providers && raw.baseUrl) {
      const oldId = raw.provider === 'openai' ? 'custom' : 'ollama';
      providers[oldId] = { baseUrl: raw.baseUrl, model: raw.model || providers[oldId].model };
    }
    return {
      ...DEFAULT_CFG, ...raw,
      speechRate: speechRate(raw.speechRate ?? DEFAULT_CFG.speechRate),
      gpuAllocation: gpuAllocation(raw.gpuAllocation),
      provider: PROVIDERS[raw.provider] ? raw.provider : (raw.provider === 'openai' ? 'custom' : 'ollama'),
      providers,
    };
  } catch {
    return structuredClone(DEFAULT_CFG);
  }
}

function loadSecrets() {
  try { return JSON.parse(fs.readFileSync(SECRET_FILE, 'utf8')); }
  catch { return {}; }
}

function saveJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(value, null, 2) + '\n', 'utf8');
}

function activeCfg() {
  const cfg = loadCfg();
  const id = cfg.provider;
  return {
    ...cfg, ...cfg.providers[id], provider: id,
    apiKey: String(loadSecrets()[id] || '').trim(),
  };
}

async function readBody(req) {
  let s = '';
  for await (const c of req) {
    s += c;
    if (s.length > 2_000_000) throw new Error('请求内容过大');
  }
  return s ? JSON.parse(s) : {};
}

function json(res, code, value) {
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(JSON.stringify(value));
}

function authHeaders(cfg) {
  if (cfg.provider === 'anthropic') return {
    'x-api-key': cfg.apiKey, 'anthropic-version': '2023-06-01',
  };
  return cfg.apiKey ? { Authorization: `Bearer ${cfg.apiKey}` } : {};
}

function requireKey(cfg) {
  if (PROVIDERS[cfg.provider]?.needsKey && !cfg.apiKey) {
    throw new Error(`尚未填写 ${PROVIDERS[cfg.provider].label} 的 API Key`);
  }
}

// ---- 设置：公开配置与密钥分开保存；读取时绝不把密钥返回浏览器 ----
async function handleSettings(req, res) {
  if (req.method === 'GET') {
    const cfg = loadCfg();
    const secrets = loadSecrets();
    return json(res, 200, {
      provider: cfg.provider,
      temperature: cfg.temperature,
      maxTokens: cfg.maxTokens,
      speechRate: cfg.speechRate,
      gpuAllocation: cfg.gpuAllocation,
      providers: cfg.providers,
      providerCatalog: PROVIDERS,
      keySaved: Object.fromEntries(Object.keys(PROVIDERS).map((id) => [id, !!secrets[id]])),
    });
  }
  if (req.method !== 'POST') return json(res, 405, { error: 'method not allowed' });
  const body = await readBody(req);
  if (!PROVIDERS[body.provider]) return json(res, 400, { error: '不支持的 AI 服务' });
  const baseUrl = cleanUrl(body.baseUrl);
  const model = String(body.model || '').trim();
  if (!/^https?:\/\//i.test(baseUrl)) return json(res, 400, { error: '服务地址需要以 http:// 或 https:// 开头' });
  if (!model) return json(res, 400, { error: '请选择或填写模型名称' });

  const cfg = loadCfg();
  cfg.provider = body.provider;
  cfg.temperature = Math.max(0, Math.min(2, Number(body.temperature ?? cfg.temperature) || 0.86));
  cfg.maxTokens = Math.max(80, Math.min(2000, Number(body.maxTokens ?? cfg.maxTokens) || 320));
  cfg.speechRate = speechRate(body.speechRate ?? cfg.speechRate);
  cfg.gpuAllocation = gpuAllocation(body.gpuAllocation ?? cfg.gpuAllocation);
  cfg.providers[body.provider] = { baseUrl, model };
  const publicCfg = {
    _说明: 'AI 密钥单独保存在 AYAKA/.private/ai-secrets.json，本文件不含密钥。可直接在游戏的“AI 设置”中修改。',
    provider: cfg.provider, temperature: cfg.temperature, maxTokens: cfg.maxTokens,
    ttsUrl: cfg.ttsUrl, speechRate: cfg.speechRate, gpuAllocation: cfg.gpuAllocation, providers: cfg.providers,
  };
  saveJson(CONFIG_FILE, publicCfg);

  const secrets = loadSecrets();
  const key = String(body.apiKey || '').trim();
  if (key) secrets[body.provider] = key;
  if (body.clearApiKey) delete secrets[body.provider];
  if (key || body.clearApiKey) saveJson(SECRET_FILE, secrets);
  return json(res, 200, { ok: true, provider: cfg.provider, model });
}

// 语速可单独保存，不要求使用者先选择 AI 模型或填写密钥。
async function handleVoiceSettings(req, res) {
  if (req.method !== 'POST') return json(res, 405, { error: 'method not allowed' });
  const body = await readBody(req);
  if (!Number.isFinite(Number(body.speechRate))) return json(res, 400, { error: '语速数值无效' });
  const cfg = loadCfg();
  cfg.speechRate = speechRate(body.speechRate);
  saveJson(CONFIG_FILE, cfg);
  return json(res, 200, { ok: true, speechRate: cfg.speechRate });
}

async function handleGPUSettings(req, res) {
  const cfg = loadCfg();
  if (req.method === 'GET') return json(res, 200, { ok: true, gpuAllocation: cfg.gpuAllocation });
  if (req.method !== 'POST') return json(res, 405, { error: 'method not allowed' });
  const body = await readBody(req);
  if (typeof body.enabled !== 'boolean' || !Number.isFinite(Number(body.ttsShare))) return json(res, 400, { error: '显卡预算设置无效' });
  cfg.gpuAllocation = gpuAllocation(body); saveJson(CONFIG_FILE, cfg);
  return json(res, 200, { ok: true, gpuAllocation: cfg.gpuAllocation });
}

async function handleMemory(req, res, route, url) {
  try {
    if (req.method === 'GET' && route === '/api/memory') return json(res, 200, memories.view(undefined, url.searchParams.get('sessionId')));
    if (req.method !== 'POST') return json(res, 405, { error: 'method not allowed' });
    const body = await readBody(req);
    if (route === '/api/memory/new') return json(res, 200, memories.newSession(body));
    if (route === '/api/memory/import') return json(res, 200, memories.newSession(body, true));
    if (route === '/api/memory/turn') return json(res, 200, memories.appendTurn(body));
    if (route === '/api/memory/activate') return json(res, 200, memories.activate(body));
    return json(res, 404, { error: 'not found' });
  } catch (error) { return json(res, error.status || 500, { error: error.message }); }
}

async function fetchOllamaModels(baseUrl, signal) {
  const r = await fetch(endpoint(baseUrl, '/api/tags'), { signal });
  if (!r.ok) throw new Error(`Ollama ${r.status}: ${(await r.text()).slice(0, 160)}`);
  const j = await r.json();
  return (j.models || []).map((m) => ({
    name: m.name || m.model,
    size: m.size || 0,
    family: m.details?.family || '',
    parameters: m.details?.parameter_size || '',
    quantization: m.details?.quantization_level || '',
  })).filter((m) => m.name);
}

async function handleModels(req, res, url) {
  const cfg = loadCfg();
  const id = url.searchParams.get('provider') || cfg.provider;
  if (id !== 'ollama') return json(res, 200, { ok: true, models: [] });
  const baseUrl = cleanUrl(url.searchParams.get('baseUrl') || cfg.providers.ollama.baseUrl);
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 5000);
    const models = await fetchOllamaModels(baseUrl, ctl.signal);
    clearTimeout(timer);
    return json(res, 200, { ok: true, models });
  } catch (e) {
    return json(res, 200, { ok: false, models: [], error: String(e?.message || e) });
  }
}

// ---- AI 对话代理（统一转成 SSE: data:{"d":"文字增量"}）----
async function handleChat(req, res) {
  const { messages } = await readBody(req);
  const cfg = activeCfg();
  res.writeHead(200, {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache', 'Connection': 'keep-alive',
  });
  const send = (o) => res.write(`data: ${JSON.stringify(o)}\n\n`);
  try {
    requireKey(cfg);
    if (cfg.provider === 'ollama') await chatOllama(cfg, messages, send);
    else if (cfg.provider === 'anthropic') await chatAnthropic(cfg, messages, send);
    else await chatOpenAICompatible(cfg, messages, send);
    send({ done: true });
  } catch (e) {
    send({ error: String(e?.message || e) });
  }
  res.end();
}

async function chatOllama(cfg, messages, send) {
  const body = {
    model: cfg.model, messages, stream: true, think: false,
    options: { temperature: cfg.temperature, num_predict: cfg.maxTokens },
  };
  let r = await fetch(endpoint(cfg.baseUrl, '/api/chat'), {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    delete body.think;
    r = await fetch(endpoint(cfg.baseUrl, '/api/chat'), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
  }
  if (!r.ok) throw new Error(`Ollama ${r.status}: ${(await r.text()).slice(0, 240)}`);
  await parseLines(r.body, (line) => {
    if (!line) return false;
    const j = JSON.parse(line);
    if (j.error) throw new Error(j.error);
    if (j.message?.content) send({ d: j.message.content });
    return !!j.done;
  });
}

async function chatOpenAICompatible(cfg, messages, send) {
  const body = { model: cfg.model, messages, stream: true };
  if (cfg.provider === 'openai') body.max_completion_tokens = cfg.maxTokens;
  else {
    body.temperature = cfg.temperature;
    body.max_tokens = cfg.maxTokens;
  }
  // DeepSeek V4 默认会思考；恋爱对话选择非思考模式，响应更快、语气也更自然。
  if (cfg.provider === 'deepseek') body.thinking = { type: 'disabled' };
  const r = await fetch(endpoint(cfg.baseUrl, '/chat/completions'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders(cfg) },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${PROVIDERS[cfg.provider].label} ${r.status}: ${(await r.text()).slice(0, 300)}`);
  await parseLines(r.body, (line) => {
    if (!line.startsWith('data:')) return false;
    const data = line.slice(5).trim();
    if (data === '[DONE]') return true;
    const j = JSON.parse(data);
    const d = j.choices?.[0]?.delta?.content;
    if (typeof d === 'string' && d) send({ d });
    return false;
  });
}

async function chatAnthropic(cfg, messages, send) {
  const system = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n\n');
  const turns = messages.filter((m) => m.role === 'user' || m.role === 'assistant')
    .map((m) => ({ role: m.role, content: String(m.content || '') }));
  const r = await fetch(endpoint(cfg.baseUrl, '/v1/messages'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders(cfg) },
    body: JSON.stringify({
      model: cfg.model, system, messages: turns, stream: true,
      temperature: cfg.temperature, max_tokens: cfg.maxTokens,
    }),
  });
  if (!r.ok) throw new Error(`Claude ${r.status}: ${(await r.text()).slice(0, 300)}`);
  await parseLines(r.body, (line) => {
    if (!line.startsWith('data:')) return false;
    const j = JSON.parse(line.slice(5).trim());
    if (j.type === 'content_block_delta' && j.delta?.type === 'text_delta' && j.delta.text) send({ d: j.delta.text });
    if (j.type === 'error') throw new Error(j.error?.message || 'Claude 流式响应出错');
    return j.type === 'message_stop';
  });
}

async function parseLines(stream, onLine) {
  const dec = new TextDecoder();
  let buf = '';
  for await (const chunk of stream) {
    buf += dec.decode(chunk, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line || line.startsWith(':')) continue;
      try { if (onLine(line)) return; }
      catch (e) {
        if (e instanceof SyntaxError) continue;
        throw e;
      }
    }
  }
  const tail = buf.trim();
  if (tail) onLine(tail);
}

// ---- AI 状态检测 ----
async function handleStatus(res) {
  const cfg = activeCfg();
  const out = {
    ok: false, provider: cfg.provider, providerLabel: PROVIDERS[cfg.provider].label,
    model: cfg.model, baseUrl: cfg.baseUrl,
  };
  try {
    requireKey(cfg);
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 5000);
    if (cfg.provider === 'ollama') {
      const models = await fetchOllamaModels(cfg.baseUrl, ctl.signal);
      out.installed = models.map((m) => m.name);
      out.modelFound = out.installed.includes(cfg.model);
      out.ok = out.modelFound;
    } else {
      const suffix = cfg.provider === 'anthropic' ? '/v1/models' : '/models';
      const r = await fetch(endpoint(cfg.baseUrl, suffix), { signal: ctl.signal, headers: authHeaders(cfg) });
      out.ok = r.ok;
      if (!r.ok) out.error = `${r.status}: ${(await r.text()).slice(0, 180)}`;
    }
    clearTimeout(timer);
  } catch (e) {
    out.error = String(e?.message || e);
  }
  json(res, 200, out);
}

// ---- 语音代理：转发到本地 Python TTS 服务，返回 wav ----
async function handleTTS(req, res) {
  const cfg = loadCfg();
  const body = await readBody(req);
  body.speechRate = speechRate(body.speechRate ?? cfg.speechRate);
  body.gpuAllocation = cfg.gpuAllocation;
  res.setHeader('X-Ayaka-Speech-Rate', String(body.speechRate));
  try {
    const r = await fetch(endpoint(cfg.ttsUrl, '/tts'), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const buf = Buffer.from(await r.arrayBuffer());
    res.writeHead(r.status, {
      'Content-Type': r.headers.get('content-type') || 'audio/wav',
      'Content-Length': buf.length, 'Cache-Control': 'no-cache',
      'X-Ayaka-GPU-Duty': r.headers.get('x-ayaka-gpu-duty') || '',
      'X-Ayaka-GPU-Chunk': r.headers.get('x-ayaka-gpu-chunk') || '',
    });
    res.end(buf);
  } catch (e) {
    json(res, 502, { error: '语音服务未连接: ' + String(e?.message || e) });
  }
}

async function handleTTSStatus(res) {
  const cfg = loadCfg();
  const out = { ok: false, url: cfg.ttsUrl, speechRate: cfg.speechRate, gpuAllocation: cfg.gpuAllocation };
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 2500);
    const r = await fetch(endpoint(cfg.ttsUrl, '/health'), { signal: ctl.signal });
    clearTimeout(timer);
    if (r.ok) Object.assign(out, await r.json(), { ok: true });
  } catch (e) { out.error = String(e?.message || e); }
  json(res, 200, out);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://127.0.0.1');
    const p0 = decodeURIComponent(url.pathname);
    if (p0.startsWith('/api/') && req.headers.origin && req.headers.origin !== `http://${req.headers.host}`) return json(res, 403, { error: '仅允许从游戏页面访问本机接口' });
    if (p0 === '/api/character-models' && req.method === 'GET') {
      const models = CHARACTER_FILES.filter(file =>
        fs.statSync(path.join(ROOT, file), { throwIfNoEntry: false })?.isFile());
      return json(res, 200, { models: models.map(file => encodeURI('/' + file)) });
    }
    if (p0 === '/api/memory' || p0.startsWith('/api/memory/')) return await handleMemory(req, res, p0, url);
    if (p0 === '/api/chat' && req.method === 'POST') return await handleChat(req, res);
    if (p0 === '/api/status') return await handleStatus(res);
    if (p0 === '/api/settings') return await handleSettings(req, res);
    if (p0 === '/api/voice-settings') return await handleVoiceSettings(req, res);
    if (p0 === '/api/gpu-settings') return await handleGPUSettings(req, res);
    if (p0 === '/api/models') return await handleModels(req, res, url);
    if (p0 === '/api/tts' && req.method === 'POST') return await handleTTS(req, res);
    if (p0 === '/api/tts-status') return await handleTTSStatus(res);

    let p = p0;
    if (p.endsWith('/')) p += 'index.html';
    let file = path.resolve(ROOT, '.' + p);
    const rel = path.relative(ROOT, file);
    // 源码检出目录也会被当作静态根目录，屏蔽隐藏目录和本地配置。
    if (rel.startsWith('..') || path.isAbsolute(rel) || rel.split(path.sep).some(part => part.startsWith('.')) ||
        path.relative(CONFIG_FILE, file) === '') {
      res.writeHead(403); res.end(); return;
    }
    const threeVendorPrefix = '/ayaka-galgame/vendor/three/';
    if (!fs.existsSync(file) && p.startsWith(threeVendorPrefix)) {
      const npmThree = path.join(HERE, 'node_modules', 'three');
      const npmFile = path.resolve(npmThree, p.slice(threeVendorPrefix.length));
      if (npmFile.startsWith(npmThree + path.sep)) file = npmFile;
    }
    if (!fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('404: ' + p); return;
    }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(file).toLowerCase()] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    });
    if (req.method === 'HEAD') { res.end(); return; }
    fs.createReadStream(file).pipe(res);
  } catch (e) {
    try { json(res, 500, { error: String(e?.message || e) }); } catch {}
  }
});

server.on('error', (e) => {
  if (e.code === 'EADDRINUSE') {
    console.log(`端口 ${PORT} 已被占用——服务器可能已经在运行了，直接打开浏览器即可。`);
    process.exit(0);
  }
  throw e;
});

server.listen(PORT, '127.0.0.1', () => {
  const cfg = activeCfg();
  console.log(`《雪霁初逢》服务器已启动: http://127.0.0.1:${PORT}/ayaka-galgame/`);
  console.log(`AI 后端: ${PROVIDERS[cfg.provider].label} | ${cfg.model} | ${cfg.baseUrl}`);
  console.log('关闭此窗口即可停止。');
});
