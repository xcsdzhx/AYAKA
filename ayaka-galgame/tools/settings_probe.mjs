import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const endpoint = process.env.CDP_ENDPOINT || 'http://127.0.0.1:9230';
const pages = await fetch(`${endpoint}/json`).then((response) => response.json());
const page = pages.find((item) => item.type === 'page' && item.url.includes('ayaka-galgame'));
if (!page) throw new Error('未找到 galgame 调试页面');

const socket = new WebSocket(page.webSocketDebuggerUrl);
const pending = new Map();
let id = 0;
socket.onmessage = (event) => {
  const message = JSON.parse(event.data);
  const call = pending.get(message.id);
  if (!call) return;
  pending.delete(message.id);
  message.error ? call.reject(new Error(message.error.message)) : call.resolve(message.result);
};
await new Promise((resolve, reject) => {
  socket.onopen = resolve;
  socket.onerror = reject;
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const callId = ++id;
  pending.set(callId, { resolve, reject });
  socket.send(JSON.stringify({ id: callId, method, params }));
});
const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));
const evaluate = async (expression) => {
  const response = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description || response.exceptionDetails.text);
  return response.result.value;
};
const assert = (condition, message) => { if (!condition) throw new Error(message); };
const outputDir = path.dirname(fileURLToPath(import.meta.url));
const capture = async (filename) => {
  const shot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  const output = path.join(outputDir, filename);
  fs.writeFileSync(output, Buffer.from(shot.data, 'base64'));
  return output;
};

await send('Page.bringToFront');
await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
await send('Page.reload', { ignoreCache: true });
for (let attempt = 0; attempt < 80; attempt++) {
  if (await evaluate(`typeof document.querySelector('#btn-ai-settings')?.onclick === 'function'`)) break;
  await sleep(250);
  if (attempt === 79) throw new Error('AI 设置界面没有初始化');
}
await evaluate(`(() => {
  document.getElementById('loading').classList.add('hidden');
  document.getElementById('title').classList.remove('hidden');
  document.getElementById('btn-ai-settings').click();
})()`);
for (let attempt = 0; attempt < 40; attempt++) {
  const ready = await evaluate(`document.querySelectorAll('#settings-model-cards .settings-model-card').length > 0`);
  if (ready) break;
  await sleep(200);
  if (attempt === 39) throw new Error('本地模型列表没有显示');
}

const desktop = await evaluate(`(() => {
  const cards = [...document.querySelectorAll('#settings-model-cards .settings-model-card')];
  const box = document.getElementById('settings-model-cards');
  return {
    names: cards.map((card) => card.dataset.model),
    countText: document.getElementById('settings-model-count').textContent,
    selected: cards.filter((card) => card.classList.contains('selected')).map((card) => card.dataset.model),
    inputValue: document.getElementById('settings-model').value,
    listClientHeight: box.clientHeight,
    listScrollHeight: box.scrollHeight,
    columns: getComputedStyle(box).gridTemplateColumns,
    status: document.getElementById('settings-status').textContent,
  };
})()`);
const desktopPreview = await capture('settings_models_all.png');

const filtered = await evaluate(`(() => {
  const search = document.getElementById('settings-model-search');
  search.value = 'qwen3.8';
  search.dispatchEvent(new Event('input', { bubbles: true }));
  return {
    names: [...document.querySelectorAll('#settings-model-cards .settings-model-card')].map((card) => card.dataset.model),
    countText: document.getElementById('settings-model-count').textContent,
  };
})()`);
const filterPreview = await capture('settings_models_filtered.png');

const selection = await evaluate(`(() => {
  const card = document.querySelector('#settings-model-cards .settings-model-card');
  card.click();
  return {
    inputValue: document.getElementById('settings-model').value,
    selected: card.classList.contains('selected'),
    status: document.getElementById('settings-status').textContent,
  };
})()`);

await evaluate(`(() => {
  const search = document.getElementById('settings-model-search');
  search.value = '';
  search.dispatchEvent(new Event('input', { bubbles: true }));
})()`);
await send('Emulation.setDeviceMetricsOverride', { width: 640, height: 800, deviceScaleFactor: 1, mobile: false });
await sleep(250);
const narrow = await evaluate(`(() => {
  const modal = document.getElementById('ai-settings').getBoundingClientRect();
  const cards = document.getElementById('settings-model-cards');
  return {
    modal: { left: modal.left, right: modal.right, top: modal.top, bottom: modal.bottom },
    columns: getComputedStyle(cards).gridTemplateColumns,
    cards: cards.querySelectorAll('.settings-model-card').length,
  };
})()`);
const narrowPreview = await capture('settings_models_narrow.png');

assert(desktop.names.length === 2, `预期显示 2 个模型，实际 ${desktop.names.length}`);
assert(desktop.names.includes('qwen3.8:latest') && desktop.names.includes('ornith:9b'), '没有完整显示 Ollama 返回的模型');
assert(desktop.countText.trim() === '2 个', `模型计数错误：${desktop.countText}`);
assert(filtered.names.length === 1 && filtered.names[0] === 'qwen3.8:latest', '模型搜索筛选错误');
assert(selection.inputValue === 'qwen3.8:latest' && selection.selected, '点击模型没有更新选择');
assert(narrow.modal.left >= 0 && narrow.modal.right <= 640 && narrow.cards === 2, '窄窗口模型列表溢出或丢失');

console.log(JSON.stringify({ desktop, filtered, selection, narrow, previews: [desktopPreview, filterPreview, narrowPreview] }, null, 2));
socket.close();
