import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const endpoint = process.env.CDP_ENDPOINT || 'http://127.0.0.1:9224';
const pages = await fetch(`${endpoint}/json`).then((r) => r.json());
const page = pages.find((p) => p.type === 'page' && p.url.includes('ayaka-galgame'));
if (!page) throw new Error('未找到 galgame 调试页面');

const ws = new WebSocket(page.webSocketDebuggerUrl);
let id = 0;
const pending = new Map();
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (!msg.id || !pending.has(msg.id)) return;
  const { resolve, reject } = pending.get(msg.id);
  pending.delete(msg.id);
  msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
};
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const callId = ++id;
  pending.set(callId, { resolve, reject });
  ws.send(JSON.stringify({ id: callId, method, params }));
});

await send('Emulation.setDeviceMetricsOverride', {
  width: 1440, height: 900, deviceScaleFactor: 1, mobile: false,
});
await send('Page.reload', { ignoreCache: true });
for (let i = 0; i < 40; i++) {
  const ready = await send('Runtime.evaluate', {
    expression: 'Boolean(window.APP?.actor?.mesh)', returnByValue: true,
  });
  if (ready.result.value) break;
  await new Promise((resolve) => setTimeout(resolve, 250));
  if (i === 39) throw new Error('模型在 10 秒内未加载完成');
}
await new Promise((resolve) => setTimeout(resolve, 500));
await send('Runtime.evaluate', {
  expression: `(() => {
    const { actor, director, engine } = window.APP;
    if (engine.mode !== 'ai') engine.startAI();
    document.getElementById('title')?.classList.add('hidden');
    document.getElementById('game-ui')?.classList.add('hidden');
    actor.clearVoice();
    actor.setPose('warmOpen');
    actor.setExpression('happy');
    actor.setInteractionState('speaking');
    director.to('mid');
    return true;
  })()`,
});
await new Promise((resolve) => setTimeout(resolve, 1400));
await send('Runtime.evaluate', {
  expression: `(() => {
    const actor = window.APP.actor;
    actor._gestureType = 'welcome';
    actor._gestureDur = 4;
    actor._gestureT = 1.55;
  })()`,
});
await new Promise((resolve) => setTimeout(resolve, 220));
const welcomeShot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
const here = path.dirname(fileURLToPath(import.meta.url));
const welcomeOutput = path.join(here, 'motion_welcome_preview.png');
fs.writeFileSync(welcomeOutput, Buffer.from(welcomeShot.data, 'base64'));

await send('Runtime.evaluate', {
  expression: `(() => {
    const actor = window.APP.actor;
    actor._gestureType = 'explainR';
    actor._gestureDur = 4;
    actor._gestureT = 1.55;
  })()`,
});
await new Promise((resolve) => setTimeout(resolve, 220));
const explainShot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
const explainOutput = path.join(here, 'motion_explain_preview.png');
fs.writeFileSync(explainOutput, Buffer.from(explainShot.data, 'base64'));
console.log(welcomeOutput);
console.log(explainOutput);
ws.close();
