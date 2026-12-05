import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const endpoint = process.env.CDP_ENDPOINT || 'http://127.0.0.1:9227';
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
  if (response.exceptionDetails) {
    throw new Error(response.exceptionDetails.exception?.description || response.exceptionDetails.text);
  }
  return response.result.value;
};
const outputDir = path.dirname(fileURLToPath(import.meta.url));
const capture = async (filename) => {
  const screenshot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  const output = path.join(outputDir, filename);
  fs.writeFileSync(output, Buffer.from(screenshot.data, 'base64'));
  return output;
};

await send('Page.bringToFront');
await send('Emulation.setDeviceMetricsOverride', {
  width: 1440,
  height: 900,
  deviceScaleFactor: 1,
  mobile: false,
});
await send('Page.reload', { ignoreCache: true });
for (let attempt = 0; attempt < 80; attempt++) {
  if (await evaluate('Boolean(window.APP?.actor?.mesh)')) break;
  await sleep(250);
  if (attempt === 79) throw new Error('模型或调试接口在 20 秒内未就绪');
}
await sleep(450);

await evaluate(`(() => {
  const { actor, director, engine } = window.APP;
  engine.voice.enabled = false;
  engine.startAI();
  engine._stopType();
  clearTimeout(engine._restTimer);
  engine._restTimer = null;
  actor.clearVoice();
  actor.speak(false);
  actor.setPose('stand');
  actor.setExpression('gentle');
  actor.setInteractionState('listening');
  director.to('mid');
  engine.stage.setTTSBusy(false);
  document.getElementById('title')?.classList.add('hidden');
  document.getElementById('game-ui')?.classList.add('hidden');
})()`);
await sleep(1700);

const normalMetrics = await evaluate(`(() => {
  const canvas = document.getElementById('stage');
  return { width: canvas.width, height: canvas.height, clientWidth: canvas.clientWidth, clientHeight: canvas.clientHeight };
})()`);
const normalPreview = await capture('outline_normal_preview.png');

await evaluate('window.APP.engine.stage.setTTSBusy(true)');
await sleep(650);
const busyMetrics = await evaluate(`(() => {
  const canvas = document.getElementById('stage');
  return { width: canvas.width, height: canvas.height, clientWidth: canvas.clientWidth, clientHeight: canvas.clientHeight };
})()`);
const busyPreview = await capture('outline_tts_busy_preview.png');

await evaluate('window.APP.engine.stage.setTTSBusy(false)');
await sleep(500);
const restoredMetrics = await evaluate(`(() => {
  const canvas = document.getElementById('stage');
  return { width: canvas.width, height: canvas.height, clientWidth: canvas.clientWidth, clientHeight: canvas.clientHeight };
})()`);

console.log(JSON.stringify({ normalMetrics, busyMetrics, restoredMetrics, normalPreview, busyPreview }, null, 2));
socket.close();
