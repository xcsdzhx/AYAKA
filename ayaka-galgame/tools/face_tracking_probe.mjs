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
const evaluate = async (expression, awaitPromise = false) => {
  const result = await send('Runtime.evaluate', { expression, awaitPromise, returnByValue: true });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  return result.result.value;
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const capture = async (name) => {
  const shot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  const output = path.join(path.dirname(fileURLToPath(import.meta.url)), name);
  fs.writeFileSync(output, Buffer.from(shot.data, 'base64'));
  return output;
};

await send('Page.bringToFront');
await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
await send('Page.reload', { ignoreCache: true });
for (let i = 0; i < 80; i++) {
  if (await evaluate('Boolean(window.APP?.actor?.mesh)')) break;
  await sleep(250);
  if (i === 79) throw new Error('模型或调试接口在 20 秒内未就绪');
}
// 调试接口会比标题淡入定时器更早暴露；等标题初始化完，避免它覆盖 startAI 的隐藏状态。
await sleep(450);

await evaluate(`(() => {
  const { actor, director, engine, faceTracking } = window.APP;
  faceTracking.stop();
  engine.voice.enabled = false;
  engine.startAI();
  engine._stopType();
  clearTimeout(engine._restTimer);
  engine._restTimer = null;
  actor.clearVoice();
  actor.speak(false);
  actor.setPose('warmOpen');
  actor.setExpression('gentle');
  actor.setInteractionState('listening');
  director.to('bust');
})()`);
// startAI/setPose 会有一次有意的布料响应，等待它稳定后再测人脸追踪是否会唤醒物理。
await sleep(2400);

const cameraStart = await evaluate(`(async () => {
  const tracker = window.APP.faceTracking;
  await tracker.start();
  await new Promise((resolve) => setTimeout(resolve, 2200));
  return {
    active: tracker.active,
    modelLoaded: Boolean(tracker.landmarker),
    videoReady: tracker.video.readyState,
    streamLive: tracker.stream?.getVideoTracks?.()[0]?.readyState,
    visibility: document.visibilityState,
    mode: window.APP.engine.mode,
    titleClass: document.getElementById('title')?.className,
    titleDisplay: getComputedStyle(document.getElementById('title')).display,
    intervalMs: +tracker._interval.toFixed(1),
    pauseReasons: [...tracker.pauseReasons],
  };
})()`, true);
const uiPreview = await capture('face_tracking_ui_preview.png');

const ttsPause = await evaluate(`(() => {
  const tracker = window.APP.faceTracking;
  window.APP.engine.stage.setTTSBusy(true);
  const paused = tracker.pauseReasons.has('tts');
  window.APP.engine.stage.setTTSBusy(false);
  return { paused, resumed: !tracker.pauseReasons.has('tts') };
})()`);

await evaluate(`(() => {
  const { faceTracking, actor, director } = window.APP;
  faceTracking.stop();
  document.getElementById('game-ui')?.classList.add('hidden');
  const neutral = { active: true, visible: true, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 };
  actor.setViewerTracking(neutral);
  director.setFaceTracking(neutral);
})()`);
await sleep(1500);
const neutralPreview = await capture('face_tracking_neutral_preview.png');

await evaluate(`(() => {
  const { actor, director } = window.APP;
  const moved = { active: true, visible: true, x: 0.82, y: 0.26, z: 0.18, yaw: 0.36, pitch: -0.1, roll: 0.16 };
  actor.setViewerTracking(moved);
  director.setFaceTracking(moved);
})()`);
await sleep(1500);
const movedPreview = await capture('face_tracking_motion_preview.png');

const motion = await evaluate(`(() => {
  const { actor, director, camera, physicsDebug } = window.APP;
  const result = {
    actor: Object.fromEntries(Object.entries(actor.viewerTrack).map(([k, v]) => [k, +v.toFixed(4)])),
    camera: camera.position.toArray().map((v) => +v.toFixed(4)),
    director: Object.fromEntries(Object.entries(director.faceTrack).map(([k, v]) => [k, +v.toFixed(4)])),
    physics: physicsDebug(),
  };
  actor.setViewerTracking({ active: false, visible: false });
  director.setFaceTracking({ active: false, visible: false });
  return result;
})()`);
await sleep(1800);
const settle = await evaluate(`(() => ({
  actorPresence: +window.APP.actor.viewerTrack.presence.toFixed(4),
  cameraPresence: +window.APP.director.faceTrack.presence.toFixed(4),
  physics: window.APP.physicsDebug(),
}))()`);

console.log(JSON.stringify({ cameraStart, ttsPause, motion, settle, previews: [uiPreview, neutralPreview, movedPreview] }, null, 2));
ws.close();
