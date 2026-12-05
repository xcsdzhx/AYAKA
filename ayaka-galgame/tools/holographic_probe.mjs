import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const endpoint = process.env.CDP_ENDPOINT || 'http://127.0.0.1:9228';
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
const outputDir = path.dirname(fileURLToPath(import.meta.url));
const capture = async (filename) => {
  const screenshot = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
  const output = path.join(outputDir, filename);
  fs.writeFileSync(output, Buffer.from(screenshot.data, 'base64'));
  return output;
};
const assert = (condition, message) => {
  if (!condition) throw new Error(message);
};
const maxDelta = (a, b) => Math.max(...a.map((value, index) => Math.abs(value - b[index])));

const neutralPose = `({
  active: true, visible: true, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0,
  viewerMeters: { x: 0, y: 0, z: 0.60, neutralZ: 0.60, yaw: 0, pitch: 0 },
})`;
const rightPose = `({
  active: true, visible: true, x: 0.78, y: 0.28, z: 0.22, yaw: 0.28, pitch: -0.08, roll: 0.1,
  viewerMeters: { x: 0.10, y: 0.04, z: 0.54, neutralZ: 0.60 },
})`;
const oppositePose = `({
  active: true, visible: true, x: -0.78, y: -0.32, z: -0.18, yaw: -0.25, pitch: 0.08, roll: -0.08,
  viewerMeters: { x: -0.10, y: -0.04, z: 0.66, neutralZ: 0.60 },
})`;
const snapshot = `(() => {
  const { actor, camera, director } = window.APP;
  actor.mesh.updateMatrixWorld(true);
  const focus = director.physicalView.mode === 'inspection' ? director.inspectionCenter : director.cur.tgt;
  const target = focus.clone().project(camera);
  const foot = actor.mesh.skeleton.getBoneByName('左足首') || actor.mesh.skeleton.getBoneByName('左足');
  const projectedY = (bone) => {
    if (!bone) return null;
    const point = new window.APP.THREE.Vector3();
    bone.getWorldPosition(point);
    return point.project(camera).y;
  };
  const headY = projectedY(actor.bones.head);
  const footY = projectedY(foot);
  return {
    camera: camera.position.toArray().map((value) => +value.toFixed(4)),
    projectionOffset: [camera.projectionMatrix.elements[8], camera.projectionMatrix.elements[9]].map((value) => +value.toFixed(5)),
    targetNdc: [target.x, target.y].map((value) => +value.toFixed(5)),
    apparentSpan: Number.isFinite(headY) && Number.isFinite(footY) ? +Math.abs(headY - footY).toFixed(5) : null,
    trackingMix: +director.trackingMix.toFixed(4),
    holographicMix: +director.holographicMix.toFixed(4),
    inspectionMix: +director.inspectionMix.toFixed(4),
    headFollow: +actor.viewerHeadFollow.toFixed(4),
    actorMode: actor.viewerMode,
    view: Object.fromEntries(Object.entries(director.physicalView).map(([key, value]) => [key, typeof value === 'number' ? +value.toFixed(5) : value])),
    physics: window.APP.physicsDebug(),
  };
})()`;

await send('Page.bringToFront');
await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });
await send('Page.reload', { ignoreCache: true });
for (let attempt = 0; attempt < 100; attempt++) {
  if (await evaluate('Boolean(window.APP?.actor?.mesh)')) break;
  await sleep(250);
  if (attempt === 99) throw new Error('模型或调试接口在 25 秒内未就绪');
}
await sleep(500);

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
})()`);
await sleep(1800);

const cameraStart = await evaluate(`(async () => {
  const tracker = window.APP.faceTracking;
  await tracker.start();
  await new Promise((resolve) => setTimeout(resolve, 1800));
  return {
    cameraActive: tracker.active,
    modelLoaded: Boolean(tracker.landmarker),
    viewMode: tracker.viewMode,
    physicalTracking: window.APP.director.trackingTarget > 0.5,
    intervalMs: +tracker._interval.toFixed(1),
    buttonText: document.getElementById('ai-camera').textContent,
  };
})()`);

const metricEstimator = await evaluate(`(() => {
  const tracker = window.APP.faceTracking;
  const originalOnPose = tracker.onPose;
  let captured = null;
  tracker.onPose = (pose) => { captured = pose; };
  tracker.recenter();
  tracker.setViewMode('tracking');
  const makeResult = (xMeters, yMeters, zMeters) => {
    const width = tracker.sample.width;
    const height = tracker.sample.height;
    const focal = width / (2 * Math.tan(63 * Math.PI / 360));
    const ipdPixels = focal * 0.063 / zMeters;
    const centerX = 0.5 - xMeters * focal / (width * zMeters);
    const centerY = 0.5 - yMeters * focal / (height * zMeters);
    const points = Array.from({ length: 478 }, () => ({ x: centerX, y: centerY, z: 0 }));
    points[10] = { x: centerX - 0.14, y: centerY - 0.18, z: 0 };
    points[152] = { x: centerX + 0.14, y: centerY + 0.18, z: 0 };
    const leftX = centerX - ipdPixels / width / 2;
    const rightX = centerX + ipdPixels / width / 2;
    for (const index of [468, 469, 470, 471, 472]) points[index] = { x: leftX, y: centerY, z: 0 };
    for (const index of [473, 474, 475, 476, 477]) points[index] = { x: rightX, y: centerY, z: 0 };
    return {
      faceLandmarks: [points],
      facialTransformationMatrixes: [{ data: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }],
    };
  };
  for (let index = 0; index < 10; index++) tracker._process(makeResult(0, 0, 0.60), 1000 + index * 50);
  for (let index = 0; index < 7; index++) tracker._process(makeResult(0.10, 0.04, 0.54), 1600 + index * 50);
  tracker.onPose = originalOnPose;
  return captured?.viewerMeters || null;
})()`);

await evaluate(`(() => {
  const { actor, director, engine, faceTracking } = window.APP;
  faceTracking.setSuspended('probe', true);
  engine.stage.setHolographicView(false);
  document.getElementById('game-ui').classList.add('hidden');
  const pose = ${neutralPose};
  actor.setViewerTracking(pose);
  director.setFaceTracking(pose);
})()`);
await sleep(1100);
const trackingCenter = await evaluate(snapshot);
const trackingCenterPreview = await capture('tracking_physical_center.png');

await evaluate(`(() => {
  const pose = ${rightPose};
  window.APP.actor.setViewerTracking(pose);
  window.APP.director.setFaceTracking(pose);
})()`);
await sleep(900);
const trackingRight = await evaluate(snapshot);
const trackingRightPreview = await capture('tracking_physical_right.png');

await evaluate(`(() => {
  const pose = ${neutralPose};
  window.APP.actor.setViewerTracking(pose);
  window.APP.director.setFaceTracking(pose);
  window.APP.engine.stage.setHolographicView(true);
})()`);
await sleep(1100);
const holographicCenter = await evaluate(snapshot);
const holographicCenterPreview = await capture('holographic_enhanced_center.png');

await evaluate(`(() => {
  const pose = ${rightPose};
  window.APP.actor.setViewerTracking(pose);
  window.APP.director.setFaceTracking(pose);
})()`);
await sleep(1000);
const holographicRight = await evaluate(snapshot);
const holographicRightPreview = await capture('holographic_enhanced_right.png');

const uiState = await evaluate(`(() => {
  document.getElementById('game-ui').classList.remove('hidden');
  return {
    buttonText: document.getElementById('ai-hologram').textContent,
    badgeText: document.getElementById('face-hologram-state').textContent,
    badgeVisible: !document.getElementById('face-hologram-state').classList.contains('hidden'),
  };
})()`);
const holographicUiPreview = await capture('holographic_enhanced_ui.png');
await evaluate(`document.getElementById('game-ui').classList.add('hidden')`);

await evaluate(`(() => {
  const pose = ${oppositePose};
  window.APP.actor.setViewerTracking(pose);
  window.APP.director.setFaceTracking(pose);
})()`);
await sleep(1000);
const holographicOpposite = await evaluate(snapshot);
const holographicOppositePreview = await capture('holographic_enhanced_opposite.png');

await evaluate(`(() => {
  const pose = {
    active: true, visible: true, x: 0, y: 0, z: 0.45, yaw: 0, pitch: 0, roll: 0,
    viewerMeters: { x: 0, y: 0, z: 0.48, neutralZ: 0.60 },
  };
  window.APP.actor.setViewerTracking(pose);
  window.APP.director.setFaceTracking(pose);
})()`);
await sleep(900);
const holographicClose = await evaluate(snapshot);
const holographicClosePreview = await capture('holographic_enhanced_close.png');

await evaluate(`(() => {
  const pose = {
    active: true, visible: true, x: 0, y: 0, z: -0.4, yaw: 0, pitch: 0, roll: 0,
    viewerMeters: { x: 0, y: 0, z: 0.72, neutralZ: 0.60 },
  };
  window.APP.actor.setViewerTracking(pose);
  window.APP.director.setFaceTracking(pose);
})()`);
await sleep(900);
const holographicFar = await evaluate(snapshot);
const holographicFarPreview = await capture('holographic_enhanced_far.png');

await evaluate(`(() => {
  const { director, engine } = window.APP;
  engine.stage.setInspectionView(true);
  director.inspectionYaw = Math.PI;
  director.inspectionPitch = 0.18;
  director.inspectionRadiusScale = 1.04;
})()`);
await sleep(1100);
const inspectionBack = await evaluate(snapshot);
const inspectionBackPreview = await capture('inspection_360_back.png');

const controlsBefore = await evaluate(`(() => ({
  yaw: window.APP.director.inspectionYaw,
  pitch: window.APP.director.inspectionPitch,
  radius: window.APP.director.inspectionRadiusScale,
}))()`);
await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: 700, y: 430, button: 'left', buttons: 1, clickCount: 1 });
await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 900, y: 510, button: 'left', buttons: 1 });
await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: 900, y: 510, button: 'left', buttons: 0, clickCount: 1 });
await send('Input.dispatchMouseEvent', { type: 'mouseWheel', x: 900, y: 510, deltaX: 0, deltaY: -220 });
await sleep(350);
const controlsAfter = await evaluate(`(() => ({
  yaw: window.APP.director.inspectionYaw,
  pitch: window.APP.director.inspectionPitch,
  radius: window.APP.director.inspectionRadiusScale,
  buttonText: document.getElementById('ai-inspect').textContent,
  buttonOn: document.getElementById('ai-inspect').classList.contains('on'),
}))()`);

await evaluate(`(() => {
  const { director } = window.APP;
  director.inspectionYaw = Math.PI * 0.5;
  director.inspectionPitch = -0.62;
  director.inspectionRadiusScale = 0.92;
})()`);
await sleep(900);
const inspectionSideLow = await evaluate(snapshot);
const inspectionSideLowPreview = await capture('inspection_360_side_low.png');

const trackingOffset = Math.abs(trackingRight.projectionOffset[0]);
const enhancedOffset = Math.abs(holographicRight.projectionOffset[0]);
const projectionGain = enhancedOffset / Math.max(0.0001, trackingOffset);
assert(cameraStart.cameraActive && cameraStart.modelLoaded, '摄像头或本地人脸模型没有启动');
assert(cameraStart.viewMode === 'tracking' && cameraStart.physicalTracking, '普通追踪没有进入物理投影模式');
assert(Math.abs(metricEstimator.x - 0.10) < 0.003 && Math.abs(metricEstimator.y - 0.04) < 0.003, '眼位 X/Y 估算误差过大');
assert(Math.abs(metricEstimator.z - 0.54) < 0.003, '头距估算误差过大');
assert(trackingRight.view.mode === 'tracking', '普通追踪没有使用原全息非对称视锥');
assert(holographicRight.view.mode === 'holographic', '全息增强层没有生效');
assert(projectionGain > 1.82 && projectionGain < 1.98, `横向视差增益异常: ${projectionGain}`);
assert(maxDelta(trackingCenter.camera, holographicCenter.camera) < 0.18, '切换增强层破坏了中立构图');
assert(holographicRight.headFollow < 0.34, '全息时角色头部反向跟随仍过强');
assert(holographicRight.physics.frozen && holographicRight.physics.dynamicBodies > 100, '布料物理没有保持休眠');
assert(Math.sign(holographicRight.projectionOffset[0]) === -Math.sign(holographicOpposite.projectionOffset[0]), '左右移动没有产生相反投影');
assert(Math.hypot(...holographicRight.targetNdc) < 0.015, '右移后角色锚点偏离画面中心');
assert(Math.hypot(...holographicOpposite.targetNdc) < 0.015, '左移后角色锚点偏离画面中心');
assert(holographicClose.apparentSpan > holographicCenter.apparentSpan * 1.08, '靠近时模型没有放大');
assert(holographicFar.apparentSpan < holographicCenter.apparentSpan * 0.92, '远离时模型没有缩小');
assert(inspectionBack.view.mode === 'inspection' && inspectionBack.inspectionMix > 0.98, '360°观察没有接管镜头');
assert(Math.hypot(...inspectionBack.targetNdc) < 0.015 && Math.hypot(...inspectionSideLow.targetNdc) < 0.015, '360°观察没有锁定模型中心');
assert(Math.sign(inspectionBack.camera[2] - holographicCenter.camera[2]) < 0, '360°背面镜头没有绕到模型后方');
assert(Math.abs(controlsAfter.yaw - controlsBefore.yaw) > 1, '360°水平拖动没有改变环绕角度');
assert(Math.abs(controlsAfter.pitch - controlsBefore.pitch) > 0.3, '360°垂直拖动没有改变俯仰角度');
assert(controlsAfter.radius < controlsBefore.radius && controlsAfter.buttonOn, '360°滚轮缩放或按钮状态没有生效');
assert(inspectionSideLow.camera[1] >= 0.8, '360°低角度镜头穿过了地面');
assert(inspectionSideLow.physics.frozen, '360°观察意外唤醒了布料物理');
assert(uiState.badgeText.trim() === '◈ 增强' && uiState.badgeVisible, '全息增强状态标记不正确');

await evaluate(`(() => {
  const { actor, director, engine, faceTracking } = window.APP;
  engine.stage.setInspectionView(false);
  engine.stage.setHolographicView(false);
  actor.setViewerTracking({ active: false, visible: false });
  director.setFaceTracking({ active: false, visible: false });
  faceTracking.stop();
})()`);
await sleep(1900);
const settled = await evaluate(snapshot);

console.log(JSON.stringify({
  cameraStart,
  metricEstimator,
  trackingCenter,
  trackingRight,
  holographicCenter,
  holographicRight,
  holographicOpposite,
  holographicClose,
  holographicFar,
  inspectionBack,
  inspectionSideLow,
  controlsBefore,
  controlsAfter,
  uiState,
  projectionGain: +projectionGain.toFixed(4),
  neutralCameraDelta: +maxDelta(trackingCenter.camera, holographicCenter.camera).toFixed(4),
  settled,
  previews: [
    trackingCenterPreview,
    trackingRightPreview,
    holographicCenterPreview,
    holographicRightPreview,
    holographicOppositePreview,
    holographicUiPreview,
    holographicClosePreview,
    holographicFarPreview,
    inspectionBackPreview,
    inspectionSideLowPreview,
  ],
}, null, 2));
socket.close();
