const endpoint = process.env.CDP_ENDPOINT || 'http://127.0.0.1:9224';

async function pageSocket() {
  const pages = await fetch(`${endpoint}/json`).then((r) => r.json());
  const page = pages.find((p) => p.type === 'page' && p.url.includes('ayaka-galgame'));
  if (!page) throw new Error('未找到 galgame 调试页面');
  return page.webSocketDebuggerUrl;
}

function cdp(url) {
  const ws = new WebSocket(url);
  let id = 0;
  const pending = new Map();
  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (!msg.id || !pending.has(msg.id)) return;
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
  };
  const ready = new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });
  return {
    async send(method, params = {}) {
      await ready;
      const callId = ++id;
      ws.send(JSON.stringify({ id: callId, method, params }));
      return new Promise((resolve, reject) => pending.set(callId, { resolve, reject }));
    },
    close: () => ws.close(),
  };
}

const client = cdp(await pageSocket());
const evaluate = async (expression, awaitPromise = false) => {
  const result = await client.send('Runtime.evaluate', {
    expression,
    awaitPromise,
    returnByValue: true,
  });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.text);
  return result.result.value;
};

await client.send('Page.reload', { ignoreCache: true });

for (let i = 0; i < 40; i++) {
  if (await evaluate('Boolean(window.APP?.actor?.mesh)')) break;
  await new Promise((resolve) => setTimeout(resolve, 250));
  if (i === 39) throw new Error('模型在 10 秒内未加载完成');
}

const report = await evaluate(`(async () => {
  const { actor, helper, THREE } = window.APP;
  const physics = helper.objects.get(actor.mesh)?.physics;
  if (!physics) return { error: 'physics unavailable' };

  // 统计固定物理步进：所有调用都应为 1/65，不能随渲染帧率重复加速。
  const stepDeltas = [];
  const originalUpdate = helper.update.bind(helper);
  helper.update = (dt) => { stepDeltas.push(dt); return originalUpdate(dt); };
  await new Promise((resolve) => setTimeout(resolve, 2200));
  helper.update = originalUpdate;

  const stateCounts = () => {
    const out = {};
    for (const rigid of physics.bodies.filter((r) => r.params.type !== 0)) {
      const state = rigid.body.getActivationState?.() ?? -1;
      out[state] = (out[state] || 0) + 1;
    }
    return out;
  };

  const names = ['裙_0_11', '裙_3_11', '裙_6_11', '髮_5_1', '髮_8_1'];
  const bones = names.map((name) => actor.mesh.skeleton.getBoneByName(name));
  const motion = Object.fromEntries(names.map((name) => [name, []]));
  const previous = bones.map(() => null);
  const sample = () => {
    bones.forEach((bone, i) => {
      if (!bone) return;
      const p = new THREE.Vector3();
      bone.getWorldPosition(p);
      if (previous[i]) motion[names[i]].push(previous[i].distanceTo(p));
      previous[i] = p;
    });
  };

  const summarize = (values) => {
    if (values.length < 3) return { samples: values.length };
    let jerkMax = 0;
    let moveSum = 0;
    for (let i = 0; i < values.length; i++) {
      moveSum += values[i];
      if (i) jerkMax = Math.max(jerkMax, Math.abs(values[i] - values[i - 1]));
    }
    return {
      samples: values.length,
      meanMove: +(moveSum / values.length).toFixed(6),
      maxMove: +Math.max(...values).toFixed(6),
      jerkMax: +jerkMax.toFixed(6),
    };
  };

  const beforeSpeak = stateCounts();
  actor.setExpression('gentle');
  actor.speak(true);
  const timer = setInterval(sample, 16);
  await new Promise((resolve) => setTimeout(resolve, 5500));
  clearInterval(timer);
  actor.speak(false);
  await new Promise((resolve) => setTimeout(resolve, 1200));

  // 强烈姿势应短暂唤醒物理，约 0.8 秒后重新冻结。
  const poseSteps = [];
  const poseUpdate = helper.update.bind(helper);
  helper.update = (dt) => { poseSteps.push(dt); return poseUpdate(dt); };
  actor.setPose('recoil');
  await new Promise((resolve) => setTimeout(resolve, 1600));
  helper.update = poseUpdate;

  return {
    debugBeforeSpeak: window.APP.physicsDebug?.(),
    dynamicBodies: physics.bodies.filter((r) => r.params.type !== 0).length,
    activationBeforeSpeak: beforeSpeak,
    activationAfterSettle: stateCounts(),
    physicsCalls: stepDeltas.length,
    stepMin: +Math.min(...stepDeltas).toFixed(8),
    stepMax: +Math.max(...stepDeltas).toFixed(8),
    motion: Object.fromEntries(Object.entries(motion).map(([name, values]) => [name, summarize(values)])),
    poseWakePhysicsCalls: poseSteps.length,
    poseStepMin: poseSteps.length ? +Math.min(...poseSteps).toFixed(8) : null,
    poseStepMax: poseSteps.length ? +Math.max(...poseSteps).toFixed(8) : null,
    debugAfterSettle: window.APP.physicsDebug?.(),
  };
})()`, true);

console.log(JSON.stringify(report, null, 2));
client.close();
