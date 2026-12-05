// 绫华角色控制：表情(morph)、口型、眨眼、姿势(骨骼)、视线、共舞
import * as THREE from 'three';

// 表情预设：morph 名称 → 权重（名称来自 PMX 实际数据，见 tools/pmx_dump.json）
const EXPR = {
  neutral:   {},
  smile:     { 'にこり': 0.66, '口角上げ': 0.5 },
  gentle:    { 'にこり': 0.58, '口角上げ': 0.42, '下眼上': 0.08 },         // 温柔含笑；不叠固定闭眼 morph
  happy:     { '喜び': 0.72, 'にこり': 0.78, '口角上げ': 0.5 },            // 开心；发音嘴型交给语音
  shy:       { '困る': 0.58, 'にこり': 0.28, '口角上げ': 0.28 },          // 害羞
  shy2:      { '困る': 0.72, 'なごみ': 0.4, '口角上げ': 0.22 },           // 非常害羞
  surprised: { 'びっくり': 0.82, '眼角上': 0.12 },
  sad:       { '困る': 0.85, '口角下げ': 0.5, '下': 0.3 },
  serious:   { '真面目': 0.72, '口横狭め': 0.08 },
  annoyed:   { 'じと目': 0.8, '口角下げ': 0.25, '困る': 0.2 },             // 半眯眼(嗔怪)
  wink:      { 'ウィンク': 0.9, 'にこり': 0.6, '口角上げ': 0.5 },
  star:      { '星目': 0.82, 'にこり': 0.62, '口角上げ': 0.42 },           // 星星眼
  tehe:      { 'ウィンク右': 0.65, 'にやり': 0.28, 'にこり': 0.48 },       // 俏皮但不长时间吐舌
  moved:     { '下眼上': 0.5, '困る': 0.3, '口角上げ': 0.4, 'にこり': 0.4 }, // 感动
  think:     { '真面目': 0.42, '上': 0.22, '口横狭め': 0.1 },
  // —— 说完话后的自然余韵表情：一律睁眼、放松，用于双阶段表情切换 ——
  calm:        { 'にこり': 0.28, '口角上げ': 0.22 },                       // 淡淡微笑(默认余韵)
  warmSmile:   { 'にこり': 0.48, '口角上げ': 0.4, '下眼上': 0.06 },         // 温暖微笑(睁眼)
  softSad:     { '困る': 0.45, '口角下げ': 0.18, '下眼上': 0.15 },         // 柔和的心疼/不舍
  calmSerious: { '真面目': 0.4 },                                          // 放松的认真
  shyRest:     { '困る': 0.38, '口角上げ': 0.32, 'にこり': 0.2 },          // 害羞后的余韵(睁眼微笑)
};

// 姿势预设：骨骼 → 欧拉角偏移(弧度)，在"自然垂手"基础上叠加
// 情绪体态：以上半身俯仰 + 头部倾斜为主（安全、不穿模、转头幅度小以免甩发）
// 每项为 骨骼名 → [pitch 俯仰(正=低头/前倾), yaw 转头(小), roll 歪头]
const POSE = {
  stand:    {},
  bow:      { '上半身': [0.30, 0, 0], '首': [0.12, 0, 0], '頭': [0.15, 0, 0] },
  tilt:     { '頭': [0.02, 0.06, 0.10] },
  softTilt: { '頭': [0.02, 0.03, 0.07], '上半身': [0.01, 0, 0.01] },                 // 温柔·轻歪头
  lookAway: { '頭': [0.04, -0.18, -0.05], '首': [0, -0.07, 0] },                     // 害羞·侧头(转幅已收小)
  proud:    { '上半身': [-0.06, 0, 0], '頭': [-0.10, 0, 0] },                        // 得意·挺胸抬头
  shyDown:  { '頭': [0.16, -0.10, 0.06], '首': [0.06, 0, 0.02] },                    // 害羞·低头
  leanIn:   { '上半身': [0.07, 0, 0], '首': [-0.02, 0, 0], '頭': [-0.05, 0.03, 0.03] }, // 开心·前倾凑近
  recoil:   { '上半身': [-0.11, 0, 0], '首': [-0.04, 0, 0], '頭': [-0.05, 0, 0] },    // 惊讶·后仰
  droop:    { '上半身': [0.12, 0, 0.03], '首': [0.10, 0, 0], '頭': [0.13, 0, 0.04] }, // 难过·含胸低头
  headTilt: { '頭': [0.03, 0.05, 0.15], '首': [0, 0.02, 0.05] },                     // 思考/好奇·歪头
  lean:     { '上半身': [0.06, 0, 0], '頭': [0.04, 0.03, 0] },                       // 生气·前倾逼近
  pout:     { '頭': [0.06, -0.05, 0.10], '首': [0.03, 0, 0.03] },                    // 撒娇/嗔怪·歪头微低
  warmOpen: { '上半身': [0.035, 0, 0.008], '上半身2': [0.015, 0, 0], '頭': [0.015, 0.025, 0.055] }, // 温柔·放松迎接
  bright:   { '上半身': [-0.025, 0, 0], '上半身2': [-0.018, 0, 0], '頭': [-0.035, 0.025, 0.035] },   // 开心·轻快挺身
  thoughtful: { '上半身': [0.025, 0, -0.01], '首': [0.015, -0.02, 0.025], '頭': [0.045, -0.07, 0.09] }, // 思考·侧首
  reassure: { '上半身': [0.04, 0, 0], '首': [0.015, 0, 0], '頭': [0.025, 0.02, 0.025] },             // 认真·安抚确认
};

const BLINK = 'まばたき';
const MOUTH_A = 'あ';
const MOUTH_U = 'う';

export class Actor {
  constructor(mesh) {
    this.mesh = mesh;
    this.dict = mesh.morphTargetDictionary || {};
    this.inf = mesh.morphTargetInfluences;
    this.exprCur = new Float32Array(this.inf.length);
    this.exprTarget = new Float32Array(this.inf.length);
    this.time = 0;
    this.speaking = false;
    this.voiceActive = false;   // 由真实语音音量驱动口型
    this.voiceLevel = 0;
    this.voiceRound = 0;
    this.voiceWide = 0;
    this.lipVal = 0;
    this._talk = 0;             // 说话活跃度，驱动身体语言
    this.dancing = false;
    this.danceT = 0;
    this.lookWeight = 1; // 眼神注视镜头强度
    this.eyesAway = 0;   // 视线偏移(害羞侧目)
    this.interactionState = 'idle'; // idle | listening | thinking | speaking | settling
    this._stateAge = 0;
    this._gestureWait = 1.4 + Math.random();
    this._gestureType = 'none';
    this._gestureT = 0;
    this._gestureDur = 1;
    this._saccadeWait = 0.7;
    this._saccadeX = this._saccadeY = 0;
    this._saccadeTargetX = this._saccadeTargetY = 0;
    this.exprName = 'neutral';
    // 摄像头只提供低频目标；这里逐帧插值，避免识别帧率直接变成头部抖动。
    this.viewerTarget = { presence: 0, x: 0, y: 0, yaw: 0, pitch: 0, roll: 0 };
    this.viewerTrack = { presence: 0, x: 0, y: 0, yaw: 0, pitch: 0, roll: 0 };
    this.viewerLowLatency = false;
    this.viewerMode = 'off';
    this.viewerHeadFollow = 1;
    this.viewerHeadFollowTarget = 1;

    // 骨骼引用
    const g = (n) => mesh.skeleton.getBoneByName(n) || null;
    this.bones = {
      center: g('センター'), waist: g('腰'), upper: g('上半身'), upper2: g('上半身2'),
      neck: g('首'), head: g('頭'), eyeL: g('左目'), eyeR: g('右目'),
      shoulderL: g('左肩'), shoulderR: g('右肩'),
      armL: g('左腕'), armR: g('右腕'), elbL: g('左ひじ'), elbR: g('右ひじ'),
      wriL: g('左手首'), wriR: g('右手首'),
    };
    // 记录绑定姿态
    this.bind = new Map();
    for (const b of Object.values(this.bones)) {
      if (b) this.bind.set(b, { q: b.quaternion.clone(), p: b.position.clone() });
    }
    // 每根受控骨骼的姿势偏移(平滑插值)
    this.offsets = new Map();
    for (const b of Object.values(this.bones)) {
      if (b) this.offsets.set(b, { cur: new THREE.Quaternion(), target: new THREE.Quaternion() });
    }

    // 计算"手臂自然下垂"的静态偏移（从 A-pose 转成放松站姿）
    mesh.updateMatrixWorld(true);
    this.armsDown = new Map();
    this._computeArmDrop(this.bones.armL, this.bones.elbL, +1);
    this._computeArmDrop(this.bones.armR, this.bones.elbR, -1);
    this._computeForearm(this.bones.elbL, this.bones.wriL, +1);
    this._computeForearm(this.bones.elbR, this.bones.wriR, -1);
    // 张开手臂版本（共舞用）
    this.armsOpen = new Map();
    this._computeArmDrop(this.bones.armL, this.bones.elbL, +1, this.armsOpen, 0.72, -0.62, 0.18);
    this._computeArmDrop(this.bones.armR, this.bones.elbR, -1, this.armsOpen, 0.72, -0.62, 0.18);

    // 由舞台注入。姿势发生明显变化时短暂唤醒布料物理；
    // 平时允许 Ammo 让头发/裙摆进入休眠，避免永不停止的细颤。
    this.onMotion = null;

    this.setPose('stand', true);
    this.setExpression('neutral', true);
    this._nextBlink = 1.5;
    this._blinkT = -1;
  }

  // 把 armBone→elbow 的指向从绑定方向旋到目标方向，记录为本地预乘偏移
  _computeArmDrop(arm, elbow, side, store = this.armsDown, ox = 0.20, oy = -0.975, oz = 0.06) {
    if (!arm || !elbow) return;
    const a = new THREE.Vector3(), e = new THREE.Vector3();
    arm.getWorldPosition(a); elbow.getWorldPosition(e);
    const cur = e.sub(a).normalize();
    const want = new THREE.Vector3(side * Math.abs(ox), oy, oz).normalize();
    const rWorld = new THREE.Quaternion().setFromUnitVectors(cur, want);
    const pq = new THREE.Quaternion();
    arm.parent.getWorldQuaternion(pq);
    const local = pq.clone().invert().multiply(rWorld).multiply(pq);
    store.set(arm, local);
  }

  _computeForearm(elbow, wrist, side) {
    if (!elbow || !wrist) return;
    const a = new THREE.Vector3(), e = new THREE.Vector3();
    elbow.getWorldPosition(a); wrist.getWorldPosition(e);
    const cur = e.sub(a).normalize();
    const want = new THREE.Vector3(side * 0.13, -0.92, 0.34).normalize();
    const rWorld = new THREE.Quaternion().setFromUnitVectors(cur, want);
    const pq = new THREE.Quaternion();
    elbow.parent.getWorldQuaternion(pq);
    const local = pq.clone().invert().multiply(rWorld).multiply(pq);
    this.armsDown.set(elbow, local);
  }

  setExpression(name, instant = false) {
    const def = EXPR[name] || EXPR.neutral;
    this.exprName = EXPR[name] ? name : 'neutral';
    this.exprTarget.fill(0);
    for (const [morph, w] of Object.entries(def)) {
      const i = this.dict[morph];
      if (i !== undefined) this.exprTarget[i] = w;
    }
    this.eyesAway = (name === 'shy' || name === 'shy2') ? 0.6 : 0;
    if (instant) {
      this.exprCur.set(this.exprTarget);
      for (let i = 0; i < this.inf.length; i++) this.inf[i] = this.exprCur[i];
    }
  }

  setPose(name, instant = false) {
    const def = POSE[name] || POSE.stand;
    this.poseName = name;
    const e = new THREE.Euler(), q = new THREE.Quaternion();
    for (const [key, bone] of Object.entries(this.bones)) {
      if (!bone) continue;
      const o = this.offsets.get(bone);
      q.identity();
      // 姿势欧拉偏移
      const eul = def[bone.name];
      if (eul) { e.set(eul[0], eul[1], eul[2]); q.setFromEuler(e); }
      // 手臂垂放（除非在跳舞中动态处理）
      const drop = this.armsDown.get(bone);
      if (drop) q.multiply(drop);
      o.target.copy(q);
      if (instant) o.cur.copy(q);
    }
    if (name === 'lookAway' || name === 'shyDown') this.eyesAway = Math.max(this.eyesAway, 0.7);
    this.onMotion?.(instant ? 0.25 : 0.8);
  }

  speak(on) { this.speaking = on; }

  setInteractionState(name) {
    if (!['idle', 'listening', 'thinking', 'speaking', 'settling'].includes(name)) name = 'idle';
    if (name === this.interactionState) return;
    this.interactionState = name;
    this._stateAge = 0;
    this._gestureType = 'none';
    this._gestureT = 0;
    this._gestureWait = name === 'speaking' ? 0.35 + Math.random() * 0.65 : 1.2 + Math.random() * 1.4;
  }

  setViewerTracking(pose) {
    const visible = !!(pose?.active && pose?.visible && !pose?.calibrating);
    this.viewerTarget.presence = visible ? 1 : 0;
    for (const key of ['x', 'y', 'yaw', 'pitch', 'roll']) {
      this.viewerTarget[key] = visible ? THREE.MathUtils.clamp(Number(pose[key]) || 0, -1, 1) : 0;
    }
  }

  setViewerMode(mode) {
    // 兼容旧布尔调用；增强全息时减少头部反向跟随，避免抵消观察者看到的侧面变化。
    if (typeof mode === 'boolean') mode = mode ? 'holographic' : 'off';
    this.viewerMode = ['tracking', 'holographic'].includes(mode) ? mode : 'off';
    this.viewerLowLatency = this.viewerMode !== 'off';
    this.viewerHeadFollowTarget = this.viewerMode === 'holographic' ? 0.28 : 1;
  }

  // 真实语音口型：level 0..1
  setVoiceLevel(v, shape = null) {
    this.voiceActive = true;
    this.voiceLevel = v;
    if (shape) {
      this.voiceRound = shape.round || 0;
      this.voiceWide = shape.wide || 0;
    }
  }
  clearVoice() {
    this.voiceActive = false; this.voiceLevel = 0;
    this.voiceRound = 0; this.voiceWide = 0;
  }

  dance(on) {
    this.dancing = on;
    if (on) this.danceT = 0;
    else this.setPose(this.poseName || 'stand');
    this.onMotion?.(on ? 1.5 : 0.8);
  }

  pat() {
    // 被摸头的小反应：头轻轻缩一下
    const h = this.bones.head;
    if (!h) return;
    const o = this.offsets.get(h);
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0.12, 0, 0.06));
    o.cur.multiply(q);
    this.onMotion?.(0.7);
  }

  update(dt, camera) {
    this.time += dt;
    const t = this.time;
    this._stateAge += dt;
    if (this.interactionState === 'settling' && this._stateAge > 1.45) this.setInteractionState('listening');
    const state = (this.voiceActive || this.speaking) ? 'speaking' : this.interactionState;

    const viewerRate = this.viewerTarget.presence
      ? (this.viewerLowLatency ? 10.5 : 5.5)
      : (this.viewerLowLatency ? 3.2 : 2.4);
    const viewerK = 1 - Math.exp(-dt * viewerRate);
    for (const key of ['presence', 'x', 'y', 'yaw', 'pitch', 'roll']) {
      this.viewerTrack[key] += (this.viewerTarget[key] - this.viewerTrack[key]) * viewerK;
    }
    this.viewerHeadFollow += (this.viewerHeadFollowTarget - this.viewerHeadFollow)
      * (1 - Math.exp(-dt * 4.5));
    const viewer = this.viewerTrack;
    const headFollow = this.viewerHeadFollow;
    const viewerYaw = THREE.MathUtils.clamp((viewer.x * 0.058 + viewer.yaw * 0.032) * viewer.presence, -0.082, 0.082) * headFollow;
    const viewerPitch = THREE.MathUtils.clamp((-viewer.y * 0.040 + viewer.pitch * 0.024) * viewer.presence, -0.060, 0.060) * headFollow;
    const viewerRoll = THREE.MathUtils.clamp(viewer.roll * 0.026 * viewer.presence, -0.026, 0.026) * headFollow;

    // ---- 表情插值（放慢，让表情柔和地淡入淡出，不生硬切换）----
    const k = 1 - Math.exp(-dt * 4.5);
    for (let i = 0; i < this.inf.length; i++) {
      this.exprCur[i] += (this.exprTarget[i] - this.exprCur[i]) * k;
      this.inf[i] = this.exprCur[i];
    }

    // ---- 眼睛随"笑意"联动：默认柔和半睁(不瞪)，笑得越开眼睛越弯(笑眼)，惊讶/星星眼时睁大 ----
    const iNagomi = this.dict['なごみ'];
    if (iNagomi !== undefined) {
      const wide = (this.exprCur[this.dict['びっくり']] || 0) > 0.15
        || (this.exprCur[this.dict['星目']] || 0) > 0.15;
      const smile = (this.exprCur[this.dict['にこり']] || 0) * 0.35 + (this.exprCur[this.dict['喜び']] || 0) * 0.4;
      const softTarget = wide ? 0 : 0.18 + Math.min(0.28, smile); // 柔和半睁；再开心也不长时间全闭眼
      this._eyeSoft = (this._eyeSoft ?? 0.18) + (softTarget - (this._eyeSoft ?? 0.18)) * (1 - Math.exp(-dt * 5));
      this.inf[iNagomi] = Math.max(this.inf[iNagomi], this._eyeSoft);
    }

    // ---- 眨眼（眼睛已闭合的表情下跳过）----
    const iBlink = this.dict[BLINK];
    if (iBlink !== undefined) {
      const eyesClosed = (this.exprTarget[this.dict['笑い']] || 0) > 0.5
        || (this.exprTarget[this.dict['なごみ']] || 0) > 0.5;
      this._nextBlink -= dt;
      if (this._nextBlink <= 0 && this._blinkT < 0 && !eyesClosed) {
        this._blinkT = 0;
        this._nextBlink = 1.8 + Math.random() * 3.5;
        this._doubleBlink = Math.random() < 0.2;
      }
      if (this._blinkT >= 0) {
        this._blinkT += dt;
        const d = 0.15;
        let v = this._blinkT < d ? Math.sin((this._blinkT / d) * Math.PI) : 0;
        if (this._blinkT >= d) {
          if (this._doubleBlink) { this._doubleBlink = false; this._blinkT = -1; this._nextBlink = 0.18; }
          else this._blinkT = -1;
        }
        this.inf[iBlink] = Math.max(this.inf[iBlink], v);
      }
    }

    // ---- 口型：真实语音包络优先，其次打字机时的程序化开合 ----
    let target = 0;
    let voicing = false;
    if (this.voiceActive) {
      target = Math.min(0.9, this.voiceLevel * 1.1); // voiceLevel 已是平滑包络
      voicing = this.voiceLevel > 0.05;
    } else if (this.speaking) {
      target = 0.12 + 0.20 * (0.5 + 0.5 * Math.sin(t * 8.5));
      voicing = true;
    }
    // attack 快、release 慢：张嘴利落、闭嘴柔和，不机械跳动
    const lk = 1 - Math.exp(-dt * (target > this.lipVal ? 19 : 11));
    this.lipVal += (target - this.lipVal) * lk;
    const v = this.lipVal;
    const iA = this.dict[MOUTH_A], iU = this.dict[MOUTH_U], iI = this.dict['い'];
    const openA = v * (0.92 - this.voiceRound * 0.18 - this.voiceWide * 0.12);
    if (iA !== undefined) this.inf[iA] = Math.max(this.inf[iA], openA);
    // 真实语音时用频谱缓慢改变圆唇/扁唇；打字机仍保持非常轻的通用口型。
    if (voicing) {
      const wide = this.voiceActive ? this.voiceWide : 0.22;
      const round = this.voiceActive ? this.voiceRound : 0.18;
      if (iI !== undefined) this.inf[iI] = Math.max(this.inf[iI], v * (0.08 + wide * 0.25));
      if (iU !== undefined) this.inf[iU] = Math.max(this.inf[iU], v * (0.08 + round * 0.28));
    }

    // ---- 共舞：手臂开合 + 身体摇曳 + 起手旋转一周 ----
    if (this.dancing) {
      this.danceT += dt;
      const dT = this.danceT;
      const spin = dT < 2.6 ? this._ease(dT / 2.6) * Math.PI * 2 : Math.PI * 2;
      this.mesh.rotation.y = spin + Math.sin(Math.max(0, dT - 2.6) * 0.7) * 0.45;
      const open = 0.5 + 0.5 * Math.sin(dT * 1.5); // 0..1 开合
      for (const [arm, openQ] of this.armsOpen) {
        const downQ = this.armsDown.get(arm);
        const o = this.offsets.get(arm);
        if (downQ && o) o.target.copy(downQ).slerp(openQ, 0.35 + 0.65 * open);
      }
      const h = this.bones.head;
      if (h) {
        const o = this.offsets.get(h);
        o.target.setFromEuler(new THREE.Euler(0.03, 0, Math.sin(dT * 1.5 + 1) * 0.12));
      }
    } else if (Math.abs(this.mesh.rotation.y) > 0.001) {
      this.mesh.rotation.y *= Math.exp(-dt * 3);
    }

    // ---- 一次性互动动作：有停顿、有起落，不再按固定频率永远循环 ----
    const talking = this.voiceActive || this.speaking;
    const talkTarget = talking ? (this.voiceActive ? 0.42 + this.voiceLevel * 0.38 : 0.48) : 0;
    this._talk += (talkTarget - this._talk) * (1 - Math.exp(-dt * 5));
    const g = Math.min(0.82, this._talk);

    if (this._gestureType === 'none') {
      this._gestureWait -= dt;
      if (this._gestureWait <= 0) {
        let choices = [];
        if (state === 'speaking') {
          if (['happy', 'star'].includes(this.exprName))
            choices = ['brightNod', 'brightNod', 'welcome', 'explainL', 'explainR'];
          else if (['shy', 'shy2'].includes(this.exprName))
            choices = ['shySway', 'slowNod', 'lookSide', 'handL'];
          else if (['serious', 'think'].includes(this.exprName))
            choices = ['firmNod', 'explainR', 'explainL', 'ponder'];
          else if (['annoyed', 'tehe', 'wink'].includes(this.exprName))
            choices = ['playfulShake', 'tilt', 'explainL', 'explainR'];
          else if (['sad', 'moved'].includes(this.exprName))
            choices = ['slowNod', 'shySway', 'handL', 'handR'];
          else
            choices = ['nod', 'nod', 'tilt', 'lean', 'handL', 'handR', 'explainL', 'explainR', 'welcome'];
        } else if (state === 'thinking') choices = ['thinkTilt', 'lookSide', 'ponder'];
        else if (state === 'listening') choices = ['listenNod', 'listenNod', 'softTilt', 'slowNod'];
        if (choices.length) {
          this._gestureType = choices[Math.floor(Math.random() * choices.length)];
          this._gestureT = 0;
          const slow = ['shySway', 'slowNod', 'welcome', 'ponder'].includes(this._gestureType);
          this._gestureDur = (slow ? 1.15 : 0.78) + Math.random() * (slow ? 0.65 : 0.58);
        } else this._gestureWait = 2 + Math.random() * 3;
      }
    } else {
      this._gestureT += dt;
      if (this._gestureT >= this._gestureDur) {
        this._gestureType = 'none';
        this._gestureT = 0;
        this._gestureWait = state === 'speaking'
          ? 1.25 + Math.random() * 2.4
          : (state === 'listening' ? 3.8 + Math.random() * 4.5 : 2.2 + Math.random() * 3.2);
      }
    }
    const phase = this._gestureType === 'none' ? 0 : THREE.MathUtils.clamp(this._gestureT / this._gestureDur, 0, 1);
    const pulse = Math.pow(Math.sin(phase * Math.PI), 2);
    const doublePulse = Math.pow(Math.sin(phase * Math.PI * 2), 2) * Math.sin(phase * Math.PI);
    const signedWave = Math.sin(phase * Math.PI * 2) * Math.sin(phase * Math.PI);
    const one = (name) => this._gestureType === name ? pulse : 0;
    const nodG = one('nod') * 0.038 + one('listenNod') * 0.026
      + one('firmNod') * 0.045 + one('slowNod') * 0.026
      + (this._gestureType === 'brightNod' ? doublePulse * 0.032 : 0);
    const tiltG = one('tilt') * 0.026 + one('softTilt') * 0.018
      + one('thinkTilt') * 0.032 + one('ponder') * 0.036;
    const turnG = one('lookSide') * -0.032 + one('ponder') * -0.026
      + (this._gestureType === 'playfulShake' ? signedWave * 0.042 : 0);
    const leanG = one('lean') * 0.018 + one('welcome') * 0.012;
    const swayG = this._gestureType === 'shySway' ? signedWave * 0.012 : 0;
    const brightG = this._gestureType === 'brightNod' ? pulse : 0;
    const explainL = one('explainL') * Math.max(0.48, g);
    const explainR = one('explainR') * Math.max(0.48, g);
    const welcome = one('welcome') * Math.max(0.42, g * 0.82);
    const handL = one('handL') * g + explainL * 1.25 + welcome * 0.72;
    const handR = one('handR') * g + explainR * 1.25 + welcome * 0.72;
    const explainTurn = explainL - explainR;

    // 极小的随机扫视；每次停留一会儿再换目标，避免眼球沿正弦轨迹来回摆。
    this._saccadeWait -= dt;
    if (this._saccadeWait <= 0) {
      const thinkingX = state === 'thinking' ? -0.045 : 0;
      this._saccadeTargetX = thinkingX + (Math.random() - 0.5) * (state === 'speaking' ? 0.032 : 0.022);
      this._saccadeTargetY = (state === 'thinking' ? 0.018 : 0) + (Math.random() - 0.5) * 0.014;
      this._saccadeWait = state === 'speaking' ? 1.1 + Math.random() * 2.2 : 2 + Math.random() * 3.3;
    }
    const sk = 1 - Math.exp(-dt * 5.2);
    this._saccadeX += (this._saccadeTargetX - this._saccadeX) * sk;
    this._saccadeY += (this._saccadeTargetY - this._saccadeY) * sk;

    // ---- 姿势插值 + 呼吸 + 一次性手势 ----
    const pk = 1 - Math.exp(-dt * 4); // 姿势切换插值(稍放慢，让头发跟得上、切姿势时少甩)
    const q = new THREE.Quaternion();
    const e = new THREE.Euler();
    for (const [bone, o] of this.offsets) {
      o.cur.slerp(o.target, pk);
      const bind = this.bind.get(bone);
      bone.quaternion.copy(o.cur).multiply(bind.q);

      if (bone === this.bones.upper) {
        const settle = state === 'settling' ? 0.009 * Math.sin(Math.min(1, this._stateAge / 1.2) * Math.PI) : 0;
        e.set(0.013 * Math.sin(t * 1.08) + leanG + settle - brightG * 0.012,
          explainTurn * 0.014,
          0.003 * Math.sin(t * 0.54) + swayG + explainTurn * 0.008);
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if (bone === this.bones.upper2) {
        e.set(leanG * 0.5 - brightG * 0.008, 0, tiltG * 0.18 - swayG * 0.35);
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if (bone === this.bones.neck && !this.dancing) {
        e.set(nodG * 0.30 + viewerPitch * 0.28,
          turnG * 0.28 + viewerYaw * 0.30,
          tiltG * 0.28 + viewerRoll * 0.25);
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if (bone === this.bones.head && !this.dancing) {
        const attentive = state === 'listening' ? -0.006 : (state === 'thinking' ? 0.012 : 0);
        e.set(0.005 * Math.sin(t * 1.08 + 0.9) + nodG + attentive + viewerPitch,
          turnG + viewerYaw,
          tiltG + viewerRoll);
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if ((bone === this.bones.armL || bone === this.bones.armR) && !this.dancing) {
        const isLeft = bone === this.bones.armL;
        const fwd = isLeft ? handL * 0.055 : handR * 0.055;
        const explain = isLeft ? explainL : explainR;
        const outward = (isLeft ? 1 : -1) * (explain * 0.12 + welcome * 0.065);
        e.set(-fwd, 0, outward); // 向前并向外展开；不朝躯干内侧旋转，避免衣袖穿模
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if ((bone === this.bones.elbL || bone === this.bones.elbR) && !this.dancing) {
        const isLeft = bone === this.bones.elbL;
        const fwd = isLeft ? handL * 0.035 : handR * 0.035;
        const explain = isLeft ? explainL : explainR;
        const outward = (isLeft ? 1 : -1) * (explain * 0.045 + welcome * 0.022);
        e.set(-fwd, 0, outward);
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if ((bone === this.bones.wriL || bone === this.bones.wriR) && !this.dancing) {
        const isLeft = bone === this.bones.wriL;
        const explain = isLeft ? explainL : explainR;
        const roll = (isLeft ? 1 : -1) * (explain * 0.10 + welcome * 0.055);
        e.set(-explain * 0.018, 0, roll);
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      } else if ((bone === this.bones.shoulderL || bone === this.bones.shoulderR) && !this.dancing) {
        const isLeft = bone === this.bones.shoulderL;
        const follow = isLeft ? explainL : explainR;
        e.set(-follow * 0.018, 0, (isLeft ? 1 : -1) * (follow * 0.018 + welcome * 0.012));
        q.setFromEuler(e); bone.quaternion.premultiply(q);
      }
    }
    // 重心只做呼吸浮动；取消持续左右移重心，避免裙摆被反复激发。
    const c = this.bones.center;
    if (c) {
      const bind = this.bind.get(c);
      c.position.y = bind.p.y + 0.038 * Math.sin(t * 1.08) + brightG * 0.018;
      c.position.x = bind.p.x;
    }

    // ---- 视线追随镜头 ----
    const { head, eyeL, eyeR } = this.bones;
    if (head && (eyeL || eyeR) && camera) {
      const hp = new THREE.Vector3();
      head.getWorldPosition(hp);
      const dir = new THREE.Vector3().subVectors(camera.position, hp).normalize();
      // 模型面向 +z：yaw 从 dir.x, pitch 从 dir.y
      let yaw = Math.atan2(dir.x, dir.z);
      let pitch = -Math.asin(THREE.MathUtils.clamp(dir.y, -1, 1));
      yaw = THREE.MathUtils.clamp(yaw, -0.16, 0.16) * this.lookWeight;
      pitch = THREE.MathUtils.clamp(pitch + 0.04, -0.10, 0.10) * this.lookWeight;
      yaw += this.eyesAway * -0.14; // 害羞时视线偏开
      yaw += this._saccadeX;
      pitch += this._saccadeY;
      const eq = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0));
      for (const eye of [eyeL, eyeR]) {
        if (!eye) continue;
        const bind = this.bind.get(eye);
        if (bind) eye.quaternion.copy(eq).multiply(bind.q);
      }
    }
  }

  _ease(x) { return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2; }

  headScreenPos(camera, w, h) {
    const b = this.bones.head;
    if (!b) return null;
    const v = new THREE.Vector3();
    b.getWorldPosition(v);
    v.project(camera);
    return { x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h };
  }
}
