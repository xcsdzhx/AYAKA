// 《雪霁初逢 · 神里绫华篇》主程序
import * as THREE from 'three';
import { MMDLoader } from 'three/addons/loaders/MMDLoader.js';
import { MMDAnimationHelper } from 'three/addons/animation/MMDAnimationHelper.js';
import { TGALoader } from 'three/addons/loaders/TGALoader.js';
import { OutlineEffect } from 'three/addons/effects/OutlineEffect.js';
import { Actor } from './actor.js';
import { DemoActor } from './demo-actor.js';
import { SnowFX, Fireworks, AudioFX } from './fx.js';
import { Engine } from './engine.js';
import { FaceTracking } from './face-tracker.js';

// ---------- 渲染器 / 场景 ----------
const canvas = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
const NORMAL_PIXEL_RATIO = Math.min(devicePixelRatio, 1.5);
const BASE_CAMERA_FOV = 30;
// 默认屏幕尺寸为 34 × 22 cm。窗口未铺满屏幕时会按 viewport 宽度缩放。
const DISPLAY_METERS = Object.freeze({ width: 0.34, height: 0.22 });
let ttsRenderBudget = false;
let gpuAllocation = { enabled: true, ttsShare: 45 };
let renderFPS = 0;
let lastRenderTime = 0;
function applyGPUAllocation() {
  const sharing = ttsRenderBudget && gpuAllocation.enabled;
  const voiceWeight = (gpuAllocation.ttsShare - 20) / 60;
  const ratio = sharing ? Math.min(devicePixelRatio, 1.35 - voiceWeight * 0.55) : NORMAL_PIXEL_RATIO;
  renderFPS = sharing ? Math.round(60 - voiceWeight * 30) : 0;
  if (Math.abs(renderer.getPixelRatio() - ratio) > .001) renderer.setPixelRatio(ratio);
  faceTracking.setSuspended('tts', sharing);
  lastRenderTime = 0;
}
renderer.setPixelRatio(NORMAL_PIXEL_RATIO);
renderer.setSize(innerWidth, innerHeight);

const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0xdfeeff, 40, 130);

const camera = new THREE.PerspectiveCamera(BASE_CAMERA_FOV, innerWidth / innerHeight, 0.5, 400);
camera.position.set(0, 10, 40);

// ---------- 灯光（随氛围变化） ----------
const hemi = new THREE.HemisphereLight(0xffffff, 0xaabbd4, 1.05);
scene.add(hemi);
const key = new THREE.DirectionalLight(0xfff2e0, 1.25);
key.position.set(-8, 22, 18);
scene.add(key);
const rim = new THREE.DirectionalLight(0xbfd9ff, 0.5);
rim.position.set(10, 14, -14);
scene.add(rim);
const lanternL = new THREE.PointLight(0xffb060, 0, 45, 1.6);
lanternL.position.set(-8.5, 4.6, -7);
scene.add(lanternL);
const lanternR = lanternL.clone();
lanternR.position.set(8.5, 4.6, -7);
scene.add(lanternR);

// ---------- 地面 / 布景 ----------
const ground = new THREE.Mesh(
  new THREE.CircleGeometry(90, 48),
  new THREE.MeshLambertMaterial({ color: 0xf2f6fc })
);
ground.rotation.x = -Math.PI / 2;
scene.add(ground);

// 脚下柔和阴影
{
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(64, 64, 6, 64, 64, 62);
  grd.addColorStop(0, 'rgba(70,90,120,0.35)');
  grd.addColorStop(1, 'rgba(70,90,120,0)');
  g.fillStyle = grd; g.fillRect(0, 0, 128, 128);
  const shadow = new THREE.Mesh(
    new THREE.PlaneGeometry(9, 9),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false })
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.02;
  scene.add(shadow);
}

// 石灯笼 ×2
function makeLantern(x) {
  const g = new THREE.Group();
  const mat = new THREE.MeshToonMaterial({ color: 0x9aa3b0 });
  const add = (geo, y) => { const m = new THREE.Mesh(geo, mat); m.position.y = y; g.add(m); return m; };
  add(new THREE.CylinderGeometry(0.9, 1.2, 0.8, 6), 0.4);
  add(new THREE.CylinderGeometry(0.35, 0.45, 2.6, 6), 2.0);
  add(new THREE.BoxGeometry(1.7, 1.2, 1.7), 4.0);
  const light = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.9, 1.2),
    new THREE.MeshBasicMaterial({ color: 0xfff1cc }));
  light.position.y = 4.0; g.add(light);
  add(new THREE.ConeGeometry(1.6, 1.0, 4), 5.0);
  const snowCap = new THREE.Mesh(new THREE.ConeGeometry(1.65, 0.35, 4),
    new THREE.MeshLambertMaterial({ color: 0xffffff }));
  snowCap.position.y = 5.45; g.add(snowCap);
  g.position.set(x, 0, -7);
  scene.add(g);
  return light.material;
}
const lampMatL = makeLantern(-8.5);
const lampMatR = makeLantern(8.5);

// 樱花树（春樱场景）
function makeSakuraTree() {
  const g = new THREE.Group();
  const bark = new THREE.MeshToonMaterial({ color: 0x6b4a3f });
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.85, 8, 7), bark);
  trunk.position.y = 4; trunk.rotation.z = 0.12;
  g.add(trunk);
  const branch = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.34, 4.5, 6), bark);
  branch.position.set(1.6, 7.6, 0); branch.rotation.z = -0.9;
  g.add(branch);
  const bloom = new THREE.MeshToonMaterial({ color: 0xffb8d0 });
  const bloom2 = new THREE.MeshToonMaterial({ color: 0xffcfdf });
  const blobs = [
    [0, 10.2, 0, 3.4], [2.8, 9.2, 0.6, 2.6], [-2.6, 9.0, -0.4, 2.4],
    [1.2, 11.4, -1.0, 2.2], [-1.0, 10.8, 1.4, 2.0], [3.8, 7.8, -0.8, 1.7],
  ];
  blobs.forEach(([x, y, z, r], i) => {
    const b = new THREE.Mesh(new THREE.IcosahedronGeometry(r, 1), i % 2 ? bloom2 : bloom);
    b.position.set(x, y, z);
    b.scale.y = 0.75;
    g.add(b);
  });
  // 树下花瓣地毯
  const carpet = new THREE.Mesh(
    new THREE.CircleGeometry(5.5, 24),
    new THREE.MeshLambertMaterial({ color: 0xffd9e6, transparent: true, opacity: 0.85 })
  );
  carpet.rotation.x = -Math.PI / 2; carpet.position.y = 0.03;
  g.add(carpet);
  g.position.set(-12, 0, -10);
  g.visible = false;
  scene.add(g);
  return g;
}
const sakuraTree = makeSakuraTree();

// 明月（雪夜场景）
function makeMoon() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g2 = c.getContext('2d');
  const grd = g2.createRadialGradient(64, 64, 8, 64, 64, 62);
  grd.addColorStop(0, 'rgba(255,250,225,1)');
  grd.addColorStop(0.28, 'rgba(255,244,200,0.95)');
  grd.addColorStop(0.45, 'rgba(255,240,190,0.35)');
  grd.addColorStop(1, 'rgba(255,240,190,0)');
  g2.fillStyle = grd; g2.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const moon = new THREE.Sprite(new THREE.SpriteMaterial({
    map: tex, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending,
  }));
  moon.scale.setScalar(26);
  moon.position.set(30, 40, -90);
  moon.visible = false;
  scene.add(moon);
  return moon;
}
const moon = makeMoon();

// ---------- 特效 ----------
const snow = new SnowFX(scene);
const fireworks = new Fireworks(scene);
const audio = new AudioFX();
fireworks.onFlash = () => {
  const f = document.getElementById('flash');
  f.style.opacity = 0.35;
  setTimeout(() => (f.style.opacity = 0), 120);
  audio.fireworkBoom();
};

// ---------- 氛围 ----------
const MOODS = {
  day:      { fog: 0xdfeeff, hemi: [0xffffff, 0xaabbd4, 1.05], key: [0xfff2e0, 1.25], rim: 0.5, lantern: 0, lamp: 0xfff1cc },
  spring:   { fog: 0xffe8f0, hemi: [0xfff6f8, 0xc4d8b8, 1.1], key: [0xfff0dc, 1.3], rim: 0.45, lantern: 0, lamp: 0xfff1cc },
  dusk:     { fog: 0xe8c4a8, hemi: [0xffd9b0, 0x8a7a9a, 0.75], key: [0xffb070, 1.1], rim: 0.35, lantern: 0.4, lamp: 0xffe2b0 },
  festival: { fog: 0x2a2440, hemi: [0x8f7fb8, 0x40365a, 0.5], key: [0xffb070, 0.75], rim: 0.5, lantern: 2.6, lamp: 0xffc060 },
  night:    { fog: 0x1a2440, hemi: [0x9fb4e8, 0x2a3450, 0.55], key: [0xbfd4ff, 0.7], rim: 0.6, lantern: 1.4, lamp: 0xffd9a0 },
};
let moodTween = null;
function setMood(name) {
  const m = MOODS[name] || MOODS.day;
  document.querySelectorAll('#sky > div').forEach((d) => {
    d.style.opacity = d.classList.contains('sky-' + name) ? 1 : 0;
  });
  const from = {
    fog: scene.fog.color.clone(), hemi: hemi.color.clone(), hemiG: hemi.groundColor.clone(), hemiI: hemi.intensity,
    key: key.color.clone(), keyI: key.intensity, rimI: rim.intensity, lan: lanternL.intensity,
  };
  const to = {
    fog: new THREE.Color(m.fog), hemi: new THREE.Color(m.hemi[0]), hemiG: new THREE.Color(m.hemi[1]), hemiI: m.hemi[2],
    key: new THREE.Color(m.key[0]), keyI: m.key[1], rimI: m.rim, lan: m.lantern,
  };
  lampMatL.color.set(m.lamp); lampMatR.color.set(m.lamp);
  let t = 0;
  moodTween = (dt) => {
    t = Math.min(1, t + dt / 2.2);
    const e = t * t * (3 - 2 * t);
    scene.fog.color.lerpColors(from.fog, to.fog, e);
    hemi.color.lerpColors(from.hemi, to.hemi, e);
    hemi.groundColor.lerpColors(from.hemiG, to.hemiG, e);
    hemi.intensity = from.hemiI + (to.hemiI - from.hemiI) * e;
    key.color.lerpColors(from.key, to.key, e);
    key.intensity = from.keyI + (to.keyI - from.keyI) * e;
    rim.intensity = from.rimI + (to.rimI - from.rimI) * e;
    lanternL.intensity = lanternR.intensity = from.lan + (to.lan - from.lan) * e;
    if (t >= 1) moodTween = null;
  };
}

// ---------- 镜头导演 ----------
class CameraDirector {
  constructor() {
    this.presets = {};
    this.cur = { pos: new THREE.Vector3(0, 10, 42), tgt: new THREE.Vector3(0, 9, 0) };
    this.goal = { pos: this.cur.pos.clone(), tgt: this.cur.tgt.clone() };
    this.orbit = false;
    this.orbitAngle = 0;
    this.mouse = { x: 0, y: 0 };
    this.faceTarget = { presence: 0, x: 0, y: 0, z: 0 };
    this.faceTrack = { presence: 0, x: 0, y: 0, z: 0 };
    this.metricTarget = { presence: 0, x: 0, y: 0, z: 0.60, neutralZ: 0.60 };
    this.metricTrack = { presence: 0, x: 0, y: 0, z: 0.60, neutralZ: 0.60 };
    this.trackingTarget = 0;
    this.trackingMix = 0;
    this.holographicTarget = 0;
    this.holographicMix = 0;
    this.inspectionTarget = 0;
    this.inspectionMix = 0;
    this.inspectionYaw = 0;
    this.inspectionPitch = 0;
    this.inspectionRadiusScale = 1;
    this._inspectionDragging = false;
    this._inspectionPointer = null;
    this.lookTarget = new THREE.Vector3();
    this._legacyPos = new THREE.Vector3();
    this._legacyLook = new THREE.Vector3();
    this._physicalPos = new THREE.Vector3();
    this._screenCenter = new THREE.Vector3();
    this._inspectionPos = new THREE.Vector3();
    this._inspectionOffset = new THREE.Vector3();
    this._inspectionDir = new THREE.Vector3();
    this.inspectionCenter = new THREE.Vector3(0, 8.5, 0);
    this.inspectionBaseRadius = 38;
    this._normal = new THREE.Vector3();
    this._right = new THREE.Vector3();
    this._up = new THREE.Vector3();
    this._viewDir = new THREE.Vector3();
    this._physicalDir = new THREE.Vector3();
    this._worldUp = new THREE.Vector3(0, 1, 0);
    this.physicalView = {
      active: false, mode: 'off', distanceMeters: 0.60, virtualDistanceMeters: 0.60,
      xMeters: 0, yMeters: 0, effectiveXMeters: 0, effectiveYMeters: 0,
      yawDegrees: 0, pitchDegrees: 0, screenWidthMeters: DISPLAY_METERS.width,
      screenHeightMeters: DISPLAY_METERS.height, parallaxGainX: 1,
      parallaxGainY: 1, depthGain: 1, zoomFactor: 1, windowDepthWorld: 0,
    };
    addEventListener('mousemove', (e) => {
      this.mouse.x = (e.clientX / innerWidth - 0.5) * 2;
      this.mouse.y = (e.clientY / innerHeight - 0.5) * 2;
    });
    canvas.addEventListener('pointerdown', (event) => {
      if (!this.inspection) return;
      this._inspectionDragging = true;
      this._inspectionPointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
      canvas.setPointerCapture?.(event.pointerId);
      event.preventDefault();
      event.stopImmediatePropagation();
    }, true);
    canvas.addEventListener('pointermove', (event) => {
      if (!this._inspectionDragging || event.pointerId !== this._inspectionPointer?.id) return;
      const dx = event.clientX - this._inspectionPointer.x;
      const dy = event.clientY - this._inspectionPointer.y;
      this._inspectionPointer.x = event.clientX;
      this._inspectionPointer.y = event.clientY;
      this.inspectionYaw -= dx * 0.008;
      this.inspectionPitch = THREE.MathUtils.clamp(this.inspectionPitch + dy * 0.006, -1.36, 1.36);
      event.preventDefault();
      event.stopImmediatePropagation();
    }, true);
    const endInspectionDrag = (event) => {
      if (event.pointerId !== this._inspectionPointer?.id) return;
      this._inspectionDragging = false;
      this._inspectionPointer = null;
      event.stopImmediatePropagation();
    };
    canvas.addEventListener('pointerup', endInspectionDrag, true);
    canvas.addEventListener('pointercancel', endInspectionDrag, true);
    canvas.addEventListener('wheel', (event) => {
      if (!this.inspection) return;
      this.inspectionRadiusScale = THREE.MathUtils.clamp(
        this.inspectionRadiusScale * Math.exp(event.deltaY * 0.0009), 0.58, 1.75,
      );
      event.preventDefault();
      event.stopImmediatePropagation();
    }, { passive: false, capture: true });
  }
  computePresets(headY, { closeScale = 1, titleDistance = 38 } = {}) {
    const H = headY;
    this.presets = {
      title: { pos: [10, H * 0.60, titleDistance], tgt: [-4.5, H * 0.55, 0] },
      full:  { pos: [0, H * 0.58, 42], tgt: [0, H * 0.52, 0] },
      mid:   { pos: [0, H * 0.82, 24], tgt: [0, H * 0.78, 0] },
      bust:  { pos: [0, H * 0.95, 14.5 * closeScale], tgt: [0, H * 0.94, 0] },
      face:  { pos: [1.6, H * 1.0, 8.2 * closeScale], tgt: [0, H * 1.0, 0] },
      side:  { pos: [8, H * 0.9, 13 * closeScale], tgt: [0, H * 0.9, 0] },
    };
    this.headY = H;
    this.inspectionCenter.set(0, H * 0.50, 0);
    this.inspectionBaseRadius = Math.max(36, H * 2.55);
  }
  to(name) {
    if (name === 'orbit') { this.orbit = true; this.orbitAngle = Math.atan2(this.cur.pos.x, this.cur.pos.z); return; }
    this.orbit = false;
    const p = this.presets[name];
    if (!p) return;
    this.goal.pos.set(...p.pos);
    this.goal.tgt.set(...p.tgt);
  }
  setFaceTracking(pose) {
    const visible = !!(pose?.active && pose?.visible && !pose?.calibrating);
    this.faceTarget.presence = visible ? 1 : 0;
    for (const key of ['x', 'y', 'z']) {
      this.faceTarget[key] = visible ? THREE.MathUtils.clamp(Number(pose[key]) || 0, -1, 1) : 0;
    }
    const metric = pose?.viewerMeters;
    const metricVisible = visible
      && Number.isFinite(metric?.x) && Number.isFinite(metric?.y)
      && Number.isFinite(metric?.z) && Number.isFinite(metric?.neutralZ);
    this.metricTarget.presence = metricVisible ? 1 : 0;
    if (metricVisible) {
      this.metricTarget.x = THREE.MathUtils.clamp(metric.x, -0.32, 0.32);
      this.metricTarget.y = THREE.MathUtils.clamp(metric.y, -0.24, 0.24);
      this.metricTarget.z = THREE.MathUtils.clamp(metric.z, 0.25, 1.60);
      this.metricTarget.neutralZ = THREE.MathUtils.clamp(metric.neutralZ, 0.25, 1.60);
    } else {
      this.metricTarget.x = 0;
      this.metricTarget.y = 0;
      this.metricTarget.z = this.metricTarget.neutralZ;
    }
  }
  setHolographic(enabled) {
    this.holographicTarget = enabled ? 1 : 0;
    return !!enabled;
  }
  setPhysicalTracking(enabled) {
    this.trackingTarget = enabled ? 1 : 0;
    if (!enabled) this.setHolographic(false);
    return !!enabled;
  }
  get holographic() { return this.holographicTarget > 0.5; }
  setInspection(enabled) {
    const active = !!enabled;
    if (active && !this.inspection) {
      this.inspectionCenter.set(this.cur.tgt.x, this.headY * 0.50, this.cur.tgt.z);
      const offset = this.cur.pos.clone().sub(this.inspectionCenter);
      const radius = Math.max(1, offset.length());
      this.inspectionYaw = Math.atan2(offset.x, offset.z);
      this.inspectionPitch = Math.asin(THREE.MathUtils.clamp(offset.y / radius, -1, 1));
      this.inspectionRadiusScale = 1;
    }
    this.inspectionTarget = active ? 1 : 0;
    if (!active) {
      this._inspectionDragging = false;
      this._inspectionPointer = null;
    }
    return active;
  }
  get inspection() { return this.inspectionTarget > 0.5; }
  _viewportMeters() {
    const cssScreenWidth = Math.max(innerWidth, Number(window.screen?.width) || innerWidth);
    const widthFraction = THREE.MathUtils.clamp(innerWidth / cssScreenWidth, 0.28, 1);
    let width = DISPLAY_METERS.width * widthFraction;
    let height = width / Math.max(0.5, camera.aspect);
    if (height > DISPLAY_METERS.height) {
      height = DISPLAY_METERS.height;
      width = height * camera.aspect;
    }
    return { width, height };
  }
  update(dt) {
    if (this.orbit) {
      this.orbitAngle += dt * 0.32;
      const r = 26;
      this.goal.pos.set(Math.sin(this.orbitAngle) * r, this.headY * 0.8, Math.cos(this.orbitAngle) * r);
      this.goal.tgt.set(0, this.headY * 0.55, 0);
    }
    const k = 1 - Math.exp(-dt * 2.6);
    this.cur.pos.lerp(this.goal.pos, k);
    this.cur.tgt.lerp(this.goal.tgt, k);
    const targetDelta = Math.max(
      Math.abs(this.faceTarget.x - this.faceTrack.x),
      Math.abs(this.faceTarget.y - this.faceTrack.y),
      Math.abs(this.faceTarget.z - this.faceTrack.z),
    );
    const lowLatency = this.trackingTarget > 0.5 || this.trackingMix > 0.12;
    const faceRate = this.faceTarget.presence
      ? (lowLatency ? THREE.MathUtils.lerp(8.5, 16.0, THREE.MathUtils.clamp(targetDelta * 2.2, 0, 1)) : 5.2)
      : (lowLatency ? 3.8 : 2.2);
    const faceK = 1 - Math.exp(-dt * faceRate);
    for (const key of ['presence', 'x', 'y', 'z']) {
      this.faceTrack[key] += (this.faceTarget[key] - this.faceTrack[key]) * faceK;
    }
    const metricDelta = Math.max(
      Math.abs(this.metricTarget.x - this.metricTrack.x) / 0.08,
      Math.abs(this.metricTarget.y - this.metricTrack.y) / 0.06,
      Math.abs(this.metricTarget.z - this.metricTrack.z) / 0.18,
    );
    const metricRate = this.metricTarget.presence
      ? THREE.MathUtils.lerp(10, 20, THREE.MathUtils.clamp(metricDelta, 0, 1))
      : 4.5;
    const metricK = 1 - Math.exp(-dt * metricRate);
    for (const key of ['presence', 'x', 'y', 'z', 'neutralZ']) {
      this.metricTrack[key] += (this.metricTarget[key] - this.metricTrack[key]) * metricK;
    }
    // 视角追踪本身就是物理非对称投影；全息开关叠加更强的观察基线和直觉化缩放。
    const trackingK = 1 - Math.exp(-dt * (this.trackingTarget ? 6.5 : 4.0));
    this.trackingMix += (this.trackingTarget - this.trackingMix) * trackingK;
    const holoK = 1 - Math.exp(-dt * (this.holographicTarget ? 6.0 : 4.0));
    this.holographicMix += (this.holographicTarget - this.holographicMix) * holoK;
    const inspectK = 1 - Math.exp(-dt * (this.inspectionTarget ? 6.5 : 5.0));
    this.inspectionMix += (this.inspectionTarget - this.inspectionMix) * inspectK;
    const faceGain = (this.orbit ? 0 : this.faceTrack.presence) * (1 - this.inspectionMix);
    const physicalMix = this.orbit ? 0 : this.trackingMix * this.metricTrack.presence * (1 - this.inspectionMix);
    const enhancementMix = physicalMix * this.holographicMix;

    // 未校准出真实眼位时保留轻微镜头移动，作为安全回退。
    this._legacyPos.copy(this.cur.pos);
    this._legacyPos.x += this.mouse.x * 0.55 * (1 - physicalMix * 0.9) + this.faceTrack.x * 0.90 * faceGain;
    this._legacyPos.y += -this.mouse.y * 0.3 * (1 - physicalMix * 0.9) + this.faceTrack.y * 0.48 * faceGain;
    this._legacyPos.z -= this.faceTrack.z * 0.52 * faceGain;
    this._legacyLook.copy(this.cur.tgt);
    this._legacyLook.x += this.faceTrack.x * 0.12 * faceGain * (1 - physicalMix);
    this._legacyLook.y += this.faceTrack.y * 0.10 * faceGain * (1 - physicalMix);

    const screenMeters = this._viewportMeters();
    const metric = this.metricTrack;
    const neutralZ = THREE.MathUtils.clamp(metric.neutralZ, 0.25, 1.60);
    const actualViewerZ = THREE.MathUtils.clamp(metric.z, 0.25, 1.60);
    const baseDepth = Math.max(6, this.cur.pos.distanceTo(this.cur.tgt));
    const tanBase = Math.tan(THREE.MathUtils.degToRad(BASE_CAMERA_FOV * 0.5));
    const tanPhysical = Math.max(0.06, (screenMeters.height * 0.5) / neutralZ);
    // 物理视场角通常比旧 30° 镜头窄；相应后移虚拟眼睛以保持开启前后的角色构图。
    const framingRatio = THREE.MathUtils.clamp(tanBase / tanPhysical, 0.65, 2.4);
    const neutralPhysicalDepth = baseDepth * framingRatio;

    // 增强层放大虚拟观察基线，但始终让角色锚点与投影中心重合，转头/侧移不再把人推离画面。
    const parallaxGainX = THREE.MathUtils.lerp(1, 1.90, enhancementMix);
    const parallaxGainY = THREE.MathUtils.lerp(1, 1.50, enhancementMix);
    const depthGain = THREE.MathUtils.lerp(1, 1.35, enhancementMix);
    const viewerX = THREE.MathUtils.clamp(metric.x * parallaxGainX, -0.30, 0.30);
    const viewerY = THREE.MathUtils.clamp(metric.y * parallaxGainY, -0.22, 0.22);
    const viewerZ = actualViewerZ;
    // 靠近时缩小“每米对应的世界尺寸”，模型因此放大；远离则缩小，符合用户直觉。
    const zoomFactor = THREE.MathUtils.clamp(
      Math.pow(neutralZ / actualViewerZ, depthGain * enhancementMix), 0.86, 1.16,
    );
    const worldScale = 1 / zoomFactor;
    const worldPerMeter = neutralPhysicalDepth / neutralZ * worldScale;

    this._normal.copy(this.cur.pos).sub(this.cur.tgt).normalize();
    this._right.crossVectors(this._worldUp, this._normal);
    if (this._right.lengthSq() < 1e-6) this._right.set(1, 0, 0);
    else this._right.normalize();
    this._up.crossVectors(this._normal, this._right).normalize();
    this._screenCenter.copy(this.cur.tgt);
    this._physicalPos.copy(this._screenCenter)
      .addScaledVector(this._normal, viewerZ * worldPerMeter)
      .addScaledVector(this._right, viewerX * worldPerMeter)
      .addScaledVector(this._up, viewerY * worldPerMeter);

    camera.position.copy(this._legacyPos).lerp(this._physicalPos, physicalMix);
    this._viewDir.copy(this._legacyLook).sub(this._legacyPos).normalize();
    this._physicalDir.copy(this._normal).multiplyScalar(-1);
    this._viewDir.lerp(this._physicalDir, physicalMix).normalize();
    camera.up.copy(this._worldUp).lerp(this._up, physicalMix).normalize();

    // 独立 360° 检视：水平可无限环绕，垂直接近顶/底视角，滚轮控制半径。
    this.inspectionCenter.set(this.cur.tgt.x, this.headY * 0.50, this.cur.tgt.z);
    const inspectRadius = this.inspectionBaseRadius * this.inspectionRadiusScale;
    // 镜头最低保持在地面上方；否则圆形地面会遮住角色并把画面盖黑。
    const floorPitch = Math.asin(THREE.MathUtils.clamp((0.85 - this.inspectionCenter.y) / inspectRadius, -0.98, 0.98));
    const safePitch = THREE.MathUtils.clamp(this.inspectionPitch, floorPitch, 1.36);
    const cosPitch = Math.cos(safePitch);
    this._inspectionOffset.set(
      Math.sin(this.inspectionYaw) * cosPitch * inspectRadius,
      Math.sin(safePitch) * inspectRadius,
      Math.cos(this.inspectionYaw) * cosPitch * inspectRadius,
    );
    this._inspectionPos.copy(this.inspectionCenter).add(this._inspectionOffset);
    this._inspectionDir.copy(this.inspectionCenter).sub(this._inspectionPos).normalize();
    camera.position.lerp(this._inspectionPos, this.inspectionMix);
    this._viewDir.lerp(this._inspectionDir, this.inspectionMix).normalize();
    camera.up.lerp(this._worldUp, this.inspectionMix).normalize();
    this.lookTarget.copy(camera.position).add(this._viewDir);
    camera.lookAt(this.lookTarget);

    // 光线从实际眼位穿过屏幕矩形：l/r/t/b 不再对称，这正是头部耦合“窗口”透视。
    const near = camera.near;
    const normalTop = near * tanBase;
    const normalBottom = -normalTop;
    const normalRight = normalTop * camera.aspect;
    const normalLeft = -normalRight;
    const physicalLeft = near * (-screenMeters.width * 0.5 - viewerX) / viewerZ;
    const physicalRight = near * (screenMeters.width * 0.5 - viewerX) / viewerZ;
    const physicalBottom = near * (-screenMeters.height * 0.5 - viewerY) / viewerZ;
    const physicalTop = near * (screenMeters.height * 0.5 - viewerY) / viewerZ;
    camera.projectionMatrix.makePerspective(
      THREE.MathUtils.lerp(normalLeft, physicalLeft, physicalMix),
      THREE.MathUtils.lerp(normalRight, physicalRight, physicalMix),
      THREE.MathUtils.lerp(normalTop, physicalTop, physicalMix),
      THREE.MathUtils.lerp(normalBottom, physicalBottom, physicalMix),
      near, camera.far, camera.coordinateSystem,
    );
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();

    this.physicalView.active = physicalMix > 0.5;
    this.physicalView.mode = this.inspectionMix > 0.5
      ? 'inspection'
      : (physicalMix > 0.5 ? (enhancementMix > 0.5 ? 'holographic' : 'tracking') : 'off');
    this.physicalView.distanceMeters = actualViewerZ;
    this.physicalView.virtualDistanceMeters = viewerZ;
    this.physicalView.xMeters = metric.x;
    this.physicalView.yMeters = metric.y;
    this.physicalView.effectiveXMeters = viewerX;
    this.physicalView.effectiveYMeters = viewerY;
    this.physicalView.yawDegrees = THREE.MathUtils.radToDeg(Math.atan2(metric.x, actualViewerZ));
    this.physicalView.pitchDegrees = THREE.MathUtils.radToDeg(Math.atan2(metric.y, Math.hypot(metric.x, actualViewerZ)));
    this.physicalView.screenWidthMeters = screenMeters.width;
    this.physicalView.screenHeightMeters = screenMeters.height;
    this.physicalView.parallaxGainX = parallaxGainX;
    this.physicalView.parallaxGainY = parallaxGainY;
    this.physicalView.depthGain = depthGain;
    this.physicalView.zoomFactor = zoomFactor;
    this.physicalView.windowDepthWorld = 0;
  }
}
const director = new CameraDirector();

// ---------- 加载模型 ----------
const loadFill = document.getElementById('load-fill');
const loadText = document.getElementById('load-text');
const manager = new THREE.LoadingManager();
manager.addHandler(/\.tga$/i, new TGALoader(manager));
manager.onProgress = (url, loaded, total) => {
  loadFill.style.width = `${Math.round((loaded / Math.max(total, 1)) * 100)}%`;
  loadText.textContent = `正在准备舞台…… ${loaded}/${total}`;
};
manager.onError = (url) => {
  loadText.textContent = `资源加载失败: ${decodeURIComponent(url).split('/').pop()}`;
  console.error('load error:', url);
};

async function loadAmmo() {
  if (typeof window.Ammo !== 'function') return false;
  try {
    const lib = await Promise.race([
      window.Ammo(),
      new Promise((_, rej) => setTimeout(() => rej(new Error('ammo timeout')), 12000)),
    ]);
    window.Ammo = lib;
    return true;
  } catch (e) {
    console.warn('物理引擎加载失败，将关闭物理效果', e);
    return false;
  }
}

const helper = new MMDAnimationHelper();
let actor = null;
let pmxActive = false;
const faceTracking = new FaceTracking({
  onPose: (pose) => {
    director.setFaceTracking(pose);
    actor?.setViewerTracking(pose);
  },
  onState: (state) => {
    director.setPhysicalTracking(state.active);
    if (!state.active) setHolographicMode(false);
    else {
      faceTracking.setViewMode(director.holographic ? 'holographic' : 'tracking');
      actor?.setViewerMode(director.holographic ? 'holographic' : 'tracking');
    }
    if (state.error) console.warn('摄像头视角追踪:', state.error);
  },
});

function setHolographicMode(enabled) {
  const active = !!(enabled && faceTracking.active);
  if (active && director.inspection) setInspectionMode(false);
  director.setHolographic(active);
  faceTracking.setViewMode(faceTracking.active ? (active ? 'holographic' : 'tracking') : 'off');
  actor?.setViewerMode(faceTracking.active ? (active ? 'holographic' : 'tracking') : 'off');
  const button = document.getElementById('ai-hologram');
  if (button) {
    button.classList.toggle('on', active);
    button.textContent = active ? '◈ 全息增强中' : '◈ 全息视差';
  }
  document.getElementById('game-ui')?.classList.toggle('holographic', active);
  document.getElementById('face-hologram-state')?.classList.toggle('hidden', !active);
  return active;
}

function setInspectionMode(enabled) {
  const active = !!enabled;
  if (active && director.holographic) setHolographicMode(false);
  director.setInspection(active);
  actor?.setViewerMode(active
    ? 'off'
    : (faceTracking.active ? (director.holographic ? 'holographic' : 'tracking') : 'off'));
  const button = document.getElementById('ai-inspect');
  if (button) {
    button.classList.toggle('on', active);
    button.textContent = active ? '↻ 检视中' : '↻ 360°观察';
  }
  document.getElementById('game-ui')?.classList.toggle('inspecting', active);
  return active;
}
const PHYSICS_STEP = 1 / 65; // MMDPhysics 的原生稳定步长
let physicsAccumulator = 0;
let physicsWakeTime = 0;
let dynamicBodies = [];
let physicsFrozen = false;
let zeroVelocity = null;

function freezePhysics() {
  if (physicsFrozen || dynamicBodies.length === 0) return;
  for (const rigid of dynamicBodies) {
    const body = rigid.body;
    if (zeroVelocity) {
      if (typeof body.setLinearVelocity === 'function') body.setLinearVelocity(zeroVelocity);
      if (typeof body.setAngularVelocity === 'function') body.setAngularVelocity(zeroVelocity);
    }
    // ISLAND_SLEEPING。下次明确动作会通过 activate(true) 唤醒。
    body.setActivationState(2);
  }
  physicsFrozen = true;
  physicsAccumulator = 0;
}

function configurePhysics(mesh) {
  const physics = helper.objects.get(mesh)?.physics;
  if (!physics) return;

  dynamicBodies = physics.bodies.filter((rigid) => rigid.params.type !== 0);
  zeroVelocity = new window.Ammo.btVector3(0, 0, 0);
  for (const rigid of dynamicBodies) {
    const body = rigid.body;
    // three.js 默认写成 (0, 0)，会彻底禁用 Bullet 休眠，导致高阻尼布料仍永久细颤。
    // 使用偏保守的阈值：能消除静止抖动，也不会把正常的大幅摆动提前截断。
    body.setSleepingThresholds(0.14, 0.18);
    if (typeof body.setDeactivationTime === 'function') body.setDeactivationTime(0.45);
  }

  actor.onMotion = (seconds = 0.8) => {
    physicsWakeTime = Math.max(physicsWakeTime, seconds);
    physicsFrozen = false;
    for (const rigid of dynamicBodies) rigid.body.activate(true);
  };
  actor.onMotion(1.0);
}

function updatePhysics(dt) {
  if (!actor || dynamicBodies.length === 0) {
    if (actor) helper.update(dt);
    return;
  }

  // 普通待机和说话只带动父骨骼，不持续求解二级物理；这样衣袖、头发和裙摆
  // 会跟随身体整体移动，却不会在高阻尼约束之间永远来回颤动。
  if (physicsFrozen && !actor.dancing) return;

  // 固定 65Hz：MMDPhysics 对小于 unitStep 的 delta 仍会强行推进一个完整步长。
  // 旧代码每个渲染帧都调用，在 120/144Hz 屏幕上会让物理加速并出现约束颤动。
  physicsAccumulator = Math.min(physicsAccumulator + dt, PHYSICS_STEP * 3);
  let steps = 0;
  while (physicsAccumulator >= PHYSICS_STEP && steps < 3) {
    if (actor.dancing || physicsWakeTime > 0) {
      for (const rigid of dynamicBodies) rigid.body.activate(true);
      physicsWakeTime = Math.max(0, physicsWakeTime - PHYSICS_STEP);
    }
    helper.update(PHYSICS_STEP);
    physicsAccumulator -= PHYSICS_STEP;
    steps++;
  }
  if (!actor.dancing && physicsWakeTime <= 0) freezePhysics();
}

async function boot() {
  const loader = new MMDLoader(manager);
  const modelInfo = await fetch('/api/character-models', { signal: AbortSignal.timeout(1500) })
    .then(response => response.ok ? response.json() : null).catch(() => null);
  let loadedActor;
  for (const candidate of modelInfo?.models || []) {
    try {
      const mesh = await loader.loadAsync(candidate);
      loadedActor = new Actor(mesh);
      break;
    } catch (error) {
      console.warn('无法加载此 PMX，继续查找可用模型。', error);
    }
  }
  pmxActive = Boolean(loadedActor);
  const physicsOK = pmxActive && await loadAmmo();
  actor = loadedActor || new DemoActor();
  const mesh = actor.mesh;
  mesh.position.y = 0;
  scene.add(mesh);
  mesh.updateMatrixWorld(true);
  const head = pmxActive ? mesh.skeleton.getBoneByName('頭') : actor.head;
  const headY = head?.getWorldPosition(new THREE.Vector3()).y || 17;
  if (pmxActive) {
    try {
      helper.add(mesh, { physics: physicsOK });
      if (physicsOK) configurePhysics(mesh);
    } catch (e) {
      console.warn('物理初始化失败，改为无物理模式', e);
      try { helper.add(mesh, { physics: false }); } catch {}
    }
    // 物理预热（隐藏阶段跑几十帧，让头发裙摆自然垂落）
    for (let i = 0; i < 70; i++) { actor.update(PHYSICS_STEP, camera); helper.update(PHYSICS_STEP); }
    physicsWakeTime = 0;
    freezePhysics();
    physicsAccumulator = 0;
  }
  director.computePresets(headY, pmxActive ? {} : { closeScale: 1.45, titleDistance: 45 });
  director.to('title');
  director.cur.pos.set(-20, headY * 1.2, 55);
  document.getElementById('demo-model-note').classList.toggle('hidden', pmxActive);
  document.getElementById('loading').classList.add('hidden');
  document.getElementById('title').classList.remove('hidden');
  if (new URLSearchParams(location.search).has('debug')) {
    window.APP = {
      scene, camera, actor, helper, director, engine, faceTracking, THREE,
      modelMode: pmxActive ? 'pmx' : 'demo',
      gpuBudget: () => ({ ...gpuAllocation, synthesisBusy: ttsRenderBudget, fps: renderFPS,
        pixelRatio: renderer.getPixelRatio(), outline: effect.enabled !== false }),
      physicsDebug: () => ({
        frozen: physicsFrozen,
        wakeTime: physicsWakeTime,
        accumulator: physicsAccumulator,
        dynamicBodies: dynamicBodies.length,
      }),
    };
  }
}

// ---------- 场景（AI 模式可切换） ----------
const SCENES = {
  yuki:    { label: '雪见庭院', mood: 'day', particles: 'snow', fireworks: false, sakura: false, moon: false,
             desc: '神里屋敷的庭院，雪后初晴，石灯笼覆着薄雪，白鹭池的水面映着天光' },
  sakura:  { label: '春樱庭院', mood: 'spring', particles: 'sakura', fireworks: false, sakura: true, moon: false,
             desc: '春日的神里家庭院，一株老樱满开，樱吹雪落个不停，树下积了粉色的花毯' },
  matsuri: { label: '祭典夜市', mood: 'festival', particles: 'off', fireworks: true, sakura: false, moon: false,
             desc: '稻妻城下町的祭典夜市，灯笼连成长街，叫卖声不断，花火不时升上夜空' },
  yoru:    { label: '雪夜池畔', mood: 'night', particles: 'snow', fireworks: false, sakura: false, moon: true,
             desc: '深夜的白鹭池畔，明月当空，细雪无声地落，只有你们两个人' },
};
let currentScene = 'yuki';
function setScene(id) {
  const s = SCENES[id];
  if (!s) return;
  currentScene = id;
  setMood(s.mood);
  snow.setMode(s.particles);
  if (s.fireworks) fireworks.start(); else fireworks.stop();
  sakuraTree.visible = s.sakura;
  moon.visible = s.moon;
}

// ---------- 舞台接口（供剧本引擎调用） ----------
const stage = {
  audio,
  scenes: SCENES,
  get actor() { return actor; },
  setMood,
  setScene,
  getScene: () => currentScene,
  startFaceTracking: async () => { await faceTracking.start(); return faceTracking.active; },
  stopFaceTracking: () => { setInspectionMode(false); faceTracking.stop(); setHolographicMode(false); },
  toggleFaceTracking: async () => {
    const active = await faceTracking.toggle();
    if (!active) setHolographicMode(false);
    return active;
  },
  recenterFaceTracking: () => faceTracking.recenter(),
  isFaceTracking: () => faceTracking.active,
  setHolographicView: (enabled) => setHolographicMode(enabled),
  isHolographicView: () => director.holographic,
  setInspectionView: (enabled) => setInspectionMode(enabled),
  isInspectionView: () => director.inspection,
  setTTSBusy: (busy) => {
    const next = !!busy;
    if (next === ttsRenderBudget) return;
    ttsRenderBudget = next;
    applyGPUAllocation();
  },
  setGPUAllocation: (value) => {
    gpuAllocation = { enabled: value?.enabled !== false,
      ttsShare: Math.max(20, Math.min(80, Number(value?.ttsShare) || 45)) };
    applyGPUAllocation();
  },
  camTo: (n) => director.to(n),
  fx: (n) => {
    if (n === 'fireworks') fireworks.start();
    if (n === 'fireworksStop') fireworks.stop();
    if (n === 'dance') { actor?.dance(true); audio.danceMusic(true); snow.burst(14); }
    if (n === 'danceStop') { actor?.dance(false); audio.danceMusic(false); }
    if (n === 'snowburst') snow.burst(12);
  },
};
const engine = new Engine(stage);

// 摸头交互（AI 相伴模式）
canvas.addEventListener('pointerdown', (e) => {
  if (engine.mode !== 'ai' || !actor) return;
  const p = actor.headScreenPos(camera, innerWidth, innerHeight);
  if (p && Math.hypot(e.clientX - p.x, e.clientY - p.y) < 95) engine.aiPat();
});

// ---------- 主循环 ----------
const effect = new OutlineEffect(renderer);
const clock = new THREE.Clock();
function animate(now = performance.now()) {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 1 / 30);
  if (moodTween) moodTween(dt);
  if (actor) {
    actor.update(dt, camera);
    if (pmxActive) updatePhysics(dt);
  }
  snow.update(dt);
  fireworks.update(dt);
  director.update(dt);
  // 动画与物理仍然连续计算，仅控制昂贵的 GPU 绘制；所有绘制都保留描边。
  const renderInterval = renderFPS ? 1000 / renderFPS : 0;
  const elapsed = now - lastRenderTime;
  if (renderInterval && lastRenderTime && elapsed < renderInterval - .5) return;
  lastRenderTime = renderInterval && lastRenderTime ? now - (elapsed % renderInterval) : now;
  effect.render(scene, camera);
}

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

setMood('day');
animate();
boot();
