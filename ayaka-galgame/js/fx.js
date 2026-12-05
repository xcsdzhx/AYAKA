// 特效：飘雪、花火、程序化环境音
import * as THREE from 'three';

function makeSprite(inner = 'rgba(255,255,255,1)', outer = 'rgba(255,255,255,0)') {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(32, 32, 2, 32, 32, 30);
  grd.addColorStop(0, inner);
  grd.addColorStop(1, outer);
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class SnowFX {
  constructor(scene, count = 1300) {
    this.count = count;
    this.box = { x: 100, y: 45, z: 100 };
    const pos = new Float32Array(count * 3);
    this.vel = new Float32Array(count * 2); // 下落速度 / 摆动相位
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * this.box.x;
      pos[i * 3 + 1] = Math.random() * this.box.y;
      pos[i * 3 + 2] = (Math.random() - 0.5) * this.box.z;
      this.vel[i * 2] = 1.2 + Math.random() * 2.2;
      this.vel[i * 2 + 1] = Math.random() * Math.PI * 2;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.mat = new THREE.PointsMaterial({
      size: 0.4, map: makeSprite(), transparent: true, opacity: 0.85,
      depthWrite: false, sizeAttenuation: true,
    });
    this.points = new THREE.Points(geo, this.mat);
    this.points.frustumCulled = false;
    scene.add(this.points);
    this.burstT = 0;
    this.t = 0;
    // 粒子模式：snow 雪 / sakura 樱吹雪 / off 关闭
    this.modes = {
      snow:   { color: new THREE.Color(0xffffff), size: 0.4, speed: 1.0, sway: 0.9, opacity: 0.85 },
      sakura: { color: new THREE.Color(0xffc4d8), size: 0.55, speed: 0.55, sway: 2.2, opacity: 0.92 },
      off:    { color: new THREE.Color(0xffffff), size: 0.4, speed: 1.0, sway: 0.9, opacity: 0 },
    };
    this.mode = this.modes.snow;
  }
  setMode(name) { this.mode = this.modes[name] || this.modes.snow; }
  burst(sec = 10) { this.burstT = sec; }
  update(dt) {
    this.t += dt;
    if (this.burstT > 0) this.burstT -= dt;
    const boost = (this.burstT > 0 ? 1.9 : 1) * this.mode.speed;
    const wantSize = (this.burstT > 0 ? 0.55 : this.mode.size);
    this.mat.size += (wantSize - this.mat.size) * dt * 2;
    this.mat.color.lerp(this.mode.color, dt * 2);
    this.mat.opacity += (this.mode.opacity - this.mat.opacity) * dt * 2;
    if (this.mat.opacity < 0.02 && this.mode.opacity === 0) return; // 关闭时省性能
    const p = this.points.geometry.attributes.position;
    for (let i = 0; i < this.count; i++) {
      let y = p.getY(i) - this.vel[i * 2] * dt * boost;
      let x = p.getX(i) + Math.sin(this.t * 0.9 + this.vel[i * 2 + 1]) * dt * this.mode.sway;
      if (y < 0) { y = this.box.y; x = (Math.random() - 0.5) * this.box.x; }
      p.setXYZ(i, x, y, p.getZ(i));
    }
    p.needsUpdate = true;
  }
}

const FIRE_COLORS = [0xff9ec7, 0xffd98a, 0x9fd8ff, 0xc6a8ff, 0xa8ffcf];

export class Fireworks {
  constructor(scene) {
    this.scene = scene;
    this.active = false;
    this.bursts = [];
    this.timer = 0;
    this.tex = makeSprite();
    this.onFlash = null; // 回调:天空闪光
  }
  start() { this.active = true; this.timer = 0.5; }
  stop() { this.active = false; }
  _spawn() {
    const n = 130;
    const pos = new Float32Array(n * 3);
    const vel = [];
    const cx = (Math.random() - 0.5) * 56, cy = 26 + Math.random() * 12, cz = -30 - Math.random() * 15;
    for (let i = 0; i < n; i++) {
      pos[i * 3] = cx; pos[i * 3 + 1] = cy; pos[i * 3 + 2] = cz;
      const th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
      const sp = 6 + Math.random() * 5;
      vel.push(new THREE.Vector3(
        Math.sin(ph) * Math.cos(th) * sp, Math.cos(ph) * sp, Math.sin(ph) * Math.sin(th) * sp));
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.PointsMaterial({
      size: 0.75, map: this.tex, transparent: true, opacity: 1,
      color: FIRE_COLORS[(Math.random() * FIRE_COLORS.length) | 0],
      blending: THREE.AdditiveBlending, depthWrite: false,
    });
    const pts = new THREE.Points(geo, mat);
    pts.frustumCulled = false;
    this.scene.add(pts);
    this.bursts.push({ pts, vel, life: 0 });
    if (this.onFlash) this.onFlash();
  }
  update(dt) {
    if (this.active) {
      this.timer -= dt;
      if (this.timer <= 0) { this._spawn(); this.timer = 1.1 + Math.random() * 1.7; }
    }
    for (let bi = this.bursts.length - 1; bi >= 0; bi--) {
      const b = this.bursts[bi];
      b.life += dt;
      const p = b.pts.geometry.attributes.position;
      for (let i = 0; i < b.vel.length; i++) {
        const v = b.vel[i];
        v.y -= 4.5 * dt;
        v.multiplyScalar(1 - 0.9 * dt);
        p.setXYZ(i, p.getX(i) + v.x * dt, p.getY(i) + v.y * dt, p.getZ(i) + v.z * dt);
      }
      p.needsUpdate = true;
      b.pts.material.opacity = Math.max(0, 1 - b.life / 1.9);
      if (b.life > 1.9) {
        this.scene.remove(b.pts);
        b.pts.geometry.dispose(); b.pts.material.dispose();
        this.bursts.splice(bi, 1);
      }
    }
  }
}

// —— 程序化音效：风声、风铃、打字音、共舞音乐盒 ——
export class AudioFX {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this._chimeTimer = null;
    this._musicTimer = null;
  }
  _ensure() {
    if (this.ctx) return true;
    try {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      this.master = this.ctx.createGain();
      this.master.gain.value = this.muted ? 0 : 0.55;
      this.master.connect(this.ctx.destination);
      this._wind();
      this._scheduleChime();
      return true;
    } catch { return false; }
  }
  unlock() { if (this._ensure() && this.ctx.state === 'suspended') this.ctx.resume(); }
  setMuted(m) {
    this.muted = m;
    if (this.master) this.master.gain.linearRampToValueAtTime(m ? 0 : 0.55, this.ctx.currentTime + 0.2);
  }
  _wind() {
    const len = this.ctx.sampleRate * 3;
    const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    const src = this.ctx.createBufferSource();
    src.buffer = buf; src.loop = true;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass'; lp.frequency.value = 280; lp.Q.value = 0.6;
    const g = this.ctx.createGain();
    g.gain.value = 0.05;
    src.connect(lp); lp.connect(g); g.connect(this.master);
    src.start();
    // 风的起伏
    const lfo = this.ctx.createOscillator(), lg = this.ctx.createGain();
    lfo.frequency.value = 0.07; lg.gain.value = 0.025;
    lfo.connect(lg); lg.connect(g.gain); lfo.start();
  }
  _note(freq, when, dur = 2.0, vol = 0.10, type = 'triangle') {
    const o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = type; o.frequency.value = freq;
    const o2 = this.ctx.createOscillator(), g2 = this.ctx.createGain();
    o2.type = 'sine'; o2.frequency.value = freq * 2.01; g2.gain.value = 0.35;
    g.gain.setValueAtTime(0, when);
    g.gain.linearRampToValueAtTime(vol, when + 0.015);
    g.gain.exponentialRampToValueAtTime(0.0001, when + dur);
    o.connect(g); o2.connect(g2); g2.connect(g); g.connect(this.master);
    o.start(when); o.stop(when + dur + 0.1);
    o2.start(when); o2.stop(when + dur + 0.1);
  }
  _scheduleChime() {
    const loop = () => {
      if (this.ctx && !this.muted && Math.random() < 0.85) {
        const notes = [523.25, 587.33, 659.25, 783.99, 880.0];
        const f = notes[(Math.random() * notes.length) | 0];
        this._note(f, this.ctx.currentTime + 0.05, 2.6, 0.055);
        if (Math.random() < 0.4) this._note(f * 1.5, this.ctx.currentTime + 0.4, 2.2, 0.035);
      }
      this._chimeTimer = setTimeout(loop, 6000 + Math.random() * 9000);
    };
    this._chimeTimer = setTimeout(loop, 3500);
  }
  blip() {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime;
    const o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = 'sine'; o.frequency.value = 700 + Math.random() * 60;
    g.gain.setValueAtTime(0.035, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + 0.05);
    o.connect(g); g.connect(this.master);
    o.start(t); o.stop(t + 0.06);
  }
  ding() {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime;
    this._note(1046.5, t, 0.9, 0.07, 'sine');
    this._note(1318.5, t + 0.09, 1.2, 0.05, 'sine');
  }
  fireworkBoom() {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime;
    const len = this.ctx.sampleRate * 0.5;
    const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 2.5);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass'; lp.frequency.value = 500;
    const g = this.ctx.createGain(); g.gain.value = 0.16;
    src.connect(lp); lp.connect(g); g.connect(this.master);
    src.start(t);
  }
  danceMusic(on) {
    if (this._musicTimer) { clearInterval(this._musicTimer); this._musicTimer = null; }
    if (!on || !this.ctx) return;
    // 音乐盒：宫调五声音阶琶音
    const seq = [523.25, 659.25, 783.99, 880.0, 1046.5, 880.0, 783.99, 659.25,
                 587.33, 659.25, 783.99, 1046.5, 1174.7, 1046.5, 880.0, 783.99];
    let i = 0;
    this._musicTimer = setInterval(() => {
      if (this.muted) return;
      this._note(seq[i % seq.length], this.ctx.currentTime + 0.02, 1.6, 0.06, 'sine');
      if (i % 4 === 0) this._note(seq[i % seq.length] / 2, this.ctx.currentTime + 0.02, 2.0, 0.04, 'triangle');
      i++;
    }, 340);
  }
}
