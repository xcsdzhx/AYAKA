import { FaceLandmarker, FilesetResolver } from '../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';

const WASM_ROOT = new URL('../node_modules/@mediapipe/tasks-vision/wasm', import.meta.url).href;
const MODEL_URL = new URL('../assets/models/face_landmarker.task', import.meta.url).href;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const angleDelta = (a, b) => Math.atan2(Math.sin(a - b), Math.cos(a - b));
const CAMERA_HORIZONTAL_FOV = 63 * Math.PI / 180;
const ASSUMED_IPD_METERS = 0.063;

function deadzone(value, zone, fullScale) {
  const a = Math.abs(value);
  if (a <= zone) return 0;
  return clamp(Math.sign(value) * (a - zone) / Math.max(0.001, fullScale - zone), -1, 1);
}

function matrixAngles(matrix) {
  const d = matrix?.data;
  if (!d || d.length < 11) return { yaw: 0, pitch: 0, roll: 0 };
  return {
    yaw: Math.atan2(d[2], d[0]),
    pitch: Math.atan2(d[9], d[10]),
    roll: Math.atan2(d[4], d[0]),
  };
}

function averagePoint(points, indices) {
  let x = 0, y = 0, count = 0;
  for (const index of indices) {
    const point = points[index];
    if (!point) continue;
    x += point.x;
    y += point.y;
    count++;
  }
  return count ? { x: x / count, y: y / count } : null;
}

function estimateViewerMeters(points, width, height, headYaw = 0) {
  // 478 点模型优先使用虹膜中心；旧模型则退回双眼眼角中点。
  const left = points.length >= 478
    ? averagePoint(points, [468, 469, 470, 471, 472])
    : averagePoint(points, [33, 133]);
  const right = points.length >= 478
    ? averagePoint(points, [473, 474, 475, 476, 477])
    : averagePoint(points, [362, 263]);
  if (!left || !right) return null;
  const dx = (right.x - left.x) * width;
  const dy = (right.y - left.y) * height;
  const ipdPixels = Math.hypot(dx, dy);
  if (ipdPixels < 8) return null;

  // 针孔相机：Z = f * 真实瞳距 / 图像瞳距；X/Y 再由相似三角形反投影。
  const focalPixels = width / (2 * Math.tan(CAMERA_HORIZONTAL_FOV * 0.5));
  // 侧脸时双眼基线在图像中按 cos(yaw) 缩短；补偿后不会把转头误判成后退。
  const yawForeshortening = clamp(Math.abs(Math.cos(headYaw)), 0.72, 1);
  const z = clamp(focalPixels * ASSUMED_IPD_METERS * yawForeshortening / ipdPixels, 0.25, 1.60);
  const centerX = (left.x + right.x) * 0.5;
  const centerY = (left.y + right.y) * 0.5;
  return {
    // 自拍预览为镜像，横向取反后与用户看到的移动方向一致。
    x: -(centerX - 0.5) * width * z / focalPixels,
    y: (0.5 - centerY) * height * z / focalPixels,
    z,
    ipdPixels,
  };
}

function describeCameraError(error) {
  if (!navigator.mediaDevices?.getUserMedia)
    return '当前浏览器不支持摄像头访问，请使用最新版 Edge 或 Chrome。';
  if (error?.name === 'NotAllowedError' || error?.name === 'SecurityError')
    return '摄像头权限未授予。请在地址栏左侧的权限设置中允许摄像头。';
  if (error?.name === 'NotFoundError' || error?.name === 'DevicesNotFoundError')
    return '没有找到可用摄像头，请检查设备连接与 Windows 隐私设置。';
  if (error?.name === 'NotReadableError' || error?.name === 'TrackStartError')
    return '摄像头正被其他程序占用，请关闭占用程序后重试。';
  return error?.message || '摄像头视角追踪启动失败。';
}

export class FaceTracking {
  constructor({ onPose, onState } = {}) {
    this.onPose = onPose || (() => {});
    this.onState = onState || (() => {});
    this.video = document.getElementById('face-tracking-video');
    this.hud = document.getElementById('face-tracking-hud');
    this.status = document.getElementById('face-tracking-status');
    this.dot = document.getElementById('face-tracking-dot');
    this.button = document.getElementById('ai-camera');
    this.sample = document.createElement('canvas');
    this.sample.width = 320;
    this.sample.height = 240;
    this.ctx = this.sample.getContext('2d', { alpha: false, desynchronized: true });
    this.stream = null;
    this.landmarker = null;
    this.enabled = false;
    this.starting = false;
    this.viewMode = 'off';
    this.pauseReasons = new Set();
    this._raf = 0;
    this._lastInfer = 0;
    this._interval = 90;
    this._lastSeen = 0;
    this._anchor = null;
    this._calibration = [];
    this._statusAt = 0;
    this._viewerSmooth = null;

    document.getElementById('face-calibrate')?.addEventListener('click', (event) => {
      event.stopPropagation();
      this.recenter();
    });
    addEventListener('pagehide', () => this.stop());
    document.addEventListener('visibilitychange', () => {
      this.setSuspended('hidden', document.hidden);
    });
    this._syncUI('off', '视角追踪未开启');
  }

  get active() { return this.enabled; }
  get lowLatencyTracking() { return this.viewMode !== 'off'; }
  get holographic() { return this.viewMode === 'holographic'; }

  async toggle() {
    if (this.enabled || this.starting) {
      this.stop();
      return false;
    }
    await this.start();
    return true;
  }

  async start() {
    if (this.enabled || this.starting) return;
    this.starting = true;
    this._syncUI('loading', '等待摄像头授权……');
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error(describeCameraError(null));
      // 必须在按钮点击产生的用户手势中立刻请求权限，视频只在本页本地使用。
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 640, max: 960 },
          height: { ideal: 480, max: 720 },
          frameRate: { ideal: 24, max: 30 },
        },
      });
      this.video.srcObject = this.stream;
      await this.video.play();
      this.hud?.classList.remove('hidden');
      this._syncUI('loading', '正在加载本地人脸模型……');
      await this._ensureModel();
      this.enabled = true;
      this.recenter();
      this._syncUI('calibrating', '请正对摄像头，正在校准……');
      this._loop();
      this.onState({ active: true, message: '摄像头视角追踪已开启' });
    } catch (error) {
      const message = describeCameraError(error);
      this.stop();
      this._syncUI('error', message);
      this.onState({ active: false, error: message });
      throw new Error(message);
    } finally {
      this.starting = false;
      this._syncButton();
    }
  }

  async _ensureModel() {
    if (this.landmarker) return;
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
    this.landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: MODEL_URL },
      runningMode: 'VIDEO',
      numFaces: 1,
      minFaceDetectionConfidence: 0.55,
      minFacePresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: true,
    });
  }

  stop() {
    this.enabled = false;
    this.starting = false;
    this.viewMode = 'off';
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = 0;
    for (const track of this.stream?.getTracks?.() || []) track.stop();
    this.stream = null;
    if (this.video) {
      this.video.pause();
      this.video.srcObject = null;
    }
    this.hud?.classList.add('hidden');
    this.pauseReasons.clear();
    this._anchor = null;
    this._calibration = [];
    this._viewerSmooth = null;
    this.onPose({ active: false, visible: false, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 });
    this._syncUI('off', '视角追踪未开启');
    this.onState({ active: false, message: '摄像头视角追踪已关闭' });
  }

  recenter() {
    this._anchor = null;
    this._calibration = [];
    this._lastSeen = 0;
    this._viewerSmooth = null;
    this.onPose({ active: this.enabled, visible: false, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 });
    if (this.enabled) this._syncUI('calibrating', '请保持正对，正在重新居中……');
  }

  setSuspended(reason, suspended) {
    if (suspended) this.pauseReasons.add(reason);
    else this.pauseReasons.delete(reason);
    if (!this.enabled) return;
    if (this.pauseReasons.size) this._syncUI('paused', reason === 'tts' ? '语音生成中，追踪暂缓' : '追踪已暂缓');
    else if (this._anchor) this._syncUI('seen', this.holographic ? '全息增强 · 本地处理' : '物理视角追踪 · 本地处理');
  }

  setViewMode(mode) {
    this.viewMode = ['tracking', 'holographic'].includes(mode) ? mode : 'off';
    // 两种模式都使用真实眼位投影，因此都需要低延迟检测。
    if (this.lowLatencyTracking) this._interval = Math.min(this._interval, 52);
    if (this.enabled && this._anchor && !this.pauseReasons.size) {
      this._syncUI('seen', this.holographic ? '全息增强 · 本地处理' : '物理视角追踪 · 本地处理');
    }
  }

  setHolographic(enabled) {
    this.setViewMode(enabled ? 'holographic' : (this.enabled ? 'tracking' : 'off'));
  }

  _loop = () => {
    if (!this.enabled) return;
    this._raf = requestAnimationFrame(this._loop);
    if (this.pauseReasons.size || this.video.readyState < 2) return;
    const now = performance.now();
    if (now - this._lastInfer < this._interval) return;
    this._lastInfer = now;
    try {
      this.ctx.drawImage(this.video, 0, 0, this.sample.width, this.sample.height);
      const t0 = performance.now();
      const result = this.landmarker.detectForVideo(this.sample, now);
      const elapsed = performance.now() - t0;
      // 物理视角模式提高到约 11~22Hz，缩短头动到视角变化的等待。
      // TTS 高峰仍会整段暂停识别，因此不会和语音推理争抢画面资源。
      this._interval = this.lowLatencyTracking
        ? clamp(elapsed * 1.65, 45, 95)
        : clamp(elapsed * 2.8, 80, 170);
      this._process(result, now);
    } catch (error) {
      console.warn('face tracking frame failed', error);
      this._interval = 180;
    }
  };

  _process(result, now) {
    const points = result?.faceLandmarks?.[0];
    if (!points?.length) {
      if (now - this._lastSeen > 650) {
        this.onPose({ active: true, visible: false, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 });
        this._syncUI('lost', '未识别人脸，动作正在回正');
      }
      return;
    }
    this._lastSeen = now;
    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (const p of points) {
      minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
    }
    const angles = matrixAngles(result.facialTransformationMatrixes?.[0]);
    const raw = {
      x: (minX + maxX) * 0.5,
      y: (minY + maxY) * 0.5,
      size: Math.max(0.04, ((maxX - minX) + (maxY - minY)) * 0.5),
      ...angles,
    };
    const viewer = estimateViewerMeters(points, this.sample.width, this.sample.height, angles.yaw);
    if (viewer) {
      raw.viewerX = viewer.x;
      raw.viewerY = viewer.y;
      raw.viewerZ = viewer.z;
      raw.ipdPixels = viewer.ipdPixels;
    }

    if (!this._anchor) {
      this._calibration.push(raw);
      if (this._calibration.length < 10) {
        this.onPose({ active: true, visible: true, calibrating: true, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0 });
        return;
      }
      const n = this._calibration.length;
      const anchorKeys = ['x', 'y', 'size', 'yaw', 'pitch', 'roll'];
      if (this._calibration.every((sample) => Number.isFinite(sample.viewerZ))) {
        anchorKeys.push('viewerX', 'viewerY', 'viewerZ', 'ipdPixels');
      }
      this._anchor = Object.fromEntries(anchorKeys.map((key) => [
        key, this._calibration.reduce((sum, sample) => sum + sample[key], 0) / n,
      ]));
      this._calibration = [];
    }

    const a = this._anchor;
    const zones = this.lowLatencyTracking
      ? { x: [0.006, 0.12], y: [0.006, 0.10], z: [0.020, 0.24] }
      : { x: [0.012, 0.16], y: [0.010, 0.13], z: [0.035, 0.30] };
    const pose = {
      active: true,
      visible: true,
      // 预览是镜像的，因此横向值也镜像，使用户向右移动时画面直觉一致。
      x: deadzone(-(raw.x - a.x), ...zones.x),
      y: deadzone(-(raw.y - a.y), ...zones.y),
      z: deadzone(raw.size / a.size - 1, ...zones.z),
      yaw: deadzone(-angleDelta(raw.yaw, a.yaw), 0.025, 0.34),
      pitch: deadzone(angleDelta(raw.pitch, a.pitch), 0.025, 0.28),
      roll: deadzone(-angleDelta(raw.roll, a.roll), 0.025, 0.30),
    };
    if (Number.isFinite(raw.viewerZ) && Number.isFinite(a.viewerZ)) {
      const metricTarget = {
        x: raw.viewerX - a.viewerX,
        y: raw.viewerY - a.viewerY,
        z: raw.viewerZ,
        neutralZ: a.viewerZ,
        ipdPixels: raw.ipdPixels,
      };
      if (!this._viewerSmooth) this._viewerSmooth = { ...metricTarget };
      const metricAlpha = this.lowLatencyTracking ? 0.62 : 0.38;
      for (const key of ['x', 'y', 'z', 'neutralZ', 'ipdPixels']) {
        this._viewerSmooth[key] += (metricTarget[key] - this._viewerSmooth[key]) * metricAlpha;
      }
      const v = this._viewerSmooth;
      pose.viewerMeters = {
        x: clamp(v.x, -0.32, 0.32),
        y: clamp(v.y, -0.24, 0.24),
        z: clamp(v.z, 0.25, 1.60),
        neutralZ: clamp(v.neutralZ, 0.25, 1.60),
        ipdPixels: v.ipdPixels,
        yaw: Math.atan2(v.x, v.z),
        pitch: Math.atan2(v.y, Math.hypot(v.x, v.z)),
      };
    }
    this.onPose(pose);
    if (now - this._statusAt > 900) {
      this._statusAt = now;
      if (this.lowLatencyTracking && pose.viewerMeters) {
        const cm = Math.round(pose.viewerMeters.z * 100);
        const degrees = Math.abs(pose.viewerMeters.yaw * 180 / Math.PI).toFixed(1);
        this._syncUI('seen', `${this.holographic ? '全息增强' : '物理视角'} · 头距 ${cm}cm · 视角 ${degrees}°`);
      } else {
        this._syncUI('seen', '已识别人脸 · 本地处理');
      }
    }
  }

  _syncButton() {
    if (!this.button) return;
    this.button.disabled = this.starting;
    this.button.classList.toggle('on', this.enabled);
    this.button.classList.toggle('busy', this.starting);
    this.button.textContent = this.starting ? '📷 准备中' : (this.enabled ? '📷 追踪中' : '📷 视角追踪');
  }

  _syncUI(kind, message) {
    this._syncButton();
    if (this.status) this.status.textContent = message;
    if (this.dot) this.dot.dataset.state = kind;
  }
}
