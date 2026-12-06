import * as THREE from 'three';

const { clamp, damp } = THREE.MathUtils;
const poses = {
  bow: [-0.14, 0, 0],
  lean: [0.08, 0, -0.08],
  softTilt: [0, 0, -0.12],
  lookAway: [0.03, 0.18, 0.06],
  shyDown: [0.12, 0.06, 0.04],
  thoughtful: [0.06, -0.12, 0.03],
  reassure: [-0.05, 0, -0.06],
};

// 雪灯：以游戏的 Y 轴为上，脸部枢轴在 16.4 个场景单位。
// 多面灯身、瓷质圆罩和小灯芯不依赖贴图、骨架或外部模型。
export class DemoActor {
  constructor() {
    this.mesh = new THREE.Group();
    this.mesh.name = 'Snow Lantern';
    this.head = new THREE.Group();
    this.head.position.y = 16.4;
    this.mesh.add(this.head);
    this.target = [0, 0, 0];
    this.viewerMode = 'off';
    this.viewerX = 0;
    this.viewerY = 0;
    this.voiceLevel = 0;
    this.speaking = false;
    this.dancing = false;
    this.patTime = 0;
    this.time = 0;
    this.motion = matchMedia('(prefers-reduced-motion: reduce)');
    this.screenPoint = new THREE.Vector3();

    const porcelain = new THREE.MeshToonMaterial({ color: 0xe6ede7 });
    const jade = new THREE.MeshToonMaterial({ color: 0x4b8b96 });
    const bronze = new THREE.MeshToonMaterial({ color: 0xb79256 });
    const visor = new THREE.MeshToonMaterial({ color: 0x243c4d });
    const glow = new THREE.MeshBasicMaterial({ color: 0xfaf5d7 });
    const add = (parent, geometry, material, x, y, z) => {
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(x, y, z);
      parent.add(mesh);
      return mesh;
    };
    const body = new THREE.LatheGeometry([
      [0, 3.0], [1.65, 3.0], [2.92, 4.05], [3.38, 7.1],
      [2.94, 9.65], [1.78, 12.35], [1.22, 13.05], [0, 13.05],
    ].map(([x, y]) => new THREE.Vector2(x, y)), 8);
    add(this.mesh, body, jade, 0, 0, 0);
    add(this.mesh, new THREE.CylinderGeometry(1.35, 1.7, 0.5, 16), bronze, 0, 12.25, 0);
    add(this.mesh, new THREE.CylinderGeometry(0.48, 0.85, 1.48, 16), bronze, 0, 13.43, 0);
    add(this.mesh, new THREE.CylinderGeometry(3.09, 2.92, 0.23, 8), bronze, 0, 4.23, 0);
    add(this.mesh, new THREE.OctahedronGeometry(0.9), porcelain, 0, 9.72, 2.45).scale.z = 0.42;
    add(this.mesh, new THREE.OctahedronGeometry(0.46), glow, 0, 9.72, 2.76).scale.z = 0.5;

    const sphere = new THREE.SphereGeometry(1, 24, 16);
    add(this.head, sphere, porcelain, 0, 0, 0).scale.set(2.65, 2.32, 2.08);
    add(this.head, sphere, visor, 0, -0.12, 1.76).scale.set(2.06, 1.34, 0.47);
    this.eyes = [-0.78, 0.78].map((x) =>
      add(this.head, sphere, glow, x, 0.2, 2.18));
    for (const eye of this.eyes) eye.scale.set(0.22, 0.3, 0.08);
    this.mouth = add(this.head, sphere, glow, 0, -0.63, 2.194);
    this.mouth.scale.set(0.31, 0.064, 0.048);
    add(this.head, new THREE.CylinderGeometry(0.42, 0.71, 0.31, 8), bronze, 0, 2.08, 0);
    add(this.head, new THREE.OctahedronGeometry(0.52), jade, 0, 2.66, 0).scale.y = 1.27;
    this.wings = [-1, 1].map((side) => {
      const wing = add(this.mesh, new THREE.OctahedronGeometry(1), porcelain, side * 3.2, 9.3, 0.04);
      wing.scale.set(0.53, 1.44, 0.91);
      wing.rotation.z = side * 0.28;
      return wing;
    });
  }

  setPose(name) { this.target = poses[name] || [0, 0, 0]; }
  setExpression(name) { this.expression = name; }
  setInteractionState(state) { this.state = state; }
  speak(on) { this.speaking = on; }
  setVoiceLevel(level) { this.voiceLevel = clamp(level, 0, 1); }
  clearVoice() { this.voiceLevel = 0; this.speaking = false; }
  dance(on) { this.dancing = on; }
  pat() { this.patTime = 0.5; }
  setViewerMode(mode) { this.viewerMode = mode; }
  setViewerTracking(pose) {
    const visible = pose?.active && pose?.visible && !pose?.calibrating;
    this.viewerX = visible ? clamp(Number(pose.x) || 0, -1, 1) : 0;
    this.viewerY = visible ? clamp(Number(pose.y) || 0, -1, 1) : 0;
  }

  update(dt) {
    this.time += dt;
    this.patTime = Math.max(0, this.patTime - dt);
    const reduced = this.motion.matches;
    const tracking = !reduced && this.viewerMode !== 'off' ? 0.12 : 0;
    const [x, y, z] = reduced ? [0, 0, 0] : this.target;
    const dancing = !reduced && this.dancing;
    const pat = reduced ? 0 : this.patTime * 0.26;
    const lean = dancing ? Math.sin(this.time * 2.6) * 0.12 : 0;
    this.head.rotation.x = damp(this.head.rotation.x, x + this.viewerY * tracking + pat, 14, dt);
    this.head.rotation.y = damp(this.head.rotation.y, y + this.viewerX * tracking, 14, dt);
    this.head.rotation.z = damp(this.head.rotation.z, z, 14, dt);
    this.mesh.rotation.z = damp(this.mesh.rotation.z, lean, 10, dt);
    for (let i = 0; i < this.wings.length; i++) {
      const angle = (i === 0 ? -1 : 1) * (0.28 + (this.state === 'speaking' && !reduced ? 0.13 : 0));
      this.wings[i].rotation.z = damp(this.wings[i].rotation.z, angle, 14, dt);
    }
    const blink = !reduced && this.time % 4.7 > 4.58;
    const eyeHeight = blink ? 0.055 : (this.expression === 'shy' ? 0.22 : 0.3);
    for (const eye of this.eyes) eye.scale.y = damp(eye.scale.y, eyeHeight, 22, dt);
    const simulated = this.speaking && !reduced ? Math.sin(this.time * 18) ** 2 * 0.22 : 0;
    const opening = Math.max(this.voiceLevel, simulated);
    this.mouth.scale.y = damp(this.mouth.scale.y, 0.064 + opening * 0.31, 18, dt);
  }

  headScreenPos(camera, width, height) {
    this.head.getWorldPosition(this.screenPoint).project(camera);
    if (this.screenPoint.z > 1) return null;
    return { x: (this.screenPoint.x + 1) * width * 0.5, y: (1 - this.screenPoint.y) * height * 0.5 };
  }
}
