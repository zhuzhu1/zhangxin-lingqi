import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import {
  DrawingUtils,
  FaceDetector,
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

const MODEL_URL = "./vendor/models/hand_landmarker.task";
const FACE_MODEL_URL = "./vendor/models/blaze_face_short_range.tflite";
const VISION_WASM_URL = "./vendor/mediapipe/wasm";
const AVATAR_URL = "./q-avatar.png";
const PARTICLE_COUNT = 2400;
const ELEMENTS = [
  { id: "metal", name: "金", color: "#e8d48b", comment: "金气偏锐，适合走剑修或炼器一路。" },
  { id: "wood", name: "木", color: "#7dcea0", comment: "木气绵长，适合养息、丹道或阵法。" },
  { id: "water", name: "水", color: "#7eb6ff", comment: "水气圆融，适合幻术、御水或以柔克刚。" },
  { id: "fire", name: "火", color: "#ff7a59", comment: "火气偏旺，适合走刚猛一路。" },
  { id: "earth", name: "土", color: "#d2b48c", comment: "土气沉厚，适合守御、炼体或稳扎稳打。" },
];

const els = {
  canvas: document.getElementById("scene"),
  startScreen: document.getElementById("start-screen"),
  startBtn: document.getElementById("start-btn"),
  demoBtn: document.getElementById("demo-btn"),
  startError: document.getElementById("start-error"),
  hud: document.getElementById("hud"),
  hint: document.getElementById("hint"),
  chip: document.getElementById("mode-chip"),
  cameraPanel: document.getElementById("camera-panel"),
  video: document.getElementById("webcam"),
  overlay: document.getElementById("overlay"),
  trackState: document.getElementById("track-state"),
  fallback: document.getElementById("fallback"),
  testPanel: document.getElementById("test-panel"),
  qiText: document.getElementById("qi-text"),
  qiBar: document.getElementById("qi-bar"),
  qiLabel: document.getElementById("qi-label"),
  resultCard: document.getElementById("result-card"),
  resultGrade: document.getElementById("result-grade"),
  resultRoots: document.getElementById("result-roots"),
  resultComment: document.getElementById("result-comment"),
  resultMeta: document.getElementById("result-meta"),
  retestBtn: document.getElementById("retest-btn"),
  leaveTestBtn: document.getElementById("leave-test-btn"),
};

const state = {
  mode: "mist",
  testing: false,
  testPhase: "wait",
  charging: false,
  demoCharging: false,
  fistHeld: false,
  sealed: false,
  demo: false,
  running: false,
  handPresent: false,
  lastVideoTime: -1,
  lastDetectTs: 0,
  palmX: 0.5,
  palmY: 0.5,
  lastPalmX: 0.5,
  lastPalmY: 0.5,
  jitter: 0,
  openness: 0,
  yawSpeed: 0.16,
  dragging: false,
  lastPointerX: 0,
  charge: 0,
  purity: 0.35,
  affinity: { metal: 0.2, wood: 0.2, water: 0.2, fire: 0.2, earth: 0.2 },
};

const renderer = new THREE.WebGLRenderer({
  canvas: els.canvas,
  antialias: true,
  alpha: false,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ReinhardToneMapping;
renderer.toneMappingExposure = 1.35;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x05070b);
scene.fog = new THREE.FogExp2(0x05070b, 0.018);

const camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 120);
camera.position.set(0, 0.3, 28);

const root = new THREE.Group();
scene.add(root);

scene.add(new THREE.AmbientLight(0xb8fff2, 0.38));
const keyLight = new THREE.PointLight(0x8ce7d8, 16, 60);
keyLight.position.set(8, 10, 12);
scene.add(keyLight);
const goldLight = new THREE.PointLight(0xf3e0a6, 10, 40);
goldLight.position.set(-6, 2, 8);
scene.add(goldLight);

const particles = createParticles();
root.add(particles.points);

const core = createCore();
core.visible = false;
root.add(core);

const rings = createRings();
rings.visible = false;
root.add(rings);

const swords = createSwords();
swords.visible = false;
root.add(swords);

const stone = createSpiritStone();
root.add(stone);

const bagua = createBagua();
scene.add(bagua);
let baguaSpin = 0;

const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
composer.addPass(
  new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight), 0.78, 0.46, 0.16)
);
composer.addPass(new OutputPass());

let handLandmarker = null;
let faceDetector = null;
let drawingUtils = null;
let avatarImage = null;
let lastFaceBox = null;
const overlayCtx = els.overlay.getContext("2d");
const clock = new THREE.Clock();
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
}

function palmSize(landmarks) {
  return Math.max(dist(landmarks[0], landmarks[9]), 0.0001);
}

function classifyLandmarks(landmarks) {
  const size = palmSize(landmarks);
  const openness =
    ([8, 12, 16, 20].reduce((sum, index) => sum + dist(landmarks[index], landmarks[0]), 0) / 4) / size;
  const extended = [8, 12, 16, 20].filter((tip, i) => {
    const pip = [6, 10, 14, 18][i];
    return dist(landmarks[tip], landmarks[0]) > dist(landmarks[pip], landmarks[0]) + size * 0.12;
  }).length;

  let gesture = "unknown";
  if (extended <= 1 || openness < 1.45) gesture = "fist";
  else if (extended >= 3 || openness > 1.85) gesture = "palm";

  return { gesture, openness, extended };
}

function makeDotTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, "rgba(255,255,255,1)");
  gradient.addColorStop(0.28, "rgba(180,255,240,0.9)");
  gradient.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(canvas);
}

function coreTarget(index) {
  const t = index / (PARTICLE_COUNT - 1);
  const radius = 1.15 + (index % 7) * 0.08;
  const theta = t * Math.PI * 18;
  const phi = Math.acos(2 * ((index * 0.618) % 1) - 1);
  return new THREE.Vector3(
    radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.sin(theta)
  );
}

function mistTarget(index) {
  const seed = index * 12.9898;
  const rand = (n) => {
    const x = Math.sin(seed + n * 78.233) * 43758.5453;
    return x - Math.floor(x);
  };
  const radius = 7 + rand(1) * 13;
  const theta = rand(2) * Math.PI * 2;
  const phi = Math.acos(2 * rand(3) - 1);
  return new THREE.Vector3(
    radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi) * 0.72,
    radius * Math.sin(phi) * Math.sin(theta)
  );
}

function stoneTarget(index) {
  const t = index / PARTICLE_COUNT;
  const angle = t * Math.PI * 22;
  const radius = 2.4 + (index % 5) * 0.18;
  return new THREE.Vector3(Math.cos(angle) * radius, Math.sin(t * 14) * 1.6, Math.sin(angle) * radius);
}

function particleColor(index) {
  const palette = [
    new THREE.Color("#8ce7d8"),
    new THREE.Color("#f3e0a6"),
    new THREE.Color("#7eb6ff"),
    new THREE.Color("#d8fff6"),
    new THREE.Color("#e8d48b"),
  ];
  return palette[index % palette.length];
}

function createParticles() {
  const positions = new Float32Array(PARTICLE_COUNT * 3);
  const colors = new Float32Array(PARTICLE_COUNT * 3);
  const core = [];
  const mist = [];
  const stone = [];
  const drift = [];

  for (let i = 0; i < PARTICLE_COUNT; i += 1) {
    const corePos = coreTarget(i);
    const mistPos = mistTarget(i);
    core.push(corePos);
    mist.push(mistPos);
    stone.push(stoneTarget(i));
    drift.push(new THREE.Vector3((Math.random() - 0.5) * 0.02, (Math.random() - 0.5) * 0.02, (Math.random() - 0.5) * 0.02));
    positions[i * 3] = mistPos.x;
    positions[i * 3 + 1] = mistPos.y;
    positions[i * 3 + 2] = mistPos.z;
    const color = particleColor(i);
    colors[i * 3] = color.r;
    colors[i * 3 + 1] = color.g;
    colors[i * 3 + 2] = color.b;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const material = new THREE.PointsMaterial({
    size: 0.26,
    map: makeDotTexture(),
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  });

  return {
    points: new THREE.Points(geometry, material),
    core,
    mist,
    stone,
    drift,
  };
}

function createCore() {
  const mesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.35, 32, 32),
    new THREE.MeshStandardMaterial({
      color: 0xf3e0a6,
      emissive: 0xc9a227,
      emissiveIntensity: 1.5,
      metalness: 0.55,
      roughness: 0.22,
    })
  );
  return mesh;
}

function createRings() {
  const group = new THREE.Group();
  [2.1, 2.7, 3.3].forEach((radius, index) => {
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(radius, 0.035, 10, 80),
      new THREE.MeshStandardMaterial({
        color: index === 1 ? 0xf3e0a6 : 0x8ce7d8,
        emissive: index === 1 ? 0xc9a227 : 0x2aa892,
        emissiveIntensity: 1.1,
        metalness: 0.4,
        roughness: 0.3,
      })
    );
    ring.rotation.x = Math.PI / 2.4 + index * 0.18;
    group.add(ring);
  });
  return group;
}

function createSwords() {
  const group = new THREE.Group();
  for (let i = 0; i < 6; i += 1) {
    const sword = new THREE.Group();
    const blade = new THREE.Mesh(
      new THREE.BoxGeometry(0.12, 1.8, 0.04),
      new THREE.MeshStandardMaterial({
        color: 0xd8fff6,
        emissive: 0x8ce7d8,
        emissiveIntensity: 0.8,
        metalness: 0.7,
        roughness: 0.2,
      })
    );
    const hilt = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.08, 0.08),
      new THREE.MeshStandardMaterial({ color: 0xd4af37, metalness: 0.6, roughness: 0.3 })
    );
    hilt.position.y = -0.78;
    sword.add(blade, hilt);
    const angle = (i / 6) * Math.PI * 2;
    sword.position.set(Math.cos(angle) * 4.1, Math.sin(i) * 0.4, Math.sin(angle) * 4.1);
    sword.lookAt(0, 0, 0);
    group.add(sword);
  }
  return group;
}

function createSpiritStone() {
  const mesh = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1.35, 0),
    new THREE.MeshStandardMaterial({
      color: 0x8ce7d8,
      emissive: 0x1d6f66,
      emissiveIntensity: 0.7,
      metalness: 0.35,
      roughness: 0.18,
      transparent: true,
      opacity: 0.92,
    })
  );
  mesh.visible = false;
  return mesh;
}

function drawTaiji(ctx, cx, cy, radius) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.clip();
  ctx.fillStyle = "#f4f1e4";
  ctx.fillRect(cx - radius, cy - radius, radius * 2, radius * 2);
  ctx.fillStyle = "#141414";
  ctx.beginPath();
  ctx.arc(cx, cy, radius, Math.PI / 2, Math.PI * 1.5);
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy - radius / 2, radius / 2, 0, Math.PI * 2);
  ctx.fillStyle = "#f4f1e4";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy + radius / 2, radius / 2, 0, Math.PI * 2);
  ctx.fillStyle = "#141414";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy - radius / 2, radius / 8, 0, Math.PI * 2);
  ctx.fillStyle = "#141414";
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy + radius / 2, radius / 8, 0, Math.PI * 2);
  ctx.fillStyle = "#f4f1e4";
  ctx.fill();
  ctx.restore();
}

function drawTrigram(ctx, lines, width, gap) {
  const lineWidth = width;
  const thickness = Math.max(7, width * 0.12);
  ctx.lineCap = "butt";
  ctx.strokeStyle = "#f3e0a6";
  ctx.lineWidth = thickness;
  lines.forEach((yang, index) => {
    const y = (index - 1) * gap;
    if (yang) {
      ctx.beginPath();
      ctx.moveTo(-lineWidth / 2, y);
      ctx.lineTo(lineWidth / 2, y);
      ctx.stroke();
      return;
    }
    const split = lineWidth * 0.16;
    ctx.beginPath();
    ctx.moveTo(-lineWidth / 2, y);
    ctx.lineTo(-split, y);
    ctx.moveTo(split, y);
    ctx.lineTo(lineWidth / 2, y);
    ctx.stroke();
  });
}

function makeBaguaTexture() {
  const size = 1024;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const cx = size / 2;
  const cy = size / 2;
  ctx.clearRect(0, 0, size, size);

  const glow = ctx.createRadialGradient(cx, cy, 80, cx, cy, 500);
  glow.addColorStop(0, "rgba(243, 224, 166, 0.18)");
  glow.addColorStop(0.55, "rgba(140, 231, 216, 0.1)");
  glow.addColorStop(1, "rgba(5, 7, 11, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, size, size);

  ctx.strokeStyle = "rgba(243, 224, 166, 0.92)";
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.arc(cx, cy, 470, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = "rgba(140, 231, 216, 0.7)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(cx, cy, 438, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, 268, 0, Math.PI * 2);
  ctx.stroke();

  const trigrams = [
    { name: "离", lines: [1, 0, 1] },
    { name: "坤", lines: [0, 0, 0] },
    { name: "兑", lines: [0, 1, 1] },
    { name: "乾", lines: [1, 1, 1] },
    { name: "坎", lines: [0, 1, 0] },
    { name: "艮", lines: [1, 0, 0] },
    { name: "震", lines: [0, 0, 1] },
    { name: "巽", lines: [1, 1, 0] },
  ];

  trigrams.forEach((trigram, index) => {
    const angle = -Math.PI / 2 + (index * Math.PI) / 4;
    ctx.save();
    ctx.translate(cx + Math.cos(angle) * 352, cy + Math.sin(angle) * 352);
    ctx.rotate(angle + Math.PI / 2);
    drawTrigram(ctx, trigram.lines, 92, 22);
    ctx.fillStyle = "rgba(244, 247, 242, 0.88)";
    ctx.font = "28px Songti SC, serif";
    ctx.textAlign = "center";
    ctx.fillText(trigram.name, 0, 58);
    ctx.restore();
  });

  drawTaiji(ctx, cx, cy, 168);
  ctx.strokeStyle = "rgba(243, 224, 166, 0.85)";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.arc(cx, cy, 168, 0, Math.PI * 2);
  ctx.stroke();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function createBagua() {
  const mesh = new THREE.Mesh(
    new THREE.CircleGeometry(5.6, 64),
    new THREE.MeshBasicMaterial({
      map: makeBaguaTexture(),
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      side: THREE.DoubleSide,
    })
  );
  mesh.position.z = -1.8;
  return mesh;
}

function resetTest() {
  state.charge = 0;
  state.purity = 0.35;
  state.testPhase = "wait";
  state.charging = false;
  state.demoCharging = false;
  state.fistHeld = false;
  state.sealed = false;
  state.affinity = { metal: 0.2, wood: 0.2, water: 0.2, fire: 0.2, earth: 0.2 };
  stone.material.color.set("#8ce7d8");
  stone.material.emissive.set("#1d6f66");
  els.qiText.textContent = "握拳注气，测一测灵根";
  updateQiMeter();
}

function enterTest() {
  state.testing = true;
  resetTest();
  els.testPanel.classList.remove("hidden");
  els.resultCard.classList.add("hidden");
  updateHud();
}

function leaveTest() {
  state.testing = false;
  resetTest();
  els.testPanel.classList.add("hidden");
  els.resultCard.classList.add("hidden");
  setMode("mist");
}

function setMode(mode) {
  if (state.testing) return;
  state.mode = mode;
  updateHud();
}

function updateQiMeter() {
  const percent = Math.round(state.charge * 100);
  els.qiBar.style.width = `${percent}%`;
  els.qiLabel.textContent = `灵气 ${percent}% · 纯度 ${Math.round(state.purity * 100)}%`;
}

function dominantElement() {
  return ELEMENTS.reduce((best, item) => (state.affinity[item.id] > state.affinity[best.id] ? item : best), ELEMENTS[0]);
}

function updateStoneColor() {
  const element = dominantElement();
  stone.material.color.set(element.color);
  stone.material.emissive.set(element.color);
}

function beginFistTest() {
  if (state.sealed) return;
  if (!state.testing) enterTest();
  state.fistHeld = true;
  state.testPhase = "charge";
}

function updateTestPhase() {
  if (!state.testing || state.sealed) return;
  const fistHeld = state.fistHeld || state.demoCharging;
  if (state.testPhase === "wait") {
    state.charging = false;
    return;
  }
  state.charging = state.testPhase === "charge" && fistHeld;
}

function updateCharge(delta) {
  if (!state.testing || state.sealed) return;
  updateTestPhase();
  if (!state.charging) {
    if (state.testPhase === "charge") {
      state.charge = Math.max(0, state.charge - delta * 0.04);
      els.qiText.textContent = "继续握拳注气";
    } else {
      els.qiText.textContent = "握拳注气，测一测灵根";
    }
    updateQiMeter();
    return;
  }

  const steady = Math.max(0, 1 - state.jitter * 7);
  state.purity = Math.min(1, state.purity + (steady - 0.35) * delta * 0.35);
  state.charge = Math.min(1, state.charge + delta * (0.2 + steady * 0.16));

  const band = Math.min(4, Math.floor(state.palmX * 5));
  ELEMENTS.forEach((element, index) => {
    const near = index === band ? 1 : 0.18;
    state.affinity[element.id] += delta * near * (0.45 + state.purity);
  });

  updateStoneColor();
  updateQiMeter();
  if (state.charge >= 1) {
    els.qiText.textContent = "灵气已满，测灵结果将现";
    sealRoot();
  } else {
    els.qiText.textContent = "注气中，尽量稳住拳头";
  }
}

function sealRoot() {
  if (!state.testing || state.sealed) return;
  if (state.charge < 0.55) {
    els.qiText.textContent = "灵气未足，继续握拳注气";
    return;
  }

  const ranked = [...ELEMENTS].sort((a, b) => state.affinity[b.id] - state.affinity[a.id]);
  const top = state.affinity[ranked[0].id];
  const second = state.affinity[ranked[1].id];
  let grade = "三灵根";
  let roots = ranked.slice(0, 3);

  if (state.purity < 0.4) {
    grade = "伪灵根";
    roots = ranked.slice(0, 3);
  } else if (state.purity > 0.82 && top > second * 1.35) {
    grade = "天灵根";
    roots = [ranked[0]];
  } else if (second > top * 0.72) {
    grade = "双灵根";
    roots = ranked.slice(0, 2);
  }

  state.sealed = true;
  state.testPhase = "sealed";
  state.charging = false;
  state.demoCharging = false;
  state.fistHeld = false;
  els.testPanel.classList.add("hidden");
  els.resultGrade.textContent = grade;
  els.resultRoots.textContent = roots.map((item) => item.name).join(" · ");
  els.resultComment.textContent = roots[0].comment;
  els.resultMeta.textContent = `纯度 ${Math.round(state.purity * 100)}% · 结果仅供娱乐，不代表真实资质`;
  els.resultCard.classList.remove("hidden");
  updateStoneColor();
  updateHud();
}

function updateHud() {
  if (state.testing) {
    els.chip.textContent = state.sealed ? "SEAL" : "TEST";
    els.hint.textContent = state.sealed ? "测灵已完成，可再测一次或返回修炼" : "测灵中 · 握住拳头注气，松开可暂停";
    return;
  }

  els.chip.textContent = "MIST";
  if (!state.handPresent && !state.demo) {
    els.hint.textContent = "把手放到镜头前，张掌散作星雾，握拳测灵根";
  } else {
    els.hint.textContent = "张掌 · 灵气散作周天星雾，握拳测灵根，左右移动可旋转";
  }
}

function applyGesture(result) {
  state.openness = state.openness + (result.openness - state.openness) * 0.22;
  if (result.gesture === "fist") {
    if (state.sealed) return;
    beginFistTest();
    return;
  }
  state.fistHeld = false;
  if (result.gesture === "palm") {
    if (state.testing && !state.sealed) leaveTest();
    else if (!state.testing) setMode("mist");
  }
}

function makeAvatarCutout(image) {
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth || image.width;
  canvas.height = image.naturalHeight || image.height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(image, 0, 0);
  const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const data = pixels.data;
  const seen = new Uint8Array(canvas.width * canvas.height);
  const stack = [];

  const isBg = (index) => {
    const offset = index * 4;
    return data[offset] > 236 && data[offset + 1] > 236 && data[offset + 2] > 236;
  };

  for (let x = 0; x < canvas.width; x += 1) {
    stack.push(x, x + (canvas.height - 1) * canvas.width);
  }
  for (let y = 0; y < canvas.height; y += 1) {
    stack.push(y * canvas.width, canvas.width - 1 + y * canvas.width);
  }

  while (stack.length) {
    const index = stack.pop();
    if (index < 0 || index >= seen.length || seen[index] || !isBg(index)) continue;
    seen[index] = 1;
    data[index * 4 + 3] = 0;
    const x = index % canvas.width;
    if (x > 0) stack.push(index - 1);
    if (x < canvas.width - 1) stack.push(index + 1);
    if (index >= canvas.width) stack.push(index - canvas.width);
    if (index < canvas.width * (canvas.height - 1)) stack.push(index + canvas.width);
  }

  ctx.putImageData(pixels, 0, 0);
  return canvas;
}

function loadAvatar() {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      avatarImage = makeAvatarCutout(image);
      resolve(avatarImage);
    };
    image.onerror = reject;
    image.src = AVATAR_URL;
  });
}

function updateFaceBox(detections) {
  const detection = detections && detections[0];
  const box = detection && detection.boundingBox;
  if (!box || !els.video.videoWidth) {
    lastFaceBox = null;
    return;
  }

  const next = {
    x: box.originX / els.video.videoWidth,
    y: box.originY / els.video.videoHeight,
    w: box.width / els.video.videoWidth,
    h: box.height / els.video.videoHeight,
  };

  if (!lastFaceBox) {
    lastFaceBox = next;
    return;
  }

  lastFaceBox = {
    x: lastFaceBox.x + (next.x - lastFaceBox.x) * 0.35,
    y: lastFaceBox.y + (next.y - lastFaceBox.y) * 0.35,
    w: lastFaceBox.w + (next.w - lastFaceBox.w) * 0.35,
    h: lastFaceBox.h + (next.h - lastFaceBox.h) * 0.35,
  };
}

function drawAvatarCover(width, height) {
  if (!lastFaceBox) return;

  const cx = (lastFaceBox.x + lastFaceBox.w / 2) * width;
  const cy = (lastFaceBox.y + lastFaceBox.h / 2) * height - lastFaceBox.h * height * 0.08;
  const size = Math.max(lastFaceBox.w * width, lastFaceBox.h * height) * 1.72;

  overlayCtx.save();
  overlayCtx.beginPath();
  overlayCtx.ellipse(cx, cy, size * 0.52, size * 0.58, 0, 0, Math.PI * 2);
  overlayCtx.clip();
  overlayCtx.fillStyle = "#0b1418";
  overlayCtx.fill();
  if (avatarImage) {
    overlayCtx.drawImage(avatarImage, cx - size / 2, cy - size / 2, size, size);
  }
  overlayCtx.restore();
}

function drawPreview(landmarksList) {
  const width = els.overlay.clientWidth || 168;
  const height = els.overlay.clientHeight || 126;
  if (els.overlay.width !== width || els.overlay.height !== height) {
    els.overlay.width = width;
    els.overlay.height = height;
  }

  overlayCtx.clearRect(0, 0, width, height);
  if (els.video.readyState >= 2) {
    overlayCtx.drawImage(els.video, 0, 0, width, height);
  }

  if (lastFaceBox) {
    drawAvatarCover(width, height);
  } else if (els.video.readyState >= 2) {
    overlayCtx.save();
    overlayCtx.filter = "blur(12px)";
    overlayCtx.drawImage(els.video, -10, -10, width + 20, height + 20);
    overlayCtx.restore();
  }

  if (!drawingUtils || !landmarksList.length) return;
  for (const landmarks of landmarksList) {
    drawingUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
      color: "#8ce7d8",
      lineWidth: 2,
    });
    drawingUtils.drawLandmarks(landmarks, { color: "#f4fff9", radius: 2 });
  }
}

function processHands(result) {
  const landmarksList = result.landmarks || [];
  state.handPresent = landmarksList.length > 0;
  drawPreview(landmarksList);
  els.trackState.textContent = state.handPresent ? "已识别到手部" : "等待手部";

  if (!state.handPresent) {
    state.charging = false;
    state.fistHeld = false;
    updateHud();
    return;
  }

  const landmarks = landmarksList[0];
  state.palmX = 1 - landmarks[9].x;
  state.palmY = landmarks[9].y;
  const move = Math.hypot(state.palmX - state.lastPalmX, state.palmY - state.lastPalmY);
  state.jitter = state.jitter + (move - state.jitter) * 0.25;
  state.lastPalmX = state.palmX;
  state.lastPalmY = state.palmY;
  applyGesture(classifyLandmarks(landmarks));
  updateHud();
}

async function createVision() {
  return FilesetResolver.forVisionTasks(VISION_WASM_URL);
}

async function createLandmarker(vision) {
  const options = {
    runningMode: "VIDEO",
    numHands: 1,
  };
  try {
    return await HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    });
  } catch (error) {
    return HandLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    });
  }
}

async function createFaceDetector(vision) {
  const options = {
    runningMode: "VIDEO",
    minDetectionConfidence: 0.5,
  };
  try {
    return await FaceDetector.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: "GPU" },
    });
  } catch (error) {
    return FaceDetector.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: "CPU" },
    });
  }
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  els.video.srcObject = stream;
  await els.video.play();
}

function enterExperience({ demo }) {
  state.demo = demo;
  state.running = true;
  els.startScreen.classList.add("hidden");
  els.hud.classList.remove("hidden");
  els.fallback.classList.toggle("hidden", !demo);
  els.cameraPanel.classList.toggle("hidden", demo);
  setMode("mist");
}

function showStartError(message) {
  els.startError.textContent = message;
  els.startError.classList.remove("hidden");
}

function rotateBy(amount) {
  root.rotation.y += amount * 0.28;
  state.yawSpeed = amount;
  if (state.testing && !state.sealed) {
    state.palmX = Math.min(0.95, Math.max(0.05, state.palmX + amount * 0.04));
  }
}

function updateRotation(delta) {
  if (state.dragging) {
    root.rotation.y += state.yawSpeed;
    state.yawSpeed = 0;
  } else if (state.handPresent) {
    const offset = state.palmX - 0.5;
    state.yawSpeed = Math.abs(offset) > 0.06 ? offset * 2.8 : 0;
    root.rotation.y += state.yawSpeed * delta;
    root.rotation.x += ((0.5 - state.palmY) * 0.28 - root.rotation.x) * 0.05;
  } else if (Math.abs(state.yawSpeed) > 0.35) {
    root.rotation.y += state.yawSpeed * delta;
    state.yawSpeed *= 0.94;
    root.rotation.x += (0 - root.rotation.x) * 0.04;
  } else {
    const idle = reduceMotion ? 0.06 : 0.16;
    state.yawSpeed += (idle - state.yawSpeed) * 0.04;
    root.rotation.y += state.yawSpeed * delta;
    root.rotation.x += (0 - root.rotation.x) * 0.04;
  }

  rings.rotation.y += delta * 0.35;
  rings.rotation.z += delta * 0.12;
  swords.rotation.y -= delta * 0.45;
  core.rotation.y += delta * 0.4;
  stone.rotation.y += delta * 0.5;
  baguaSpin -= delta * 0.18;
  bagua.quaternion.copy(camera.quaternion);
  bagua.rotateZ(baguaSpin);
}

function particleTarget(index) {
  if (state.testing) return particles.stone[index];
  return particles.mist[index];
}

function updateParticles(delta) {
  const positions = particles.points.geometry.attributes.position.array;
  const lerp = reduceMotion ? 0.06 : state.testing ? 0.14 : 0.08;

  for (let i = 0; i < PARTICLE_COUNT; i += 1) {
    const target = particleTarget(i);
    const ix = i * 3;
    if (!state.testing) {
      particles.mist[i].add(particles.drift[i]);
      if (particles.mist[i].length() > 22) particles.mist[i].multiplyScalar(0.98);
    }
    positions[ix] += (target.x - positions[ix]) * lerp;
    positions[ix + 1] += (target.y - positions[ix + 1]) * lerp;
    positions[ix + 2] += (target.z - positions[ix + 2]) * lerp;
  }
  particles.points.geometry.attributes.position.needsUpdate = true;

  updateCharge(delta);
  updateRotation(delta);

  core.visible = false;
  rings.visible = false;
  swords.visible = false;
  stone.visible = state.testing;
  bagua.visible = true;
}

function detectHands() {
  if (!handLandmarker || state.demo || els.video.readyState < 2) return;
  if (els.video.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = els.video.currentTime;
  const timestamp = Math.max(performance.now(), state.lastDetectTs + 1);
  state.lastDetectTs = timestamp;
  const result = handLandmarker.detectForVideo(els.video, timestamp);
  if (faceDetector) {
    const faceResult = faceDetector.detectForVideo(els.video, timestamp);
    updateFaceBox(faceResult.detections || []);
  }
  processHands(result);
}

function animate() {
  const delta = clock.getDelta();
  if (state.running) {
    detectHands();
    updateParticles(delta);
  }
  composer.render();
  requestAnimationFrame(animate);
}

function onResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.position.z = window.innerWidth < 720 ? 36 : 30;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
}

els.startBtn.addEventListener("click", async () => {
  els.startBtn.disabled = true;
  els.startError.classList.add("hidden");
  try {
    if (!handLandmarker) {
      els.startBtn.textContent = "正在加载识别模型…";
      const vision = await createVision();
      handLandmarker = await createLandmarker(vision);
      drawingUtils = new DrawingUtils(overlayCtx);
      try {
        faceDetector = await createFaceDetector(vision);
      } catch (error) {
        faceDetector = null;
      }
      try {
        await loadAvatar();
      } catch (error) {
        avatarImage = null;
      }
    }
    els.startBtn.textContent = "正在打开摄像头…";
    await startCamera();
    enterExperience({ demo: false });
  } catch (error) {
    showStartError("摄像头或手势模型没有准备好。可以改用无摄像头演示，或检查浏览器权限后重试。");
    els.startBtn.disabled = false;
    els.startBtn.textContent = "开启摄像头";
  }
});

els.demoBtn.addEventListener("click", () => {
  enterExperience({ demo: true });
});

els.retestBtn.addEventListener("click", enterTest);
els.leaveTestBtn.addEventListener("click", leaveTest);

els.fallback.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  if (button.dataset.mode === "mist") {
    if (state.testing) leaveTest();
    else setMode("mist");
  }
  if (button.dataset.action === "fist-test") {
    beginFistTest();
    state.demoCharging = true;
    state.jitter = 0.04;
  }
  if (button.dataset.rotate === "left") rotateBy(-1.8);
  if (button.dataset.rotate === "right") rotateBy(1.8);
});

els.canvas.addEventListener("pointerdown", (event) => {
  if (!state.running) return;
  state.dragging = true;
  state.lastPointerX = event.clientX;
  els.canvas.setPointerCapture(event.pointerId);
});

els.canvas.addEventListener("pointermove", (event) => {
  if (!state.dragging) return;
  const dx = event.clientX - state.lastPointerX;
  state.lastPointerX = event.clientX;
  state.yawSpeed = dx * 0.01;
});

els.canvas.addEventListener("pointerup", () => {
  state.dragging = false;
});

els.canvas.addEventListener("pointercancel", () => {
  state.dragging = false;
});

window.addEventListener("keydown", (event) => {
  if (!state.running) return;
  if (event.key === "1") {
    if (state.testing) leaveTest();
    else setMode("mist");
  }
  if (event.key === "2") {
    beginFistTest();
    if (state.demo) {
      state.demoCharging = true;
      state.jitter = 0.04;
    }
  }
  if (event.key === "ArrowLeft") rotateBy(-1.8);
  if (event.key === "ArrowRight") rotateBy(1.8);
});

window.addEventListener("resize", onResize);

window.__gestureQi = {
  classifyLandmarks,
  setMode,
  rotateBy,
  enterTest,
  sealRoot,
  beginFistTest,
  getState: () => ({ ...state, rotationY: root.rotation.y, faceBox: lastFaceBox, hasAvatar: !!avatarImage }),
};

onResize();
updateHud();
animate();
