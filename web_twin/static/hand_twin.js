/**
 * 3D Hand Tremor Digital Twin Frontend (Three.js + WebSocket + Live Canvas Graphs)
 *
 * Connects to FastAPI WS /ws/telemetry (~50 Hz) to animate an articulated 3D
 * forearm + dorsal MPU9250 sensor + wrist pivot + 5 multi-joint fingers,
 * modulate forearm MyoWare EMG muscle glow, and render synchronized live
 * Accelerometer, Gyroscope, EMG Envelope, and 0-20 Hz Frequency Spectrum charts.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ---------------------------------------------------------------------------
// Global UI & Telemetry State
// ---------------------------------------------------------------------------
const HISTORY_LEN = 220; // ~4.4 s at 50 Hz
const history = {
  ax: [], ay: [], az: [],
  gx: [], gy: [], gz: [],
  emg: [],
  specFreqs: [],
  specPower: [],
  domFreq: 0.0,
};

let latestFrame = {
  pitch_rad: 0, roll_rad: 0, yaw_rad: 0,
  finger_curl: 0.16, emg_v: 0.25,
  dominant_freq_hz: 0, accel_rms_g: 0, gyro_rms_dps: 0,
  intensity_tier: "None", data_source: "manual", is_simulated: true,
};

let activeMode = "manual";
let csvPlaying = true;
let ws = null;

// ---------------------------------------------------------------------------
// 1. Three.js Articulated 3D Forearm & Hand Rig
// ---------------------------------------------------------------------------
const container = document.getElementById("canvas-container");
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
  42,
  Math.max(container.clientWidth, 300) / Math.max(container.clientHeight, 300),
  0.1,
  100
);
camera.position.set(2.8, 2.0, 3.6);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.shadowMap.enabled = true;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0.4, 0.15, 0);
controls.update();

// Lighting & Reference Grid
scene.add(new THREE.AmbientLight(0xdbeafe, 0.65));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(4, 7, 5);
keyLight.castShadow = true;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
rimLight.position.set(-5, 3, -4);
scene.add(rimLight);

const gridHelper = new THREE.GridHelper(10, 20, 0x1e3a5f, 0x132038);
gridHelper.position.y = -1.15;
scene.add(gridHelper);

// Shared Materials
const skinMat = new THREE.MeshStandardMaterial({
  color: 0xcbd5e1,
  roughness: 0.45,
  metalness: 0.12,
});
const jointMat = new THREE.MeshStandardMaterial({
  color: 0x38bdf8,
  roughness: 0.35,
  metalness: 0.35,
});
const forearmBaseMat = new THREE.MeshStandardMaterial({
  color: 0x64748b,
  roughness: 0.55,
  metalness: 0.15,
});
const muscleGlowMat = new THREE.MeshStandardMaterial({
  color: 0x10b981,
  emissive: 0x10b981,
  emissiveIntensity: 0.2,
  roughness: 0.3,
  metalness: 0.1,
  transparent: true,
  opacity: 0.85,
});
const pcbMat = new THREE.MeshStandardMaterial({
  color: 0x0f766e,
  roughness: 0.35,
  metalness: 0.4,
});
const chipMat = new THREE.MeshStandardMaterial({
  color: 0x0f172a,
  roughness: 0.4,
  metalness: 0.6,
});

// Root arm assembly
const armRoot = new THREE.Group();
scene.add(armRoot);

// Forearm extending along -X toward wrist at origin (0, 0, 0)
const forearmGeo = new THREE.CylinderGeometry(0.30, 0.42, 2.3, 24);
forearmGeo.rotateZ(Math.PI / 2);
const forearmMesh = new THREE.Mesh(forearmGeo, forearmBaseMat);
forearmMesh.position.set(-1.35, 0, 0);
armRoot.add(forearmMesh);

// Forearm flexor & extensor muscle belly overlays driven by MyoWare EMG envelope
const muscleGeo = new THREE.CapsuleGeometry(0.14, 1.05, 8, 16);
muscleGeo.rotateZ(Math.PI / 2);
const extensorGlow = new THREE.Mesh(muscleGeo, muscleGlowMat);
extensorGlow.position.set(-1.3, 0.24, 0.05);
armRoot.add(extensorGlow);

const flexorGlow = new THREE.Mesh(muscleGeo, muscleGlowMat);
flexorGlow.position.set(-1.3, -0.24, -0.05);
armRoot.add(flexorGlow);

// MyoWare EMG Sensor Pad visual on forearm
const emgPad = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.08, 0.28), pcbMat);
emgPad.position.set(-1.35, 0.38, 0.05);
armRoot.add(emgPad);

// Wrist Pivot Group (rotates with pitch, roll, yaw)
const wristGroup = new THREE.Group();
wristGroup.position.set(-0.15, 0, 0);
armRoot.add(wristGroup);

const wristJoint = new THREE.Mesh(new THREE.SphereGeometry(0.28, 20, 20), jointMat);
wristGroup.add(wristJoint);

// Palm Mesh
const palmGroup = new THREE.Group();
palmGroup.position.set(0.62, 0, 0);
wristGroup.add(palmGroup);

const palmMesh = new THREE.Mesh(new THREE.BoxGeometry(1.05, 0.24, 0.92), skinMat);
palmGroup.add(palmMesh);

// Dorsal MPU9250 6-Axis IMU Breakout Module on back of hand
const imuGroup = new THREE.Group();
imuGroup.position.set(0.0, 0.16, 0.0);
palmGroup.add(imuGroup);

const imuBoard = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.06, 0.34), pcbMat);
imuGroup.add(imuBoard);

const imuIC = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.04, 0.14), chipMat);
imuIC.position.set(0, 0.045, 0);
imuGroup.add(imuIC);

const imuAxes = new THREE.AxesHelper(0.45);
imuAxes.position.set(0, 0.06, 0);
imuGroup.add(imuAxes);

// Build 5 Articulated Multi-Joint Fingers
const fingerRigs = [];

function createFinger(name, baseX, baseZ, lengths, radius, isThumb = false) {
  const root = new THREE.Group();
  root.position.set(baseX, 0.0, baseZ);
  if (isThumb) {
    root.rotation.y = 0.65;
    root.rotation.z = -0.22;
  }
  palmGroup.add(root);

  const joints = [];
  let parent = root;
  let offsetX = 0;

  lengths.forEach((segLen, idx) => {
    const jGroup = new THREE.Group();
    jGroup.position.set(offsetX, 0, 0);
    parent.add(jGroup);

    const knuckle = new THREE.Mesh(
      new THREE.SphereGeometry(radius * (1 - idx * 0.08), 14, 14),
      jointMat
    );
    jGroup.add(knuckle);

    const phalanxGeo = new THREE.CapsuleGeometry(radius * (0.92 - idx * 0.08), segLen, 6, 12);
    phalanxGeo.rotateZ(Math.PI / 2);
    const phalanx = new THREE.Mesh(phalanxGeo, skinMat);
    phalanx.position.set(segLen * 0.5 + radius * 0.25, 0, 0);
    jGroup.add(phalanx);

    joints.push(jGroup);
    parent = jGroup;
    offsetX = segLen + radius * 0.55;
  });

  fingerRigs.push({ name, root, joints, isThumb });
}

// 4 fingers along +X palm edge + opposable thumb on +Z side
createFinger("index",  0.54,  0.34, [0.34, 0.24, 0.18], 0.082, false);
createFinger("middle", 0.56,  0.11, [0.38, 0.26, 0.20], 0.085, false);
createFinger("ring",   0.54, -0.12, [0.35, 0.24, 0.18], 0.080, false);
createFinger("pinky",  0.50, -0.34, [0.27, 0.19, 0.15], 0.072, false);
createFinger("thumb",  0.08,  0.48, [0.30, 0.23],       0.095, true);

// Camera Presets
function setCameraPreset(preset) {
  if (preset === "perspective") {
    camera.position.set(2.8, 2.0, 3.6);
    controls.target.set(0.4, 0.15, 0);
  } else if (preset === "side") {
    camera.position.set(0.3, 0.35, 4.4);
    controls.target.set(0.3, 0.1, 0);
  } else if (preset === "top") {
    camera.position.set(0.3, 4.8, 0.01);
    controls.target.set(0.3, 0.0, 0);
  }
  controls.update();
}

document.getElementById("cam-perspective").addEventListener("click", () => setCameraPreset("perspective"));
document.getElementById("cam-side").addEventListener("click", () => setCameraPreset("side"));
document.getElementById("cam-top").addEventListener("click", () => setCameraPreset("top"));

window.addEventListener("resize", () => {
  const w = Math.max(container.clientWidth, 280);
  const h = Math.max(container.clientHeight, 280);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

// Smooth 60 FPS Render Loop
const hudPitch = document.getElementById("hud-pitch");
const hudRoll = document.getElementById("hud-roll");
const hudYaw = document.getElementById("hud-yaw");
const hudEmg = document.getElementById("hud-emg");

function animate3D() {
  requestAnimationFrame(animate3D);

  // Smoothly interpolate wrist orientation to prevent visual jitter
  const lerp = 0.38;
  wristGroup.rotation.z += (latestFrame.pitch_rad - wristGroup.rotation.z) * lerp; // Flexion/Extension
  wristGroup.rotation.x += (latestFrame.roll_rad - wristGroup.rotation.x) * lerp;  // Pronation/Supination
  wristGroup.rotation.y += (latestFrame.yaw_rad - wristGroup.rotation.y) * lerp;   // Radial/Ulnar Yaw

  // Finger curl articulation
  const curl = latestFrame.finger_curl;
  for (const rig of fingerRigs) {
    if (rig.isThumb) {
      rig.joints[0].rotation.z = -0.15 - curl * 0.65;
      rig.joints[1].rotation.z = -0.10 - curl * 0.55;
      rig.root.rotation.y = 0.55 + curl * 0.45;
    } else {
      const idxBoost = rig.name === "index" ? 1.15 : 0.9;
      rig.joints[0].rotation.z = -curl * 0.72 * idxBoost;
      rig.joints[1].rotation.z = -curl * 0.85 * idxBoost;
      rig.joints[2].rotation.z = -curl * 0.55 * idxBoost;
    }
  }

  // Dynamic MyoWare EMG muscle-activation glow on forearm
  const emgNorm = Math.min(1.0, Math.max(0.0, (latestFrame.emg_v - 0.15) / 1.8));
  const glowColor = new THREE.Color().setHSL(0.42 - emgNorm * 0.38, 0.85, 0.48);
  muscleGlowMat.color.copy(glowColor);
  muscleGlowMat.emissive.copy(glowColor);
  muscleGlowMat.emissiveIntensity = 0.15 + emgNorm * 1.45;
  muscleGlowMat.opacity = 0.35 + emgNorm * 0.55;

  hudPitch.textContent = `${(wristGroup.rotation.z * 57.2958).toFixed(1)}°`;
  hudRoll.textContent = `${(wristGroup.rotation.x * 57.2958).toFixed(1)}°`;
  hudYaw.textContent = `${(wristGroup.rotation.y * 57.2958).toFixed(1)}°`;
  hudEmg.textContent = `${latestFrame.emg_v.toFixed(2)} V`;

  controls.update();
  renderer.render(scene, camera);
}
animate3D();

// ---------------------------------------------------------------------------
// 2. Synchronized 2D Canvas Live Scrolling Charts
// ---------------------------------------------------------------------------
const ctxAccel = document.getElementById("chart-accel").getContext("2d");
const ctxGyro = document.getElementById("chart-gyro").getContext("2d");
const ctxEmg = document.getElementById("chart-emg").getContext("2d");
const ctxFft = document.getElementById("chart-fft").getContext("2d");

function drawTimeSeries(ctx, seriesList, yMin, yMax, refLines = []) {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Subtle horizontal grid
  ctx.strokeStyle = "#1c2942";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#64748b";
  ctx.font = "10px Consolas, monospace";
  for (let i = 0; i <= 4; i++) {
    const y = 10 + (i / 4) * (h - 22);
    ctx.beginPath();
    ctx.moveTo(36, y);
    ctx.lineTo(w - 8, y);
    ctx.stroke();
    const val = yMax - (i / 4) * (yMax - yMin);
    ctx.fillText(val.toFixed(1), 4, y + 3);
  }

  // Optional reference lines (e.g., 3.25 V ADC saturation threshold)
  for (const ref of refLines) {
    const ry = 10 + ((yMax - ref.y) / (yMax - yMin)) * (h - 22);
    ctx.save();
    ctx.strokeStyle = ref.color;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(36, ry);
    ctx.lineTo(w - 8, ry);
    ctx.stroke();
    ctx.restore();
  }

  const plotW = w - 44;
  const plotH = h - 22;

  for (const s of seriesList) {
    const data = s.data;
    if (data.length < 2) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < data.length; i++) {
      const x = 36 + (i / (HISTORY_LEN - 1)) * plotW;
      const clamped = Math.min(yMax, Math.max(yMin, data[i]));
      const y = 10 + ((yMax - clamped) / (yMax - yMin)) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

function drawSpectrum(ctx, freqs, power, domFreq) {
  const w = ctx.canvas.width;
  const h = ctx.canvas.height;
  ctx.clearRect(0, 0, w, h);

  const left = 36;
  const right = w - 10;
  const top = 12;
  const bottom = h - 20;
  const plotW = right - left;
  const plotH = bottom - top;
  const maxF = 20.0;

  // Shaded 3-12 Hz physiological tremor band
  const x3 = left + (3.0 / maxF) * plotW;
  const x12 = left + (12.0 / maxF) * plotW;
  ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
  ctx.fillRect(x3, top, x12 - x3, plotH);

  // Axis ticks
  ctx.strokeStyle = "#1c2942";
  ctx.fillStyle = "#64748b";
  ctx.font = "10px Consolas, monospace";
  for (let f = 0; f <= 20; f += 5) {
    const x = left + (f / maxF) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.fillText(`${f}Hz`, x - 10, h - 5);
  }

  if (!freqs.length || !power.length) return;

  const maxP = Math.max(0.002, ...power) * 1.15;

  // Fill + line spectrum
  ctx.beginPath();
  for (let i = 0; i < freqs.length; i++) {
    const x = left + (Math.min(maxF, freqs[i]) / maxF) * plotW;
    const y = bottom - (power[i] / maxP) * plotH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.0;
  ctx.stroke();

  ctx.lineTo(right, bottom);
  ctx.lineTo(left, bottom);
  ctx.closePath();
  ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
  ctx.fill();

  // Dominant peak marker
  if (domFreq > 0 && domFreq <= maxF) {
    const px = left + (domFreq / maxF) * plotW;
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(px, top);
    ctx.lineTo(px, bottom);
    ctx.stroke();
    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 11px Consolas, monospace";
    ctx.fillText(`Peak ${domFreq.toFixed(1)} Hz`, Math.min(px + 6, right - 95), top + 12);
    ctx.restore();
  }
}

function redrawCharts() {
  drawTimeSeries(
    ctxAccel,
    [
      { data: history.ax, color: "#38bdf8" },
      { data: history.ay, color: "#f59e0b" },
      { data: history.az, color: "#10b981" },
    ],
    -1.0,
    1.6
  );
  drawTimeSeries(
    ctxGyro,
    [
      { data: history.gx, color: "#38bdf8" },
      { data: history.gy, color: "#f59e0b" },
      { data: history.gz, color: "#a78bfa" },
    ],
    -120,
    120
  );
  drawTimeSeries(
    ctxEmg,
    [{ data: history.emg, color: "#10b981" }],
    0.0,
    3.4,
    [{ y: 3.25, color: "#f43f5e" }]
  );
  drawSpectrum(ctxFft, history.specFreqs, history.specPower, history.domFreq);
}

// ---------------------------------------------------------------------------
// 3. WebSocket Telemetry Stream & KPI Updates
// ---------------------------------------------------------------------------
const wsBadge = document.getElementById("ws-badge");
const provBadge = document.getElementById("provenance-badge");
const kpiFreq = document.getElementById("kpi-freq");
const kpiAccRms = document.getElementById("kpi-acc-rms");
const kpiGyroRms = document.getElementById("kpi-gyro-rms");
const kpiEmg = document.getElementById("kpi-emg");
const kpiTier = document.getElementById("kpi-tier");
const kpiSource = document.getElementById("kpi-source");

function pushBuf(arr, val) {
  arr.push(val);
  if (arr.length > HISTORY_LEN) arr.shift();
}

function updateProvenanceBanner(isSimulated, dataSource) {
  if (isSimulated) {
    provBadge.className = "badge badge-sim";
    provBadge.textContent = "[SIMULATED / MANUAL — NOT CLINICAL]";
  } else {
    provBadge.className = "badge badge-hw";
    provBadge.textContent = "[HARDWARE SENSOR INPUT — ESP32]";
  }
  kpiSource.textContent = dataSource;
}

function connectWebSocket() {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${window.location.host}/ws/telemetry`;
  ws = new WebSocket(url);

  ws.onopen = () => {
    wsBadge.textContent = "WS: Live (~50 Hz)";
  };

  ws.onmessage = (evt) => {
    const frame = JSON.parse(evt.data);
    latestFrame = frame;

    pushBuf(history.ax, frame.ax_g);
    pushBuf(history.ay, frame.ay_g);
    pushBuf(history.az, frame.az_g);
    pushBuf(history.gx, frame.gx_dps);
    pushBuf(history.gy, frame.gy_dps);
    pushBuf(history.gz, frame.gz_dps);
    pushBuf(history.emg, frame.emg_v);

    if (Array.isArray(frame.spectrum_freqs) && frame.spectrum_freqs.length > 0) {
      history.specFreqs = frame.spectrum_freqs;
      history.specPower = frame.spectrum_power;
    }
    history.domFreq = frame.dominant_freq_hz;

    kpiFreq.textContent = `${frame.dominant_freq_hz.toFixed(2)} Hz`;
    kpiAccRms.textContent = `${frame.accel_rms_g.toFixed(3)} g`;
    kpiGyroRms.textContent = `${frame.gyro_rms_dps.toFixed(1)} °/s`;
    kpiEmg.textContent = `${frame.emg_v.toFixed(2)} V`;
    kpiTier.textContent = frame.intensity_tier;
    updateProvenanceBanner(frame.is_simulated, frame.data_source);

    redrawCharts();
  };

  ws.onclose = () => {
    wsBadge.textContent = "WS: Reconnecting...";
    setTimeout(connectWebSocket, 1500);
  };
}

// ---------------------------------------------------------------------------
// 4. REST API Control Bindings
// ---------------------------------------------------------------------------
const statusMsg = document.getElementById("status-msg");
function setStatus(text, isError = false) {
  statusMsg.textContent = text;
  statusMsg.className = isError ? "status-msg error" : "status-msg";
}

async function apiPost(path, body = {}) {
  const resp = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

async function refreshStatus() {
  try {
    const resp = await fetch("/api/status");
    const status = await resp.json();
    if (status.disclaimer) {
      document.getElementById("disclaimer-text").textContent = status.disclaimer;
    }
    document.getElementById("val-baud").textContent = `${status.config_defaults.baud_rate} baud`;

    // Populate COM ports
    const portSel = document.getElementById("hw-port-select");
    portSel.innerHTML = "";
    if (status.available_ports.length === 0) {
      const opt = document.createElement("option");
      opt.value = status.config_defaults.port;
      opt.textContent = `No COM ports detected (default: ${status.config_defaults.port})`;
      portSel.appendChild(opt);
    } else {
      for (const p of status.available_ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        opt.textContent = `${p.device} — ${p.description}`;
        portSel.appendChild(opt);
      }
    }

    // Populate saved CSV recordings
    const csvSel = document.getElementById("csv-select");
    csvSel.innerHTML = "";
    if (status.saved_recordings.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No saved recordings found";
      csvSel.appendChild(opt);
    } else {
      for (const r of status.saved_recordings) {
        const opt = document.createElement("option");
        opt.value = r.path;
        opt.textContent = `[${r.is_simulated ? "SIM" : "RAW"}] ${r.filename}`;
        csvSel.appendChild(opt);
      }
    }
  } catch (err) {
    setStatus(`Status refresh failed: ${err.message}`, true);
  }
}

// Mode tab switching
const modeButtons = document.querySelectorAll(".mode-btn");
const modePanels = document.querySelectorAll(".mode-section");

function showModePanel(mode) {
  activeMode = mode;
  modeButtons.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  modePanels.forEach((p) => p.classList.toggle("active", p.id === `panel-${mode}`));
}

modeButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const mode = btn.dataset.mode;
    showModePanel(mode);
    if (mode === "manual") {
      await pushManualParams();
    } else {
      await refreshStatus();
      setStatus(`Selected ${mode.replace("_", " ")} panel. Click Connect / Start / Load to activate.`);
    }
  });
});

// Manual Intervention Sliders & Presets
const inFreq = document.getElementById("in-freq");
const inAmp = document.getElementById("in-amp");
const inPattern = document.getElementById("in-pattern");
const inEmg = document.getElementById("in-emg");
const inLead = document.getElementById("in-lead");
const inNoise = document.getElementById("in-noise");

function updateManualLabels() {
  document.getElementById("val-freq").textContent = `${parseFloat(inFreq.value).toFixed(1)} Hz`;
  document.getElementById("val-amp").textContent = `${parseFloat(inAmp.value).toFixed(2)} g`;
  document.getElementById("val-emg").textContent = `${parseFloat(inEmg.value).toFixed(2)} V`;
  const lead = parseInt(inLead.value, 10);
  document.getElementById("val-lead").textContent = `${lead >= 0 ? "+" : ""}${lead} ms`;
  document.getElementById("val-noise").textContent = `${parseFloat(inNoise.value).toFixed(3)} g`;
}

let manualTimer = null;
async function pushManualParams() {
  updateManualLabels();
  try {
    await apiPost("/api/mode", {
      mode: "manual",
      manual_params: {
        tremor_freq_hz: parseFloat(inFreq.value),
        accel_amp_g: parseFloat(inAmp.value),
        pattern: inPattern.value,
        emg_burst_v: parseFloat(inEmg.value),
        emg_lead_ms: parseFloat(inLead.value),
        noise_std: parseFloat(inNoise.value),
      },
    });
    setStatus(`Manual mode: ${inFreq.value} Hz | ${inAmp.value} g | ${inPattern.value}`);
  } catch (err) {
    setStatus(err.message, true);
  }
}

[inFreq, inAmp, inPattern, inEmg, inLead, inNoise].forEach((el) => {
  el.addEventListener("input", () => {
    updateManualLabels();
    clearTimeout(manualTimer);
    manualTimer = setTimeout(pushManualParams, 60);
  });
});

const PRESETS = {
  resting5:   { freq: 5.0, amp: 0.18, pattern: "flexion_extension", emg: 0.70, lead: 30, noise: 0.015 },
  postural85: { freq: 8.5, amp: 0.08, pattern: "mixed_3d",          emg: 0.45, lead: 25, noise: 0.015 },
  pillroll:   { freq: 4.5, amp: 0.22, pattern: "pill_rolling",      emg: 0.90, lead: 35, noise: 0.015 },
  calm:       { freq: 0.0, amp: 0.00, pattern: "flexion_extension", emg: 0.00, lead: 0,  noise: 0.010 },
};

document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const pr = PRESETS[btn.dataset.preset];
    inFreq.value = pr.freq;
    inAmp.value = pr.amp;
    inPattern.value = pr.pattern;
    inEmg.value = pr.emg;
    inLead.value = pr.lead;
    inNoise.value = pr.noise;
    pushManualParams();
  });
});

// Hardware ESP32 Controls
document.getElementById("btn-refresh-ports").addEventListener("click", refreshStatus);
document.getElementById("btn-hw-connect").addEventListener("click", async () => {
  const manualPort = document.getElementById("hw-port-manual").value.trim();
  const port = manualPort || document.getElementById("hw-port-select").value;
  try {
    await apiPost("/api/mode", { mode: "hardware_serial", port });
    setStatus(`Connected to ESP32 hardware on ${port} @ 230400 baud.`);
  } catch (err) {
    setStatus(`ESP32 Connect failed: ${err.message}`, true);
  }
});
document.getElementById("btn-hw-disconnect").addEventListener("click", async () => {
  showModePanel("manual");
  await pushManualParams();
  setStatus("Disconnected hardware serial; returned to Manual mode.");
});

// Simulated Live Stream Controls
const inSimFreq = document.getElementById("in-sim-freq");
const inSimAmp = document.getElementById("in-sim-amp");
inSimFreq.addEventListener("input", () => {
  document.getElementById("val-sim-freq").textContent = `${parseFloat(inSimFreq.value).toFixed(1)} Hz`;
});
inSimAmp.addEventListener("input", () => {
  document.getElementById("val-sim-amp").textContent = `${parseFloat(inSimAmp.value).toFixed(2)} g`;
});

document.getElementById("btn-sim-start").addEventListener("click", async () => {
  try {
    await apiPost("/api/mode", {
      mode: "simulated_stream",
      sim_tremor_freq_hz: parseFloat(inSimFreq.value),
      sim_accel_amp_g: parseFloat(inSimAmp.value),
      sim_include_emg: document.getElementById("in-sim-emg").checked,
    });
    setStatus(`Started 200 Hz Simulated Live Stream (${inSimFreq.value} Hz).`);
  } catch (err) {
    setStatus(err.message, true);
  }
});
document.getElementById("btn-sim-stop").addEventListener("click", async () => {
  showModePanel("manual");
  await pushManualParams();
  setStatus("Stopped simulated stream; returned to Manual mode.");
});

// CSV Replay Controls
document.getElementById("btn-csv-refresh").addEventListener("click", refreshStatus);
document.getElementById("btn-csv-load").addEventListener("click", async () => {
  const csvPath = document.getElementById("csv-select").value;
  if (!csvPath) {
    setStatus("No saved CSV recording selected.", true);
    return;
  }
  try {
    csvPlaying = true;
    document.getElementById("btn-csv-toggle").textContent = "Pause";
    await apiPost("/api/mode", {
      mode: "csv_replay",
      csv_path: csvPath,
      playing: true,
      loop: document.getElementById("csv-loop").checked,
    });
    setStatus(`Replaying CSV: ${csvPath.split(/[\\/]/).pop()}`);
  } catch (err) {
    setStatus(err.message, true);
  }
});
document.getElementById("btn-csv-toggle").addEventListener("click", async () => {
  csvPlaying = !csvPlaying;
  document.getElementById("btn-csv-toggle").textContent = csvPlaying ? "Pause" : "Resume";
  try {
    await apiPost("/api/mode", {
      mode: "csv_replay",
      playing: csvPlaying,
      loop: document.getElementById("csv-loop").checked,
    });
    setStatus(csvPlaying ? "CSV replay resumed." : "CSV replay paused.");
  } catch (err) {
    setStatus(err.message, true);
  }
});

// Live Recording Start / Stop / Save
document.getElementById("btn-rec-start").addEventListener("click", async () => {
  try {
    const res = await apiPost("/api/recording/start");
    setStatus(`Recording started (${res.mode} mode)...`);
  } catch (err) {
    setStatus(err.message, true);
  }
});
document.getElementById("btn-rec-stop").addEventListener("click", async () => {
  try {
    const res = await apiPost("/api/recording/stop");
    setStatus(`Recording stopped: ${res.recorded_samples} samples captured.`);
  } catch (err) {
    setStatus(err.message, true);
  }
});
document.getElementById("btn-rec-save").addEventListener("click", async () => {
  const name = document.getElementById("rec-name").value.trim() || "twin_capture";
  try {
    const res = await apiPost("/api/recording/save", {
      session_name: name,
      notes: "Captured via 3D Hand Digital Twin UI",
    });
    setStatus(`Saved ${res.filename} (${res.num_samples} samples, source=${res.data_source}).`);
    await refreshStatus();
  } catch (err) {
    setStatus(err.message, true);
  }
});

// Boot Sequence
updateManualLabels();
refreshStatus();
connectWebSocket();
