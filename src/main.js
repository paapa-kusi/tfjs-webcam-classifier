import * as tf from "@tensorflow/tfjs";
import * as mobilenet from "@tensorflow-models/mobilenet";
import "./style.css";

const startBtn = document.getElementById("start");
const stopBtn = document.getElementById("stop");
const statusEl = document.getElementById("status");
const videoEl = document.getElementById("cam");
const predEl = document.getElementById("pred");

let model = null;
let running = false;

async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user" },
    audio: false,
  });
  videoEl.srcObject = stream;

  await new Promise((resolve) => {
    videoEl.onloadedmetadata = () => resolve();
  });
}

async function loadModel() {
  statusEl.textContent = "loading model...";

  // Helps WebGL backend on most machines; if it fails, TF.js falls back.
  try {
    await tf.setBackend("webgl");
  } catch (e) {
    console.warn("WebGL backend failed, falling back to CPU or other backend.");
  }

  await tf.ready();
  model = await mobilenet.load();
  statusEl.textContent = "model ready";
}

async function loop() {
  if (!running) return;

  const preds = await model.classify(videoEl);
  predEl.textContent = preds
    .slice(0, 3)
    .map((p) => `${(p.probability * 100).toFixed(1)}%  ${p.className}`)
    .join("\n");

  requestAnimationFrame(loop);
}

startBtn.addEventListener("click", async () => {
  if (running) return;
  running = true;

  try {
    statusEl.textContent = "starting camera...";
    await setupCamera();
    if (!model) await loadModel();
    statusEl.textContent = "running";
    loop();
  } catch (e) {
    console.error(e);
    statusEl.textContent = "error (camera blocked?)";
    running = false;
  }
});

stopBtn.addEventListener("click", () => {
  running = false;
  statusEl.textContent = "stopped";
  // Optional: Stop the video stream as well if desired
  const stream = videoEl.srcObject;
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    videoEl.srcObject = null;
  }
});
