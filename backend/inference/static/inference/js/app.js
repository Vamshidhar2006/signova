const video = document.getElementById("webcam");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const outputText = document.getElementById("outputText");

let stream = null;
let running = false;

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;
}

async function sendFrame() {
  if (!running) return;

  const res = await fetch("/api/predict/", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dummy: true }) // backend handles mediapipe
  });

  const data = await res.json();
  outputText.innerText = data.text || "Recognizing...";

  setTimeout(sendFrame, 1500); // demo-safe interval
}

startBtn.onclick = async () => {
  if (!stream) await startCamera();
  running = true;
  sendFrame();
};

stopBtn.onclick = () => {
  running = false;
  outputText.innerText = "Stopped";
};
