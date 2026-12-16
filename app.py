import os
from flask import Flask, render_template_string

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vision Assistance Pro</title>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs"></script>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd"></script>
  <script src="https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #0b0f19; color: #f3f4f6; font-family: system-ui, -apple-system, sans-serif; text-align: center; padding: 18px; transition: 0.2s; }
    body.hc { background: #000; color: #ff0; }
    body.hc button { background: #ff0 !important; color: #000 !important; border: 2px solid #fff; }
    body.hc #output { background: #000; color: #ff0; border: 2px solid #ff0; }
    h2 { margin: 0 0 6px; font-size: 22px; letter-spacing: 0.4px; }
    .sub { color: #9ca3af; font-size: 13px; margin-bottom: 14px; }
    .stage { position: relative; display: inline-block; max-width: 100%; border-radius: 14px; overflow: hidden; border: 2px solid #1f2937; box-shadow: 0 10px 30px rgba(0,0,0,0.5); }
    video, canvas { display: block; max-width: 100%; height: auto; }
    canvas { position: absolute; top: 0; left: 0; }
    .hud { position: absolute; top: 10px; left: 10px; background: rgba(0,0,0,0.7); padding: 6px 12px; border-radius: 8px; font-size: 13px; color: #34d399; backdrop-filter: blur(4px); }
    .hud-right { position: absolute; top: 10px; right: 10px; background: rgba(0,0,0,0.7); padding: 6px 12px; border-radius: 8px; font-size: 13px; color: #38bdf8; backdrop-filter: blur(4px); }
    .controls { margin: 14px auto; display: flex; justify-content: center; gap: 8px; flex-wrap: wrap; max-width: 720px; }
    button { padding: 10px 14px; font-size: 14px; font-weight: 600; border: none; border-radius: 8px; cursor: pointer; background: #2563eb; color: #fff; transition: 0.15s; }
    button:hover { opacity: 0.9; }
    button.off { background: #374151; color: #d1d5db; }
    button.ocr { background: #7c3aed; }
    button.color { background: #0891b2; }
    button.sos { background: #dc2626; }
    button.mic-on { background: #dc2626; }
    .finder { margin: 10px auto; display: flex; justify-content: center; gap: 8px; max-width: 440px; }
    input { flex: 1; padding: 10px 12px; border-radius: 8px; border: 1px solid #374151; background: #111827; color: #fff; font-size: 14px; }
    #output { margin: 10px auto; max-width: 660px; padding: 12px; border-radius: 10px; background: #111827; border: 1px solid #1f2937; font-size: 16px; color: #34d399; font-weight: 600; min-height: 46px; }
    #status { margin-top: 6px; color: #9ca3af; font-size: 13px; }
    #sosBox { margin: 8px auto; max-width: 660px; font-size: 13px; color: #fca5a5; }
    #sosBox a { color: #38bdf8; }
  </style>
</head>
<body>
  <h2>Vision Assistance AI Pro</h2>
  <div class="sub">Spatial Detection • Target Finder • Color & Light • OCR Reader • Voice Control • SOS</div>

  <div class="stage">
    <video id="video" width="640" height="480" autoplay playsinline muted></video>
    <canvas id="canvas" width="640" height="480"></canvas>
    <div class="hud" id="hud">Objects: 0</div>
    <div class="hud-right" id="lightHud">Light: --</div>
  </div>

  <div class="finder">
    <input id="targetInput" type="text" placeholder="Find object (e.g. bottle, cell phone, cup)..." />
    <button id="findBtn">Find</button>
    <button id="clearFindBtn" class="off">Clear</button>
  </div>

  <div class="controls">
    <button id="voiceBtn">Auto Voice: ON</button>
    <button id="describeBtn">Describe (Space)</button>
    <button id="ocrBtn" class="ocr">Read Text (R)</button>
    <button id="colorBtn" class="color">Color & Light (C)</button>
    <button id="micBtn" class="off">Voice Cmd: OFF</button>
    <button id="camBtn" class="off">Switch Cam</button>
    <button id="hcBtn" class="off">High Contrast</button>
    <button id="sosBtn" class="sos">SOS Alert</button>
  </div>

  <div id="output">Waiting for AI model...</div>
  <div id="sosBox"></div>
  <div id="status">Loading TensorFlow COCO-SSD...</div>

  <script>
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    const hudEl = document.getElementById('hud');
    const lightHud = document.getElementById('lightHud');
    const statusEl = document.getElementById('status');
    const outputEl = document.getElementById('output');
    const sosBox = document.getElementById('sosBox');
    const voiceBtn = document.getElementById('voiceBtn');
    const describeBtn = document.getElementById('describeBtn');
    const ocrBtn = document.getElementById('ocrBtn');
    const colorBtn = document.getElementById('colorBtn');
    const micBtn = document.getElementById('micBtn');
    const camBtn = document.getElementById('camBtn');
    const hcBtn = document.getElementById('hcBtn');
    const sosBtn = document.getElementById('sosBtn');
    const targetInput = document.getElementById('targetInput');
    const findBtn = document.getElementById('findBtn');
    const clearFindBtn = document.getElementById('clearFindBtn');

    let model = null;
    let voiceEnabled = true;
    let facingMode = "environment";
    let currentStream = null;
    let targetObject = "";
    let lastSpoken = "";
    let lastSpeakTime = 0;
    let lastBeepTime = 0;
    let latestDescriptions = [];

    function beep(freq = 880) {
      const now = Date.now();
      if (now - lastBeepTime < 2200) return;
      lastBeepTime = now;
      try {
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.value = freq;
        gain.gain.value = 0.08;
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start();
        setTimeout(() => { osc.stop(); audioCtx.close(); }, 150);
      } catch (e) {}
    }

    function speak(text) {
      if (!text) return;
      outputEl.textContent = text;
      if (!('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();
      window.speechSynthesis.resume();
      setTimeout(() => {
        const msg = new SpeechSynthesisUtterance(text);
        msg.rate = 1.05;
        window.speechSynthesis.speak(msg);
      }, 60);
    }

    function getPosition(x, w, frameW) {
      const center = x + w / 2;
      if (center < frameW * 0.33) return "on your left";
      if (center > frameW * 0.66) return "on your right";
      return "in front";
    }

    function getDistance(w, h, frameW, frameH) {
      const ratio = (w * h) / (frameW * frameH);
      if (ratio > 0.35) return "very close";
      if (ratio > 0.12) return "nearby";
      return "far";
    }

    function rgbToColorName(r, g, b) {
      const max = Math.max(r, g, b), min = Math.min(r, g, b);
      const brightness = (r + g + b) / 3;
      if (brightness < 45) return "Black";
      if (brightness > 215 && max - min < 30) return "White";
      if (max - min < 25) return "Gray";
      if (r >= g && r >= b) {
        if (g > 150 && b < 100) return "Yellow";
        if (g > 90 && b < 90) return "Orange";
        if (b > 130) return "Pink or Purple";
        return "Red";
      }
      if (g >= r && g >= b) return "Green";
      if (b >= r && b >= g) {
        if (r > 120) return "Purple";
        return "Blue";
      }
      return "Unknown";
    }

    function analyzeColorAndLight(announce = true) {
      if (video.readyState !== 4) return;
      const tmp = document.createElement('canvas');
      tmp.width = 160;
      tmp.height = 120;
      const tctx = tmp.getContext('2d');
      tctx.drawImage(video, 0, 0, 160, 120);
      const data = tctx.getImageData(0, 0, 160, 120).data;

      let totalLuma = 0;
      for (let i = 0; i < data.length; i += 4) {
        totalLuma += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      }
      const avgLight = totalLuma / (data.length / 4);
      const lightText = avgLight < 55 ? "Dark" : avgLight < 115 ? "Dim" : "Bright";
      lightHud.textContent = "Light: " + lightText;

      // Sample center 20x20 patch
      const cData = tctx.getImageData(70, 50, 20, 20).data;
      let r = 0, g = 0, b = 0, count = cData.length / 4;
      for (let i = 0; i < cData.length; i += 4) {
        r += cData[i]; g += cData[i + 1]; b += cData[i + 2];
      }
      const colorName = rgbToColorName(r / count, g / count, b / count);

      if (announce) {
        speak(`Center color is ${colorName}. Room lighting is ${lightText}.`);
      }
    }

    colorBtn.onclick = () => analyzeColorAndLight(true);

    findBtn.onclick = () => {
      targetObject = targetInput.value.trim().toLowerCase();
      if (targetObject) speak("Searching for " + targetObject);
    };

    clearFindBtn.onclick = () => {
      targetObject = "";
      targetInput.value = "";
      speak("Target finder cleared.");
    };

    voiceBtn.onclick = () => {
      voiceEnabled = !voiceEnabled;
      voiceBtn.textContent = voiceEnabled ? "Auto Voice: ON" : "Auto Voice: OFF";
      voiceBtn.classList.toggle("off", !voiceEnabled);
      if (!voiceEnabled) window.speechSynthesis.cancel();
    };

    hcBtn.onclick = () => {
      document.body.classList.toggle("hc");
    };

    sosBtn.onclick = () => {
      speak("Emergency S O S triggered. Getting your location.");
      if (!navigator.geolocation) {
        sosBox.textContent = "GPS not supported on this device.";
        return;
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const lat = pos.coords.latitude.toFixed(5);
          const lon = pos.coords.longitude.toFixed(5);
          const link = `https://maps.google.com/?q=${lat},${lon}`;
          sosBox.innerHTML = `SOS Location: ${lat}, ${lon} — <a href="${link}" target="_blank">Open in Google Maps</a>`;
          speak(`Emergency location ready. Latitude ${lat}, Longitude ${lon}.`);
        },
        () => {
          sosBox.textContent = "Location permission denied.";
          speak("Could not access GPS location.");
        }
      );
    };

    function describeScene() {
      lastSpeakTime = Date.now();
      if (latestDescriptions.length === 0) {
        speak("Path looks clear. No objects detected.");
      } else {
        speak("I see " + latestDescriptions.join(", "));
      }
    }
    describeBtn.onclick = describeScene;

    async function readText() {
      statusEl.textContent = "Scanning text with OCR...";
      speak("Scanning text, please hold still.");
      const snap = document.createElement('canvas');
      snap.width = video.videoWidth || 640;
      snap.height = video.videoHeight || 480;
      snap.getContext('2d').drawImage(video, 0, 0, snap.width, snap.height);
      try {
        const { data: { text } } = await Tesseract.recognize(snap, 'eng');
        const clean = text.replace(/\s+/g, ' ').trim();
        if (clean.length > 2) speak("Text says: " + clean);
        else speak("No readable text found.");
      } catch (e) {
        speak("Could not read text.");
      }
      statusEl.textContent = "AI Ready - Detecting objects in real time";
    }
    ocrBtn.onclick = readText;

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (document.activeElement === targetInput) return;
      if (e.code === 'Space') { e.preventDefault(); describeScene(); }
      else if (e.key.toLowerCase() === 'r') readText();
      else if (e.key.toLowerCase() === 'c') analyzeColorAndLight(true);
    });

    // Hands-free Voice Commands
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null;
    let micActive = false;

    if (SpeechRec) {
      recognition = new SpeechRec();
      recognition.continuous = true;
      recognition.lang = 'en-US';
      recognition.onresult = (event) => {
        const cmd = event.results[event.results.length - 1][0].transcript.toLowerCase().trim();
        statusEl.textContent = "Heard command: " + cmd;
        if (cmd.includes("how are you")) speak("I am doing great and ready to assist you!");
        else if (cmd.includes("time")) speak("The current time is " + new Date().toLocaleTimeString());
        else if (cmd.includes("find ")) {
          targetObject = cmd.split("find ")[1].trim();
          targetInput.value = targetObject;
          speak("Searching for " + targetObject);
        }
        else if (cmd.includes("stop finding") || cmd.includes("clear")) {
          targetObject = ""; targetInput.value = "";
          speak("Target finder cleared.");
        }
        else if (cmd.includes("color") || cmd.includes("light")) analyzeColorAndLight(true);
        else if (cmd.includes("describe") || cmd.includes("see")) describeScene();
        else if (cmd.includes("read") || cmd.includes("text")) readText();
        else if (cmd.includes("sos") || cmd.includes("help")) sosBtn.click();
        else if (cmd.includes("mute") || cmd.includes("stop")) {
          voiceEnabled = false;
          voiceBtn.textContent = "Auto Voice: OFF";
          voiceBtn.classList.add("off");
          window.speechSynthesis.cancel();
        }
      };
    }

    micBtn.onclick = () => {
      if (!recognition) {
        statusEl.textContent = "Voice commands not supported in this browser.";
        return;
      }
      micActive = !micActive;
      if (micActive) {
        recognition.start();
        micBtn.textContent = "Voice Cmd: ON";
        micBtn.className = "mic-on";
        statusEl.textContent = "Listening... Say 'describe', 'find bottle', 'what color', 'read text', or 'how are you'";
      } else {
        recognition.stop();
        micBtn.textContent = "Voice Cmd: OFF";
        micBtn.className = "off";
      }
    };

    async function startCamera() {
      if (currentStream) currentStream.getTracks().forEach(t => t.stop());
      currentStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode }, audio: false });
      video.srcObject = currentStream;
    }

    camBtn.onclick = async () => {
      facingMode = facingMode === "environment" ? "user" : "environment";
      await startCamera();
    };

    async function start() {
      try {
        await startCamera();
        model = await cocoSsd.load();
        statusEl.textContent = "AI Ready - Detecting objects in real time";
        outputEl.textContent = "Ready. Point camera at objects or text.";
        setInterval(() => analyzeColorAndLight(false), 3000);
        detectFrame();
      } catch (err) {
        statusEl.textContent = "Camera error: " + err.message;
      }
    }

    async function detectFrame() {
      if (video.readyState === 4 && model) {
        const predictions = await model.detect(video);
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        // Draw subtle center crosshair for Color Detector
        ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(310, 240); ctx.lineTo(330, 240);
        ctx.moveTo(320, 230); ctx.lineTo(320, 250);
        ctx.stroke();

        const descriptions = [];
        let hazard = false;
        let targetFoundMsg = "";

        predictions.forEach(p => {
          if (p.score > 0.55) {
            const [x, y, w, h] = p.bbox;
            const pos = getPosition(x, w, canvas.width);
            const dist = getDistance(w, h, canvas.width, canvas.height);
            const isTarget = targetObject && p.class.toLowerCase().includes(targetObject);
            const isCloseCenter = (dist === "very close" && pos === "in front");

            if (targetObject && !isTarget) return;
            if (isCloseCenter) hazard = true;

            const color = isTarget ? "#38bdf8" : (isCloseCenter ? "#ef4444" : "#22c55e");
            ctx.strokeStyle = color;
            ctx.lineWidth = isTarget ? 4 : 3;
            ctx.strokeRect(x, y, w, h);

            ctx.fillStyle = color;
            ctx.font = "bold 14px sans-serif";
            const label = `${p.class} ${Math.round(p.score * 100)}% (${dist}, ${pos})`;
            ctx.fillText(label, x, y > 20 ? y - 6 : y + 18);

            descriptions.push(`${p.class} ${dist} ${pos}`);
            if (isTarget) targetFoundMsg = `${p.class} found ${dist} ${pos}`;
          }
        });

        hudEl.textContent = targetObject ? `Target: ${targetObject}` : `Objects: ${descriptions.length}`;
        latestDescriptions = descriptions;

        if (targetFoundMsg && voiceEnabled) beep(1200);
        else if (hazard && voiceEnabled) beep(880);

        const now = Date.now();
        const summary = targetFoundMsg || descriptions.join(", ");
        if (voiceEnabled && summary && (summary !== lastSpoken || now - lastSpeakTime > 6500)) {
          speak((hazard && !targetFoundMsg ? "Warning. " : "") + summary);
          lastSpoken = summary;
          lastSpeakTime = now;
        }
      }
      requestAnimationFrame(detectFrame);
    }

    start();
  </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
