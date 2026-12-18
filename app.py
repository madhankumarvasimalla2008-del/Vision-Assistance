import os
import base64
import json
import re
from flask import Flask, render_template_string, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

@app.route('/analyze', methods=['POST'])
def analyze():
    client = get_client()
    if not client:
        return jsonify({"error": "GEMINI_API_KEY not set on server."}), 400

    data = request.get_json(silent=True) or {}
    image_b64 = (data.get("image") or "").strip()
    user_q = (data.get("question") or "").strip()

    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    if not image_b64:
        return jsonify({"error": "No image provided."}), 400

    if user_q:
        prompt = f"""
You are an AI vision assistant for a visually impaired user.
Answer this question concisely (max 2-3 sentences): {user_q}
Also detect the relevant object(s) in the image.
Return ONLY valid JSON in this exact format:
{{
  "description": "your concise spoken answer here",
  "objects": [
    {{"label": "object name", "box_2d": [ymin, xmin, ymax, xmax]}}
  ]
}}
where box_2d values are integers from 0 to 1000.
"""
    else:
        prompt = """
You are an AI vision assistant for a visually impaired user.
Identify ALL visible objects in this image, including small foreground items (pens, glasses/spectacles, watches, lanyards, ID cards, phones, books, bottles, keys) AND background items (people, chairs, desks, fans, curtains, lights, windows, walls, doors).
Return ONLY valid JSON in this exact format:
{
  "description": "A concise 2-3 sentence spoken summary mentioning the key foreground and background items and their left/center/right positions.",
  "objects": [
    {"label": "object name", "box_2d": [ymin, xmin, ymax, xmax]}
  ]
}
where box_2d values are integers from 0 to 1000. Detect up to 15 distinct items.
"""

    try:
        image_bytes = base64.b64decode(image_b64, validate=True)
    except Exception:
        return jsonify({"error": "Invalid base64 image data."}), 400

    try:
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt,
            ],
        )
        raw = (response.text or "").strip()
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return jsonify({
                    "description": parsed.get("description", ""),
                    "objects": parsed.get("objects", [])
                })
            except json.JSONDecodeError:
                pass
        return jsonify({"description": raw or "No description returned.", "objects": []})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

HTML = r"""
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
    canvas { position: absolute; top: 0; left: 0; pointer-events: none; }
    .hud { position: absolute; top: 10px; left: 10px; background: rgba(0,0,0,0.72); padding: 6px 12px; border-radius: 8px; font-size: 13px; color: #34d399; }
    .hud-right { position: absolute; top: 10px; right: 10px; background: rgba(0,0,0,0.72); padding: 6px 12px; border-radius: 8px; font-size: 13px; color: #38bdf8; }
    .controls { margin: 14px auto; display: flex; justify-content: center; gap: 8px; flex-wrap: wrap; max-width: 820px; }
    button { padding: 10px 14px; font-size: 14px; font-weight: 600; border: none; border-radius: 8px; cursor: pointer; background: #2563eb; color: #fff; }
    button:hover { opacity: 0.9; }
    button.ai { background: #10b981; color: #052e16; font-weight: 700; }
    button.live { background: #059669; }
    button.ask { background: #0ea5e9; }
    button.off { background: #374151; color: #d1d5db; }
    button.ocr { background: #7c3aed; }
    button.color { background: #0891b2; }
    button.sos { background: #dc2626; }
    button.mic-on { background: #dc2626; }
    .bar { margin: 10px auto; display: flex; justify-content: center; gap: 8px; flex-wrap: wrap; max-width: 700px; }
    input[type="text"] { flex: 1; min-width: 200px; padding: 10px 12px; border-radius: 8px; border: 1px solid #374151; background: #111827; color: #fff; font-size: 14px; }
    #output { margin: 10px auto; max-width: 700px; padding: 14px; border-radius: 10px; background: #111827; border: 1px solid #1f2937; font-size: 16px; color: #34d399; font-weight: 600; min-height: 52px; }
    #tags { margin: 8px auto; max-width: 700px; display: flex; flex-wrap: wrap; justify-content: center; gap: 6px; }
    .tag { background: #1e293b; border: 1px solid #334155; color: #38bdf8; padding: 4px 10px; border-radius: 999px; font-size: 13px; }
    #status { margin-top: 6px; color: #9ca3af; font-size: 13px; }
    #sosBox { margin: 8px auto; max-width: 660px; font-size: 13px; color: #fca5a5; }
    #sosBox a { color: #38bdf8; }
  </style>
</head>
<body>
  <h2>Vision Assistance AI Pro</h2>
  <div class="sub">Real-Time Live Tracking + Gemini Vision Deep Scan • OCR • Color & Light • Voice • SOS</div>

  <div class="stage">
    <video id="video" width="640" height="480" autoplay playsinline muted></video>
    <canvas id="canvas" width="640" height="480"></canvas>
    <div class="hud" id="hud">Live: 0 | AI: 0</div>
    <div class="hud-right" id="lightHud">Light: --</div>
  </div>

  <div class="bar">
    <input id="askInput" type="text" placeholder="Ask specifically (e.g. 'where is the pen?')" />
    <button id="askBtn" class="ask">Ask</button>
    <button id="aiBtn" class="ai">Full Scene Scan (A)</button>
  </div>

  <div class="controls">
    <button id="liveBtn" class="live">Live Tracking: ON</button>
    <button id="beepBtn" class="off">Proximity Beep: OFF</button>
    <button id="autoScanBtn" class="off">Auto Scan: OFF</button>
    <button id="clearAiBtn" class="off">Clear AI Boxes</button>
    <button id="ocrBtn" class="ocr">Read Text (R)</button>
    <button id="colorBtn" class="color">Color & Light (C)</button>
    <button id="micBtn" class="off">Voice Cmd: OFF</button>
    <button id="camBtn" class="off">Switch Cam</button>
    <button id="hcBtn" class="off">High Contrast</button>
    <button id="sosBtn" class="sos">SOS Alert</button>
  </div>

  <div id="output">Live tracking runs continuously. Click "Full Scene Scan (A)" for pens, glasses, lanyards, fans & full room details.</div>
  <div id="tags"></div>
  <div id="sosBox"></div>
  <div id="status">Loading live tracking model...</div>

  <script>
    const video = document.getElementById('video');
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    const hudEl = document.getElementById('hud');
    const lightHud = document.getElementById('lightHud');
    const statusEl = document.getElementById('status');
    const outputEl = document.getElementById('output');
    const tagsEl = document.getElementById('tags');
    const sosBox = document.getElementById('sosBox');
    const askInput = document.getElementById('askInput');
    const askBtn = document.getElementById('askBtn');
    const aiBtn = document.getElementById('aiBtn');
    const liveBtn = document.getElementById('liveBtn');
    const beepBtn = document.getElementById('beepBtn');
    const autoScanBtn = document.getElementById('autoScanBtn');
    const clearAiBtn = document.getElementById('clearAiBtn');
    const ocrBtn = document.getElementById('ocrBtn');
    const colorBtn = document.getElementById('colorBtn');
    const micBtn = document.getElementById('micBtn');
    const camBtn = document.getElementById('camBtn');
    const hcBtn = document.getElementById('hcBtn');
    const sosBtn = document.getElementById('sosBtn');

    let cocoModel = null;
    let liveTrackingOn = true;
    let beepOn = false;
    let livePredictions = [];
    let geminiObjects = [];
    let facingMode = "environment";
    let currentStream = null;
    let autoTimer = null;
    let isScanning = false;
    let lastBeepTime = 0;

    const palette = ["#22c55e", "#38bdf8", "#f59e0b", "#a78bfa", "#fb7185", "#2dd4bf", "#facc15"];

    function beep(freq = 880) {
      const now = Date.now();
      if (now - lastBeepTime < 2000) return;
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

    function renderOverlay() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      let hazard = false;

      // Layer 1: Smooth real-time COCO-SSD live tracking boxes (dashed)
      if (liveTrackingOn) {
        ctx.save();
        ctx.setLineDash([6, 4]);
        livePredictions.forEach(p => {
          const [x, y, w, h] = p.bbox;
          const isClose = (w * h) / (canvas.width * canvas.height) > 0.35;
          if (isClose) hazard = true;
          const color = isClose ? "#ef4444" : "#22c55e";
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          ctx.strokeRect(x, y, w, h);

          const label = `LIVE: ${p.class} ${Math.round(p.score * 100)}%`;
          ctx.font = "bold 11px sans-serif";
          const tw = ctx.measureText(label).width + 6;
          const ly = y + h > canvas.height - 16 ? y + h - 16 : y + h;
          ctx.fillStyle = "rgba(0,0,0,0.7)";
          ctx.fillRect(x, ly, tw, 16);
          ctx.fillStyle = color;
          ctx.fillText(label, x + 3, ly + 12);
        });
        ctx.restore();
      }

      // Layer 2: Gemini Vision deep-scan boxes (solid)
      geminiObjects.forEach((obj, idx) => {
        if (!obj.box_2d || obj.box_2d.length !== 4) return;
        const [ymin, xmin, ymax, xmax] = obj.box_2d;
        const x = (xmin / 1000) * canvas.width;
        const y = (ymin / 1000) * canvas.height;
        const w = ((xmax - xmin) / 1000) * canvas.width;
        const h = ((ymax - ymin) / 1000) * canvas.height;
        const color = palette[idx % palette.length];

        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(x, y, w, h);

        const label = obj.label || "item";
        ctx.font = "bold 13px sans-serif";
        const tw = ctx.measureText(label).width + 8;
        const ly = y > 20 ? y - 18 : y;
        ctx.fillStyle = "rgba(0,0,0,0.78)";
        ctx.fillRect(x, ly, tw, 18);
        ctx.fillStyle = color;
        ctx.fillText(label, x + 4, ly + 13);
      });

      hudEl.textContent = `Live: ${liveTrackingOn ? livePredictions.length : 0} | AI: ${geminiObjects.length}`;
      if (hazard && beepOn) beep(880);
    }

    function updateTags(objects) {
      tagsEl.innerHTML = "";
      objects.forEach((obj, idx) => {
        const color = palette[idx % palette.length];
        const pill = document.createElement('span');
        pill.className = 'tag';
        pill.style.borderColor = color;
        pill.style.color = color;
        pill.textContent = obj.label || "item";
        tagsEl.appendChild(pill);
      });
    }

    async function trackLoop() {
      if (liveTrackingOn && cocoModel && video.readyState === 4 && video.videoWidth > 0 && video.videoHeight > 0) {
        try {
          livePredictions = await cocoModel.detect(video, 12, 0.4);
        } catch (e) {
          livePredictions = [];
        }
      } else {
        livePredictions = [];
      }
      renderOverlay();
      requestAnimationFrame(trackLoop);
    }

    async function runAiScan(question = "") {
      if (isScanning || video.readyState !== 4) return;
      isScanning = true;
      statusEl.textContent = question ? `Answering: "${question}"...` : "Scanning ALL foreground & background objects...";

      const snap = document.createElement('canvas');
      snap.width = video.videoWidth || 640;
      snap.height = video.videoHeight || 480;
      snap.getContext('2d').drawImage(video, 0, 0, snap.width, snap.height);
      const image = snap.toDataURL('image/jpeg', 0.88);

      try {
        const res = await fetch('/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image, question })
        });
        const data = await res.json();
        if (data.error) {
          outputEl.textContent = "Error: " + data.error;
          statusEl.textContent = "Check GEMINI_API_KEY.";
        } else {
          geminiObjects = data.objects || [];
          updateTags(geminiObjects);
          renderOverlay();
          speak(data.description || "Scan complete.");
          statusEl.textContent = `AI scan detected ${geminiObjects.length} items.`;
        }
      } catch (e) {
        outputEl.textContent = "Network error: " + e.message;
        statusEl.textContent = "Scan failed.";
      } finally {
        isScanning = false;
      }
    }

    aiBtn.onclick = () => runAiScan("");
    askBtn.onclick = () => runAiScan(askInput.value.trim());
    askInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') runAiScan(askInput.value.trim());
    });

    liveBtn.onclick = () => {
      liveTrackingOn = !liveTrackingOn;
      liveBtn.textContent = liveTrackingOn ? "Live Tracking: ON" : "Live Tracking: OFF";
      liveBtn.className = liveTrackingOn ? "live" : "off";
    };

    beepBtn.onclick = () => {
      beepOn = !beepOn;
      beepBtn.textContent = beepOn ? "Proximity Beep: ON" : "Proximity Beep: OFF";
      beepBtn.className = beepOn ? "sos" : "off";
    };

    clearAiBtn.onclick = () => {
      geminiObjects = [];
      tagsEl.innerHTML = "";
      renderOverlay();
    };

    autoScanBtn.onclick = () => {
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
        autoScanBtn.textContent = "Auto Scan: OFF";
        autoScanBtn.className = "off";
      } else {
        runAiScan("");
        autoTimer = setInterval(() => runAiScan(""), 6000);
        autoScanBtn.textContent = "Auto Scan: ON (6s)";
        autoScanBtn.className = "ai";
      }
    };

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
      if (b >= r && b >= g) return r > 120 ? "Purple" : "Blue";
      return "Unknown";
    }

    function analyzeColorAndLight(announce = true) {
      if (video.readyState !== 4) return;
      const tmp = document.createElement('canvas');
      tmp.width = 160; tmp.height = 120;
      const tctx = tmp.getContext('2d');
      tctx.drawImage(video, 0, 0, 160, 120);
      const data = tctx.getImageData(0, 0, 160, 120).data;
      let totalLuma = 0;
      for (let i = 0; i < data.length; i += 4) totalLuma += 0.299*data[i] + 0.587*data[i+1] + 0.114*data[i+2];
      const avg = totalLuma / (data.length / 4);
      const lightText = avg < 55 ? "Dark" : avg < 115 ? "Dim" : "Bright";
      lightHud.textContent = "Light: " + lightText;
      const cData = tctx.getImageData(70, 50, 20, 20).data;
      let r=0, g=0, b=0, count = cData.length / 4;
      for (let i=0; i<cData.length; i+=4) { r+=cData[i]; g+=cData[i+1]; b+=cData[i+2]; }
      if (announce) speak(`Center color is ${rgbToColorName(r/count, g/count, b/count)}. Room lighting is ${lightText}.`);
    }

    colorBtn.onclick = () => analyzeColorAndLight(true);

    async function readText() {
      if (video.readyState !== 4 || video.videoWidth === 0) {
        statusEl.textContent = "Camera not ready.";
        return;
      }
      if (typeof Tesseract === 'undefined') {
        speak("OCR library failed to load.");
        statusEl.textContent = "Tesseract unavailable.";
        return;
      }
      statusEl.textContent = "Scanning text with OCR...";
      speak("Scanning text, please hold still.");
      const snap = document.createElement('canvas');
      snap.width = video.videoWidth || 640;
      snap.height = video.videoHeight || 480;
      snap.getContext('2d').drawImage(video, 0, 0, snap.width, snap.height);
      try {
        const { data: { text } } = await Tesseract.recognize(snap, 'eng');
        const clean = text.replace(/\s+/g, ' ').trim();
        speak(clean.length > 2 ? "Text says: " + clean : "No readable text found.");
      } catch (e) { speak("Could not read text."); }
      statusEl.textContent = "Ready.";
    }
    ocrBtn.onclick = readText;

    hcBtn.onclick = () => document.body.classList.toggle("hc");

    sosBtn.onclick = () => {
      speak("Emergency S O S triggered. Getting your location.");
      if (!navigator.geolocation) { sosBox.textContent = "GPS not supported."; return; }
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const lat = pos.coords.latitude.toFixed(5), lon = pos.coords.longitude.toFixed(5);
          sosBox.innerHTML = `SOS Location: ${lat}, ${lon} - <a href="https://maps.google.com/?q=${lat},${lon}" target="_blank">Open in Google Maps</a>`;
          speak(`Emergency location ready.`);
        },
        () => speak("Could not access GPS location.")
      );
    };

    window.addEventListener('keydown', (e) => {
      if (document.activeElement === askInput) return;
      if (e.key.toLowerCase() === 'a' || e.code === 'Space') { e.preventDefault(); runAiScan(""); }
      else if (e.key.toLowerCase() === 'r') readText();
      else if (e.key.toLowerCase() === 'c') analyzeColorAndLight(true);
    });

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null, micActive = false;
    if (SpeechRec) {
      recognition = new SpeechRec();
      recognition.continuous = true;
      recognition.lang = 'en-US';
      recognition.onresult = (event) => {
        const cmd = event.results[event.results.length - 1][0].transcript.toLowerCase().trim();
        statusEl.textContent = "Heard: " + cmd;
        if (cmd.includes("full scan") || cmd.includes("describe") || cmd.includes("everything")) runAiScan("");
        else if (cmd.includes("where") || cmd.includes("what") || cmd.includes("find")) runAiScan(cmd);
        else if (cmd.includes("read") || cmd.includes("text")) readText();
        else if (cmd.includes("color") || cmd.includes("light")) analyzeColorAndLight(true);
        else if (cmd.includes("sos") || cmd.includes("help")) sosBtn.click();
      };
      recognition.onerror = (event) => {
        statusEl.textContent = "Voice error: " + event.error;
      };
      recognition.onend = () => {
        if (micActive) {
          micActive = false;
          micBtn.textContent = "Voice Cmd: OFF";
          micBtn.className = "off";
        }
      };
    }

    micBtn.onclick = () => {
      if (!recognition) { statusEl.textContent = "Voice commands not supported."; return; }
      micActive = !micActive;
      if (micActive) {
        try {
          recognition.start();
          micBtn.textContent = "Voice Cmd: ON";
          micBtn.className = "mic-on";
          statusEl.textContent = "Listening... Say 'describe', 'where is the pen', or 'read text'";
        } catch (e) {
          micActive = false;
          statusEl.textContent = "Could not start voice recognition.";
        }
      } else {
        recognition.stop();
        micBtn.textContent = "Voice Cmd: OFF";
        micBtn.className = "off";
      }
    };

    video.addEventListener('loadedmetadata', () => {
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
    });

    async function startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Camera API unavailable (use HTTPS or localhost).");
      }
      if (currentStream) currentStream.getTracks().forEach(t => t.stop());
      try {
        currentStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode }, audio: false });
      } catch (e) {
        currentStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      video.srcObject = currentStream;
    }

    camBtn.onclick = async () => {
      facingMode = facingMode === "environment" ? "user" : "environment";
      try {
        await startCamera();
      } catch (e) {
        statusEl.textContent = "Camera switch failed: " + e.message;
      }
    };

    async function init() {
      try {
        await startCamera();
      } catch (e) {
        outputEl.textContent = "Camera error: " + e.message;
        statusEl.textContent = "Camera access failed. Allow permissions and use localhost/HTTPS.";
        return;
      }
      setInterval(() => analyzeColorAndLight(false), 3000);
      try {
        if (typeof cocoSsd === 'undefined') {
          throw new Error("COCO-SSD library failed to load.");
        }
        cocoModel = await cocoSsd.load({ base: 'mobilenet_v2' });
        statusEl.textContent = "Live Tracking + Gemini Vision Ready!";
        trackLoop();
      } catch (e) {
        statusEl.textContent = "Live model failed to load (Gemini Vision still available).";
      }
    }
    init();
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
