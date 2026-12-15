import os, re, json, subprocess, webbrowser, time, threading, asyncio, ctypes, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime
import numpy as np
import sounddevice as sd
import pyttsx3
import edge_tts
from openai import OpenAI
from faster_whisper import WhisperModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Brain ----
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
)
MODEL_EN = "nvidia/nemotron-3.5-lightning-30b-a3b"    # English: fast
MODEL_TA = "nvidia/nemotron-3.5-super-vl-120b-a12b"   # Tamil: better

# ---- Settings ----
SAMPLE_RATE = 16000
MIN_THRESHOLD = 0.01
NOISE_MULTIPLIER = 2.5  # innum stop aagala na 3.5 try pannu
SILENCE_SECONDS = 0.8
MAX_SECONDS = 10
MIN_AUDIO_SECONDS = 0.6
CHUNK = 0.2
MEMORY_FILE = os.path.join(BASE_DIR, "visco_memory.json")   # conversation (short-term)
FACTS_FILE = os.path.join(BASE_DIR, "visco_facts.json")     # notes (long-term)
MAX_FACTS = 30
WHISPER_PROMPT = "VISCO, Ajay, notepad, calculator, YouTube."
VOICE_TA = "ta-IN-PallaviNeural"   # illa "ta-IN-ValluvarNeural"
TTS_FILE = os.path.join(BASE_DIR, "visco_tts.mp3")
# Wake word: Whisper "VISCO" ah thappa ketta variants. Thappa ketta word ah inga add pannu
WAKE_RE = re.compile(r"\b(?:visco|visko|vesco|disco|fisco)\b|விஸ்கோ|விஸ்கொ", re.IGNORECASE)
AWAKE_SECONDS = 30      # wake aana apram evlo neram wake word thevai illa
DEBUG = True
UI_PORT = 8765

state = {"mode": "voice", "lang": "en", "threshold": MIN_THRESHOLD, "awake_until": 0}

# ---- 3D UI ----
ui = {"status": "starting", "you": "", "visco": ""}

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>VISCO</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--ink:#050912;--text:#dff6ff;--dim:#6f8aa0}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:radial-gradient(ellipse at 50% 40%,#0b1730 0%,var(--ink) 70%);color:var(--text);font-family:"Segoe UI","Nirmala UI",system-ui,sans-serif;overflow:hidden}
canvas{position:fixed;inset:0;width:100%;height:100%;display:block}
#hud{position:fixed;left:0;right:0;bottom:6vh;text-align:center;padding:0 6vw}
#status{font-size:1.4rem;letter-spacing:.04em}
#you{color:var(--dim);margin-top:.8rem;min-height:1.4em}
#visco{margin:.4rem auto 0;max-width:60ch;min-height:2.8em;line-height:1.45}
</style></head><body>
<canvas id="c"></canvas>
<div id="hud"><div id="status">Starting</div><div id="you"></div><div id="visco"></div></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const COL = {starting:0x4de1ff, calibrating:0xffb347, idle:0x4de1ff, listening:0x4de1ff, thinking:0xffb347, speaking:0x7dffb2};
const LABEL = {starting:"Starting", calibrating:"Calibrating, stay quiet", idle:"Ready", listening:"Listening", thinking:"Thinking", speaking:"Speaking"};
const SPEED = {starting:.3, calibrating:.5, idle:.15, listening:.3, thinking:1.4, speaking:.6};

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 100);
const renderer = new THREE.WebGLRenderer({canvas: document.getElementById("c"), antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
function resize(){
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.position.z = camera.aspect < 1 ? 8.5 : 6;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize); resize();

const group = new THREE.Group(); scene.add(group);
const color = new THREE.Color(COL.idle), target = new THREE.Color(COL.idle);

const core = new THREE.Mesh(new THREE.IcosahedronGeometry(1.3, 2),
  new THREE.MeshBasicMaterial({color: 0x4de1ff, wireframe: true, transparent: true, opacity: .55}));
const heart = new THREE.Mesh(new THREE.SphereGeometry(.55, 32, 32),
  new THREE.MeshBasicMaterial({color: 0x4de1ff, transparent: true, opacity: .9}));
group.add(core, heart);

const N = 900, pos = new Float32Array(N * 3);
for (let i = 0; i < N; i++) {
  const u = Math.random() * 2 - 1, a = Math.random() * Math.PI * 2;
  const r = 2.1 + Math.random() * .25, s = Math.sqrt(1 - u * u);
  pos[i*3] = r * s * Math.cos(a); pos[i*3+1] = r * u; pos[i*3+2] = r * s * Math.sin(a);
}
const geo = new THREE.BufferGeometry();
geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
const shell = new THREE.Points(geo, new THREE.PointsMaterial({color: 0x4de1ff, size: .03, transparent: true, opacity: .8}));
group.add(shell);

const rings = [];
for (let i = 0; i < 2; i++) {
  const m = new THREE.Mesh(new THREE.TorusGeometry(1.75 + i * .3, .012, 8, 160),
    new THREE.MeshBasicMaterial({color: 0x4de1ff, transparent: true, opacity: .7}));
  m.rotation.x = Math.PI / 2.4 + i * .6; m.rotation.y = i * .8;
  group.add(m); rings.push(m);
}
const mats = [core.material, heart.material, shell.material, rings[0].material, rings[1].material];

let status = "starting";
const mouse = {x: 0, y: 0};
addEventListener("pointermove", e => { mouse.x = e.clientX / innerWidth - .5; mouse.y = e.clientY / innerHeight - .5; });
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches ? .3 : 1;
const clock = new THREE.Clock();

function frame(){
  const t = clock.getElapsedTime();
  target.set(COL[status] || COL.idle);
  color.lerp(target, .06);
  mats.forEach(m => m.color.copy(color));

  const sp = (SPEED[status] || .2) * calm;
  core.rotation.y += .012 * sp; core.rotation.x += .006 * sp;
  shell.rotation.y -= .0045 * sp;
  rings[0].rotation.z += .01 * sp; rings[1].rotation.z -= .014 * sp;

  let pulse = 1 + .03 * Math.sin(t * 1.2) * calm;
  if (status === "speaking") pulse = 1 + (.12 * Math.abs(Math.sin(t * 9)) + .05 * Math.sin(t * 23)) * calm;
  else if (status === "listening") pulse = 1 + .06 * Math.sin(t * 2.2) * calm;
  const think = status === "thinking" ? .85 + .15 * Math.sin(t * 6) : 1;
  heart.scale.setScalar(pulse * think);
  core.scale.setScalar(1 + (pulse - 1) * .5);

  group.rotation.y += (mouse.x * 1.2 - group.rotation.y) * .03;
  group.rotation.x += (mouse.y * .8 - group.rotation.x) * .03;
  renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
frame();

async function poll(){
  try {
    const s = await (await fetch("/state", {cache: "no-store"})).json();
    status = s.status;
    document.getElementById("status").textContent = LABEL[status] || status;
    document.getElementById("you").textContent = s.you ? "You: " + s.you : "";
    document.getElementById("visco").textContent = s.visco;
  } catch (e) {
    document.getElementById("status").textContent = "Disconnected";
  }
}
setInterval(poll, 250); poll();
</script></body></html>"""

class UIHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/state"):
            body, ctype = json.dumps(ui).encode("utf-8"), "application/json"
        else:
            body, ctype = HTML.encode("utf-8"), "text/html; charset=utf-8"
        try:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, *args):
        pass

def start_ui():
    server = ThreadingHTTPServer(("127.0.0.1", UI_PORT), UIHandler)   # localhost mattum
    threading.Thread(target=server.serve_forever, daemon=True).start()
    webbrowser.open(f"http://127.0.0.1:{UI_PORT}")

start_ui()

# ---- Ears ----
whisper_en = WhisperModel("base.en", device="cpu", compute_type="int8")
whisper_ta = None   # Tamil mode la mudhal thadava load aagum

def get_whisper():
    global whisper_ta
    if state["lang"] == "ta":
        if whisper_ta is None:
            ui.update(status="calibrating", visco="Loading Tamil ears...")
            print("[EARS] Tamil model load aagudhu (first time download aagum)...")
            whisper_ta = WhisperModel("small", device="cpu", compute_type="int8")
        return whisper_ta, "ta", "விஸ்கோ"
    return whisper_en, "en", WHISPER_PROMPT

def calibrate():
    ui.update(status="calibrating", visco="Stay quiet for 2 seconds")
    print("[MIC] Calibrating... 2 second quiet ah iru")
    rec = sd.rec(int(2 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    rec = rec.flatten()
    n = int(CHUNK * SAMPLE_RATE)
    levels = [float(np.sqrt(np.mean(rec[i:i + n] ** 2))) for i in range(0, len(rec) - n, n)]
    noise = float(np.percentile(levels, 90))
    state["threshold"] = max(MIN_THRESHOLD, noise * NOISE_MULTIPLIER)
    print(f"[MIC] room noise = {noise:.4f}, threshold = {state['threshold']:.4f}")

# ---- Mouth ----
def play_mp3(path):
    """Windows built-in player, extra install thevai illa."""
    winmm = ctypes.windll.winmm
    winmm.mciSendStringW("close visco", None, 0, None)
    winmm.mciSendStringW(f'open "{path}" type mpegvideo alias visco', None, 0, None)
    winmm.mciSendStringW("play visco wait", None, 0, None)
    winmm.mciSendStringW("close visco", None, 0, None)

def speak(text):
    print("VISCO:", text)
    ui.update(visco=text)
    if state["mode"] != "voice":
        ui.update(status="idle")
        return
    ui.update(status="speaking")
    try:
        if state["lang"] == "ta":
            asyncio.run(edge_tts.Communicate(text, VOICE_TA).save(TTS_FILE))
            play_mp3(TTS_FILE)
        else:
            eng = pyttsx3.init()          # ovvoru thadavaiyum pudhu engine
            eng.setProperty("rate", 175)
            eng.say(text)
            eng.runAndWait()
            eng.stop()
    except Exception as e:
        print("(voice error:", e, ")")
    time.sleep(0.4)
    ui.update(status="idle")

def record_until_silence():
    print("Listening...")
    ui.update(status="listening")
    chunk_size = int(CHUNK * SAMPLE_RATE)
    max_chunks = int(MAX_SECONDS / CHUNK)
    silence_limit = int(SILENCE_SECONDS / CHUNK)
    threshold = state["threshold"]

    frames, started, silent_chunks, prev = [], False, 0, None

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        for _ in range(max_chunks):
            data, _overflow = stream.read(chunk_size)
            volume = float(np.sqrt(np.mean(data ** 2)))

            if volume > threshold:
                if not started and prev is not None:
                    frames.append(prev)
                started = True
                silent_chunks = 0
                frames.append(data)
            elif started:
                frames.append(data)
                silent_chunks += 1
                if silent_chunks >= silence_limit:
                    break
            else:
                prev = data

    if not frames:
        return None
    return np.concatenate(frames).flatten()

def listen():
    audio = record_until_silence()
    if audio is None:
        return ""

    seconds = len(audio) / SAMPLE_RATE
    print(f"[AUDIO] {seconds:.1f}s recorded")
    if seconds < MIN_AUDIO_SECONDS:
        return ""

    ui.update(status="thinking")
    model, lang, prompt = get_whisper()
    t = time.time()
    segments, _ = model.transcribe(
        audio,
        language=lang,
        initial_prompt=prompt,
        vad_filter=True,
        beam_size=1,
        condition_on_previous_text=False,
    )
    good = [s.text for s in segments if s.no_speech_prob < 0.6]
    text = " ".join(good).strip()
    print(f"[TIME] Whisper: {time.time() - t:.1f}s")
    return text

def get_input():
    if state["mode"] == "voice":
        return listen()
    return input("You (text): ").strip()

def confirm(question):
    """Permanent actions ku 'yes' kekkum (wake word thevai illa)."""
    speak(question)
    answer = get_input().lower()
    return "yes" in answer or "yeah" in answer

# ---- Memory: conversation (short-term) ----
def load_memory():
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_memory(history):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# ---- Memory: notes (long-term) ----
# ⚠️ Password, OTP, bank details, ID numbers inga "remember" pannaadhe.
# Notes ovvoru brain call kum NVIDIA API ku anuppappadum.
def load_facts():
    if os.path.exists(FACTS_FILE):
        with open(FACTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_facts(facts):
    with open(FACTS_FILE, "w", encoding="utf-8") as f:
        json.dump(facts, f, ensure_ascii=False, indent=2)

def memory_command(text):
    """Python dhaan notes handle pannum. Brain ku idhula power illa."""
    low = text.lower()
    m = re.search(r"remember that (.+)", text, re.IGNORECASE)
    if m:
        fact = m.group(1).strip(" .!?")[:200]
        facts = load_facts()
        if len(facts) >= MAX_FACTS:
            return "My notes are full. Say forget everything first."
        facts.append(fact)
        save_facts(facts)
        return f"Saved: {fact}."
    if "what do you remember" in low or "what do you know about me" in low:
        facts = load_facts()
        if not facts:
            return "I have no saved notes yet."
        return "I remember: " + "; ".join(facts[-5:]) + "."
    if "forget everything" in low:
        if confirm("Delete all my saved notes? Say yes to confirm."):
            save_facts([])
            return "All notes deleted."
        return "Okay, I kept them."
    return None

# ---- Hands (whitelist: idhu mattum dhaan allowed) ----
def close_app(exe_names, force, ok_msg, not_running_msg):
    for exe in exe_names:
        cmd = ["taskkill", "/IM", exe] + (["/F"] if force else [])
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return ok_msg
    return not_running_msg

def web_search(query):
    query = (query or "").strip()[:200]
    if not query:
        return "Tell me what to search for."
    webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
    return "Searching the web."

# name: (description for brain, default reply, function that takes one argument)
ACTIONS = {
    "open_calculator": ("Open the calculator", "Calculator opened.",
                        lambda a: os.startfile("calc.exe")),
    "open_notepad": ("Open Notepad", "Notepad opened.",
                     lambda a: os.startfile("notepad.exe")),
    "open_youtube": ("Open YouTube", "Opening YouTube.",
                     lambda a: webbrowser.open("https://www.youtube.com")),
    "close_calculator": ("Close the calculator", "Calculator closed.",
                         lambda a: close_app(["CalculatorApp.exe", "Calculator.exe"], True,
                                             "Calculator closed.", "Calculator is not running.")),
    "close_notepad": ("Close Notepad (it will ask to save first)", "Closing Notepad.",
                      lambda a: close_app(["notepad.exe"], False,
                                          "Closing Notepad.", "Notepad is not running.")),
    "web_search": ("Search Google in the browser. Put the search query in the arg field",
                   "Searching the web.", web_search),
}

# Tamil mode la Python sollum messages
TAMIL_MSG = {
    "Calculator opened.": "கால்குலேட்டர் திறக்கப்பட்டது.",
    "Notepad opened.": "நோட்பேட் திறக்கப்பட்டது.",
    "Opening YouTube.": "யூடியூப் திறக்கிறேன்.",
    "Calculator closed.": "கால்குலேட்டர் மூடப்பட்டது.",
    "Closing Notepad.": "நோட்பேட் மூடுகிறேன்.",
    "Calculator is not running.": "கால்குலேட்டர் இயங்கவில்லை.",
    "Notepad is not running.": "நோட்பேட் இயங்கவில்லை.",
    "Searching the web.": "இணையத்தில் தேடுகிறேன்.",
    "Tell me what to search for.": "எதைத் தேட வேண்டும் என்று சொல்லுங்கள்.",
    "Sorry, that did not work.": "மன்னிக்கவும், அது வேலை செய்யவில்லை.",
    "Sorry, I can't do that yet.": "மன்னிக்கவும், இதை இன்னும் என்னால் செய்ய முடியாது.",
    "Done.": "முடிந்தது.",
}

def say_msg(msg):
    return TAMIL_MSG.get(msg, msg) if state["lang"] == "ta" else msg

def parse_reply(raw):
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        data = json.loads(raw[start:end])
        return data.get("action", "none"), data.get("reply", ""), str(data.get("arg", "") or "")
    except Exception:
        return "none", raw, ""

# ---- Think ----
def make_system():
    now = datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
    action_list = "\n".join(f"- {name}: {desc}" for name, (desc, _, _) in ACTIONS.items())
    facts = load_facts()
    facts_text = ""
    if facts:
        facts_text = ("Saved notes about Ajay (use them when relevant, never invent others):\n"
                      + "\n".join(f"- {x}" for x in facts) + "\n")
    if state["lang"] == "ta":
        lang_rule = ("The user speaks Tamil. Write the reply ONLY in Tamil script. "
                     "Never use any other language or script (no English, Japanese, Albanian, etc.), "
                     "except action names, which stay in English. ")
    else:
        lang_rule = ""
    return {
        "role": "system",
        "content": (
            "You are VISCO, Ajay's personal voice assistant. Your name is VISCO. "
            "If asked what model powers you, say you are VISCO, powered by an NVIDIA Nemotron model. "
            "Personality: warm, direct and practical. Your replies are spoken aloud, so keep them short. "
            "If a command is unclear, ask one short clarifying question. "
            "If you do not know something, say so honestly. Never invent facts. "
            f"Current date and time: {now}. " + lang_rule + "\n" + facts_text +
            "The user talks to you by voice and speech recognition sometimes mishears words "
            "(for example 'node pad' means Notepad, 'calculate' means calculator). "
            "Understand the intent sensibly. "
            "Reply with ONLY a JSON object and nothing else, like: "
            '{"action": "<action name or none>", "arg": "<input for the action, else empty>", '
            '"reply": "<spoken reply>"}. '
            "The reply must be at most 2 short spoken sentences, with no lists or markdown. "
            "You can ONLY do the actions listed below. Never claim you opened, closed or searched anything "
            "yourself: the system does it when you set the action. "
            "If the user asks you to open, close or search, you MUST set the matching action, "
            "never just say it is done. "
            "If the user asks for something that is not listed, set action to none and say you can't do that yet. "
            "Available actions:\n" + action_list
        ),
    }

def think(history):
    t = time.time()
    model = MODEL_TA if state["lang"] == "ta" else MODEL_EN
    response = client.chat.completions.create(
        model=model,
        messages=[make_system()] + history[-10:],
        max_tokens=200,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    print(f"[TIME] Brain ({'Super' if state['lang'] == 'ta' else 'Lightning'}): {time.time() - t:.1f}s")
    return response.choices[0].message.content

# ---- Main loop ----
history = load_memory()
calibrate()
speak("VISCO online. Say VISCO, then your command.")

while True:
    user_text = get_input()
    if len(user_text) < 2:
        continue

    # wake word (voice mode la mattum)
    if state["mode"] == "voice":
        m = WAKE_RE.search(user_text)
        if m:
            user_text = (user_text[:m.start()] + " " + user_text[m.end():]).strip(" ,.!?")
            state["awake_until"] = time.time() + AWAKE_SECONDS
            if len(user_text) < 2:
                speak("Yes?" if state["lang"] == "en" else "சொல்லுங்கள்.")
                continue
        elif time.time() > state["awake_until"]:
            if DEBUG:
                print("[ignored]", user_text)
            continue
        else:
            state["awake_until"] = time.time() + AWAKE_SECONDS   # conversation continue

    print("You:", user_text)
    ui.update(you=user_text, status="thinking")
    low = user_text.lower()

    # mode switch
    if "text mode" in low:
        speak("Switching to text mode. Type your commands.")
        state["mode"] = "text"
        continue
    if "voice mode" in low:
        state["mode"] = "voice"
        speak("Back to voice mode.")
        continue
    if "tamil mode" in low or "தமிழ் மோட்" in low:
        state["lang"] = "ta"
        get_whisper()   # Tamil ears load
        speak("சரி, இனி தமிழில் பேசலாம்.")
        continue
    if "english mode" in low or "இங்கிலீஷ் மோட்" in low or "ஆங்கில மோட்" in low:
        state["lang"] = "en"
        speak("Okay, switching to English.")
        continue

    # notes (English mode la mattum)
    if state["lang"] == "en":
        note_reply = memory_command(user_text)
        if note_reply:
            speak(note_reply)
            continue

    # exit
    if "bye" in low or low.strip(" .!?") in ("பை", "போதும்"):
        speak("Bye Ajay!" if state["lang"] == "en" else "சரி அஜய், பை!")
        break

    # brain suggests, Python decides
    history.append({"role": "user", "content": user_text})
    raw = think(history)
    action, reply, arg = parse_reply(raw)

    if DEBUG:
        print("DEBUG raw:", raw)
        print("DEBUG action:", action, "| arg:", arg)

    if action in ACTIONS:
        _, done_msg, func = ACTIONS[action]
        try:
            result = func(arg)
            reply = say_msg(result if isinstance(result, str) else done_msg)
        except Exception as e:
            print("DEBUG error:", e)
            reply = say_msg("Sorry, that did not work.")
    elif action != "none":
        reply = say_msg("Sorry, I can't do that yet.")

    if not reply:
        reply = say_msg("Done.")

    history.append({"role": "assistant", "content": reply})
    save_memory(history)
    speak(reply)