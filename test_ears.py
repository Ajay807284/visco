import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
SECONDS = 5

print("Model load aagudhu...")
model = WhisperModel("base", device="cpu", compute_type="int8")

print("Pesu! (5 seconds)")
audio = sd.rec(int(SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
sd.wait()
audio = audio.flatten()

segments, info = model.transcribe(audio, language="en")
text = " ".join(s.text for s in segments)
print("You said:", text)