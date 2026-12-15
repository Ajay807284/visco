import asyncio, os
import edge_tts

TEXT = "வணக்கம் அஜய்! நான் விஸ்கோ. உங்களுக்கு எப்படி உதவலாம்?"
VOICES = {
    "pallavi": "ta-IN-PallaviNeural",
    "valluvar": "ta-IN-ValluvarNeural",
}

async def main():
    for name, voice in VOICES.items():
        await edge_tts.Communicate(TEXT, voice).save(f"tamil_{name}.mp3")
        print("saved", name)

asyncio.run(main())
os.startfile("tamil_pallavi.mp3")