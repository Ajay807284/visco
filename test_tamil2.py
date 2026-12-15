import os, time
from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
)

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"   # page la exact ID check pannu

tests = [
    "வணக்கம்! உன் பெயர் என்ன? தமிழில் பதில் சொல்லு.",
    "Python la list na enna? Tamil la simple ah explain pannu.",
    "Translate to Tamil: Open the calculator and tell me the time.",
]

with open("tamil_test2.txt", "w", encoding="utf-8") as f:
    for q in tests:
        t = time.time()
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": q}],
            max_tokens=250,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        f.write("Q: " + q + "\n")
        f.write("A: " + r.choices[0].message.content + "\n")
        f.write(f"[TIME] {time.time() - t:.1f}s\n")
        f.write("-" * 40 + "\n")

print("Done. tamil_test2.txt open pannu")