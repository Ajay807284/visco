import os
from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"],
)

tests = [
    "வணக்கம்! உன் பெயர் என்ன? தமிழில் பதில் சொல்லு.",
    "Python la list na enna? Tamil la simple ah explain pannu.",
    "Translate to Tamil: Open the calculator and tell me the time.",
]

with open("tamil_test.txt", "w", encoding="utf-8") as f:
    for q in tests:
        r = client.chat.completions.create(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            messages=[{"role": "user", "content": q}],
            max_tokens=250,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        f.write("Q: " + q + "\n")
        f.write("A: " + r.choices[0].message.content + "\n")
        f.write("-" * 40 + "\n")

print("Done. tamil_test.txt open pannu")