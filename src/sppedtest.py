import sys, time, torch
sys.path.insert(0, "src")
from common import load_model, generate, load_image, EXTRACT_PROMPT

use_4bit = "--4bit" in sys.argv
model, proc = load_model(load_4bit=use_4bit)
print("4bit:", use_4bit, "| dtype:", model.dtype)
print("device map:", getattr(model, "hf_device_map", None))
print("GPU mem(GB):", round(torch.cuda.memory_allocated() / 1e9, 2))
img = load_image("data/test/images/test_00000.jpg", 640)
t = time.time()
out = generate(model, proc, [img], [EXTRACT_PROMPT], max_new_tokens=64)
sec = time.time() - t
n = len(proc.tokenizer(out[0])["input_ids"])
print(f"{n} tokens / {sec:.1f}s = {n / sec:.1f} tok/s")
print(out[0][:200])