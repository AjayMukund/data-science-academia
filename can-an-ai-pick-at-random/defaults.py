"""The same raffle with the settings the chatbot ships with (its generation_config). Usage: python defaults.py"""
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
from draws_prompts import PROMPTS
torch.set_num_threads(4); N = "Qwen/Qwen2.5-0.5B-Instruct"
t = AutoTokenizer.from_pretrained(N); m = AutoModelForCausalLM.from_pretrained(N).eval(); g = GenerationConfig.from_pretrained(N)
print("temperature", g.temperature, "top_p", g.top_p, "top_k", g.top_k, "repetition_penalty", g.repetition_penalty)
for k in ("number", "raffle"):
    x = torch.tensor([t(t.apply_chat_template([{"role": "user", "content": PROMPTS[k]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids])
    with torch.no_grad(): s = m(x).logits[:, -1].float()
    for w in (RepetitionPenaltyLogitsProcessor(g.repetition_penalty), TemperatureLogitsWarper(g.temperature), TopKLogitsWarper(g.top_k), TopPLogitsWarper(g.top_p)): s = w(x, s)
    p = s.softmax(-1)[0]; v, i = p.topk(6); print(k, "first digit:", [(t.decode(int(j)), round(float(a), 3)) for a, j in zip(v, i) if a > 0])
