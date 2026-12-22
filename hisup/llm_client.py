"""Minimal client for a local Ollama server (runs inside Colab or on any machine).
Returns parsed JSON plus token counts and latency, so we can report LLM cost per run."""
import json, time, requests

class OllamaClient:
    def __init__(self, model="qwen3:4b", host="http://127.0.0.1:11434", temperature=0.7, timeout=600, max_tokens=256, think=False):
        self.model, self.host, self.temperature, self.timeout, self.max_tokens = model, host, temperature, timeout, max_tokens
        self.think = think
        self.calls, self.prompt_tokens, self.output_tokens, self.seconds = 0, 0, 0, 0.0
        self.length_stops = 0   # replies cut off by num_predict (done_reason == 'length')

    def chat_json(self, system, user, seed=None, schema=None):
        """Ask for a JSON answer. schema: optional JSON schema (Ollama structured outputs)."""
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "format": schema if schema is not None else "json",
                "options": {"temperature": self.temperature, "num_predict": self.max_tokens}}
        if self.model.startswith("qwen3"):          # thinking switch only for models that support it
            body["think"] = self.think
        if seed is not None:
            body["options"]["seed"] = int(seed)
        t0 = time.time()
        r = requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        out = r.json()
        self.calls += 1
        self.seconds += time.time() - t0
        self.prompt_tokens += out.get("prompt_eval_count", 0)
        self.output_tokens += out.get("eval_count", 0)
        if out.get("done_reason") == "length":
            self.length_stops += 1
        text = out["message"]["content"]
        try:
            return json.loads(text), text
        except json.JSONDecodeError:
            return None, text

    def usage(self):
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens, "seconds": round(self.seconds, 1), "length_stops": self.length_stops}
