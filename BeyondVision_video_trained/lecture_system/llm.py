"""Pluggable LLM backend. Choose with environment variables:

  LLM_PROVIDER=local       (default when transformers+torch are installed) local offline HF model
  LLM_PROVIDER=none        no LLM: answers show the best lecture passages only
  LLM_PROVIDER=anthropic   needs ANTHROPIC_API_KEY (pip install anthropic); LLM_MODEL optional
  LLM_PROVIDER=ollama      local model via Ollama (ollama pull llama3.2); OLLAMA_MODEL optional

PowerShell example:
  $env:LLM_PROVIDER="anthropic"; $env:ANTHROPIC_API_KEY="your-key-here"
"""
import json
import os
import urllib.request

_local_cache = {}


def _local_available():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def provider():
    env = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if env:
        return env
    return "local" if _local_available() else "none"


def available():
    return provider() in ("anthropic", "ollama", "local")


def _generate_local(prompt, system="", max_tokens=512):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from config import LOCAL_LLM_MODEL

    if "model" not in _local_cache:
        tok = AutoTokenizer.from_pretrained(LOCAL_LLM_MODEL)
        mod = AutoModelForCausalLM.from_pretrained(LOCAL_LLM_MODEL)
        mod.eval()
        _local_cache["tok"] = tok
        _local_cache["model"] = mod
    tok, mod = _local_cache["tok"], _local_cache["model"]

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = mod.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def generate(prompt, system="", max_tokens=1500):
    p = provider()
    if p == "local":
        return _generate_local(prompt, system=system, max_tokens=min(max_tokens, 600))
    if p == "anthropic":
        import anthropic
        client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
        msg = client.messages.create(
            model=os.environ.get("LLM_MODEL", "claude-sonnet-5-5"),
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")
    if p == "ollama":
        payload = {
            "model": os.environ.get("OLLAMA_MODEL", "llama3.2"),
            "stream": False,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat"),
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.load(resp)["message"]["content"]
    raise RuntimeError("No LLM configured (set LLM_PROVIDER to 'local', 'anthropic', or 'ollama').")
