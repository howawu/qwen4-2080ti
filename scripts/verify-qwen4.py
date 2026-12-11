import json
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
base_url = "http://127.0.0.1:8087"
# The served model id is whatever the running engine reports (run/ready.json).
model = json.loads((root / "run" / "ready.json").read_text(encoding="utf-8-sig"))["model_id"]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def get_json(path):
    with opener.open(base_url + path, timeout=10) as response:
        return json.load(response)

def chat_request(prompt, max_tokens, stream):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

def ask(prompt, expected, limit):
    start = time.monotonic()
    with opener.open(chat_request(prompt, limit, False), timeout=240) as response:
        result = json.load(response)
    message = result["choices"][0]["message"].get("content")
    if not isinstance(message, str) or expected not in message:
        raise AssertionError(f"Expected {expected!r}, got {message!r}")
    return {
        "answer": message,
        "usage": result.get("usage"),
        "timings": result.get("timings"),
        "elapsed_s": round(time.monotonic() - start, 3),
    }

health = get_json("/health")
if health.get("loaded") is not True or health.get("model") != model:
    raise AssertionError(f"Unexpected model health: {health}")
models = get_json("/v1/models")
if model not in {entry["id"] for entry in models["data"]}:
    raise AssertionError(f"Model absent from /v1/models: {models}")
results = {
    "health": health,
    "arithmetic": ask("17 乘以 29 再减去 8 等于多少？只回复数字。", "485", 32),
}
print("Arithmetic:", results["arithmetic"]["answer"], flush=True)

text = "\n".join(f"编号{i:03d}的样本通过例行检查，记录已入档。" for i in range(120))
prefix = ("请只报告文末校验码。\n" + text + "\n文末校验码为 ")
for label, code in [("prefill", "Q4-VERIFY-1867"), ("changed_suffix", "Q4-VERIFY-7829")]:
    outcome = ask(prefix + code + "。请原样返回校验码。", code, 48)
    if outcome["usage"]["prompt_tokens"] < 1800:
        raise AssertionError(f"Prompt too short to exercise chunked prefill: {outcome['usage']}")
    results[label] = outcome
    print(label, outcome["usage"], outcome["answer"], flush=True)

start = time.monotonic()
first_content = None
stream_text = []
done = False
usage = None
timings = None
with opener.open(chat_request("请用中文写两三句话，解释为什么天空通常看起来是蓝色的。", 110, True),
                 timeout=240) as response:
    for item in response:
        line = item.decode("utf-8")
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        event = json.loads(payload)
        usage = event.get("usage") or usage
        timings = event.get("timings") or timings
        for choice in event.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                stream_text.append(content)
                if first_content is None:
                    first_content = time.monotonic()
if not done or first_content is None:
    raise AssertionError("The streaming response lacked content or its completion marker.")
results["stream"] = {
    "answer": "".join(stream_text),
    "usage": usage,
    "timings": timings,
    "first_content_s": round(first_content - start, 3),
    "elapsed_s": round(time.monotonic() - start, 3),
}
target = root / "run" / "verified-generation.json"
target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("Streaming:", results["stream"], flush=True)
print(f"Verified {model}: {target}", flush=True)
