"""Desktop switch for the Qwen4 service started by start-qwen4.cmd."""
import argparse
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
import webbrowser

import psutil

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "qwen4.json"
START = ROOT / "scripts" / "start-qwen4.cmd"
READY = ROOT / "run" / "ready.json"
LOG = READY.with_name("qwen4-switch.log")
HOST = "127.0.0.1"
PORT = 8087
BASE = f"http://{HOST}:{PORT}"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def request_json(path, *, post=False):
    request = urllib.request.Request(
        BASE + path, data=b"{}" if post else None,
        headers={"Content-Type": "application/json"} if post else {},
    )
    with HTTP.open(request, timeout=90 if post else 3) as response:
        return json.load(response)


def listener_pid():
    pids = {conn.pid for conn in psutil.net_connections(kind="tcp")
            if conn.status == psutil.CONN_LISTEN and conn.laddr.port == PORT}
    if len(pids) > 1 or None in pids:
        raise RuntimeError(f"无法确认 {PORT} 端口的唯一监听进程。")
    return next(iter(pids), None)


def is_qwen4_command(argv):
    if not argv:
        return False
    try:
        return (argv[argv.index("-m") + 1] == "serve.server"
                and argv[argv.index("--engine") + 1] == "strata"
                and argv[argv.index("--host") + 1] == HOST
                and argv[argv.index("--port") + 1] == str(PORT)
                and Path(argv[argv.index("--config") + 1]).resolve() == CONFIG
                and Path(argv[argv.index("--ready-file") + 1]).resolve() == READY)
    except (ValueError, IndexError, OSError):
        return False


def matches_ready(record, model):
    return (isinstance(record, dict) and record.get("schema_version") == 1
            and record.get("model_id") == model and record.get("bound_host") == HOST
            and record.get("bound_port") == PORT and type(record.get("pid")) is int
            and record.get("pid") > 0 and isinstance(record.get("created_at"), (float, int))
            and bool(record.get("instance_id")))


def state(model):
    pid = listener_pid()
    if pid is None:
        starting = any(is_qwen4_command(p.info["cmdline"])
                       for p in psutil.process_iter(("cmdline",), ad_value=None))
        return ("starting" if starting else "stopped"), None

    proc = psutil.Process(pid)
    if not is_qwen4_command(proc.cmdline()):
        return "occupied", None
    if not READY.is_file():
        return "starting", None
    record = read_json(READY)
    if (not matches_ready(record, model) or record["pid"] != pid
            or not proc.create_time() <= record["created_at"] <= time.time() + 5):
        raise RuntimeError("Qwen4 的就绪记录与当前进程不符。")
    health = request_json("/health")
    identity = request_json("/v1/telemetry").get("instance", {})
    if (health.get("model") != model or health.get("service") != "strata"
            or identity.get("id") != record["instance_id"] or listener_pid() != pid):
        raise RuntimeError("Qwen4 的接口身份与就绪记录不符。")
    return "running", (proc, record, health)


def clear_stale_ready(model):
    if not READY.exists():
        return
    record = read_json(READY)
    if not matches_ready(record, model):
        raise RuntimeError(f"无法确认旧就绪记录的归属，请检查 {READY}。")
    if listener_pid() is not None or psutil.pid_exists(record["pid"]):
        raise RuntimeError("就绪记录仍对应活跃进程，请稍后再试。")
    if read_json(READY) == record:
        READY.unlink()


def start(config, open_browser):
    model = config["model_name"]
    clear_stale_ready(model)
    print(f"正在后台启动 Qwen4，请等待模型就绪。日志位于 {LOG}")
    command = [os.environ["COMSPEC"], "/d", "/c", str(START)]
    with LOG.open("a", encoding="utf-8") as stream:
        launcher = subprocess.Popen(
            command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if launcher.poll() is not None:
            raise RuntimeError(f"Qwen4 启动进程已退出，退出码 {launcher.returncode}。请查看 {LOG}。")
        if READY.is_file():
            try:
                status, server = state(model)
            except (OSError, ValueError, psutil.NoSuchProcess):
                status, server = "starting", None
            if status == "running" and server[2].get("loaded"):
                print(f"Qwen4 已就绪，可以访问 {BASE}/")
                if open_browser and config.get("open_browser") is not False:
                    webbrowser.open(BASE + "/")
                return
        time.sleep(1)
    raise RuntimeError(f"Qwen4 尚未报告就绪，请查看 {LOG}。")


def stop(model, server):
    proc, record, _ = server
    print("正在卸载 Qwen4 并释放显存。")
    try:
        response = request_json("/unload", post=True)
    except urllib.error.HTTPError as exc:
        if exc.code == 409:
            raise RuntimeError("Qwen4 正在处理请求，请在请求结束后再点一次。") from None
        raise
    if response.get("status") not in ("unloaded", "not loaded"):
        raise RuntimeError("Qwen4 尚未确认卸载，请稍后再试。")
    status, current = state(model)
    if (status != "running" or current[0] != proc or current[1] != record
            or current[2].get("loaded") is not False):
        raise RuntimeError("Qwen4 实例已变化或重新加载，请重新检查状态。")
    proc.terminate()
    proc.wait(timeout=20)
    if listener_pid() is not None:
        raise RuntimeError(f"{PORT} 端口仍有监听进程，请检查服务状态。")
    clear_stale_ready(model)
    print("Qwen4 已停止，显存已释放。")


def main():
    parser = argparse.ArgumentParser(description="启动或停止本机 Qwen4 服务")
    parser.add_argument("-Status", "--status", action="store_true")
    parser.add_argument("-StartOnly", "--start-only", action="store_true")
    parser.add_argument("-NoBrowser", "--no-browser", action="store_true")
    args = parser.parse_args()
    config = read_json(CONFIG)
    model = config["model_name"]
    messages = {"running": f"Qwen4 正在运行（{BASE}/）",
                "starting": "Qwen4 正在启动，请稍等。",
                "stopped": "Qwen4 已停止。",
                "occupied": f"{PORT} 端口已被其他进程占用。"}

    if args.status:
        status, server = state(model)
        print(messages[status])
        if server:
            health = server[2]
            print(f"{model}，上下文 {health.get('max_context', 0):,} token，"
                  f"{'模型已加载' if health.get('loaded') else '模型已卸载'}")
        return

    with READY.with_name("qwen4-switch.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("Qwen4 开关正在处理上一次操作，请稍等。")
            return
        status, server = state(model)
        if status == "stopped":
            start(config, open_browser=not args.no_browser)
        elif status == "running" and not args.start_only:
            stop(model, server)
        else:
            print(messages[status])


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, KeyError, OSError, psutil.Error) as error:
        print(f"Qwen4 开关操作未完成。{error}")
        raise SystemExit(1) from None
