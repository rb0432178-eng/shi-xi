"""一键启动后端与 Streamlit 前端。"""

import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from app.config import config

ROOT_DIR = Path(__file__).resolve().parent


def wait_for_service(url: str, timeout: float = 30.0) -> bool:
    """等待服务健康检查通过。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    return False


def terminate(proc: subprocess.Popen):
    """尽量优雅地结束后台子进程。"""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    if not config.DEEPSEEK_API_KEY:
        print("⚠️ 未检测到 DEEPSEEK_API_KEY，请先复制 .env.example 为 .env 并填写密钥")

    backend_url = f"http://{config.HOST}:{config.PORT}"
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["BACKEND_URL"] = backend_url
    # 由 start.py 统一打开浏览器，避免 Streamlit 首次运行的邮箱引导阻塞
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        config.HOST,
        "--port",
        str(config.PORT),
    ]
    frontend_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend/streamlit_app.py",
        "--server.port",
        str(config.FRONTEND_PORT),
        "--server.headless",
        "true",
    ]

    processes: list[subprocess.Popen] = []
    try:
        print("🚀 正在启动后端...")
        backend = subprocess.Popen(backend_cmd, cwd=ROOT_DIR, env=env)
        processes.append(backend)

        # 首次启动需要加载 Embedding 模型，等待时间适当放宽
        if not wait_for_service(f"{backend_url}/health", timeout=120.0):
            print("❌ 后端启动失败，请检查端口是否被占用或依赖是否安装完整")
            return 1

        print(f"✅ 后端已启动：{backend_url}  （API 文档：{backend_url}/docs）")
        print("🚀 正在启动 Streamlit 前端...")
        frontend = subprocess.Popen(frontend_cmd, cwd=ROOT_DIR, env=env)
        processes.append(frontend)
        frontend_url = f"http://localhost:{config.FRONTEND_PORT}"
        if not wait_for_service(f"{frontend_url}/_stcore/health"):
            print("❌ 前端启动失败，请检查 streamlit 是否已安装")
            return 1

        print(
            f"✅ 前端已启动：{frontend_url}\n"
            "按 Ctrl+C 可同时关闭前后端服务"
        )
        if os.getenv("NO_BROWSER") != "1":
            webbrowser.open(frontend_url)

        while True:
            for proc in processes:
                code = proc.poll()
                if code is not None:
                    print(f"⚠️ 有服务已退出（退出码 {code}），正在停止其余服务")
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n🛑 收到退出信号，正在关闭服务...")
        return 0
    finally:
        for proc in processes:
            terminate(proc)


if __name__ == "__main__":
    raise SystemExit(main())
