"""Manage the bundled SearXNG instance (clone + Windows patch + conda env + start/stop/status).

SearXNG runs natively (no Docker): ``python -m searx.webapp`` inside its own conda
environment ``wideseek-searxng``.  A single small patch makes it import on Windows
(the ``pwd`` module is POSIX-only and only used in an error log path).
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import time
from pathlib import Path

import httpx

from .config import PROJECT_ROOT, get_settings
from .utils import log

logger = log("wideseek.searxng")
SEARXNG_REPO = "https://github.com/searxng/searxng.git"
ENV_NAME = "wideseek-searxng"


def _conda_exe() -> str:
    return os.environ.get("CONDA_EXE") or shutil.which("conda") or "conda"


def env_python() -> Path | None:
    """Python interpreter of the dedicated conda env (works for miniconda/anaconda layouts)."""
    exe_rel = "python.exe" if os.name == "nt" else "bin/python"
    candidates: list[Path] = []
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        p = Path(prefix)
        root = p.parent.parent if p.parent.name == "envs" else p
        candidates.append(root / "envs" / ENV_NAME / exe_rel)
    for base in (
        "D:/anaconda3",
        "D:/miniconda3",
        "C:/ProgramData/anaconda3",
        "C:/ProgramData/miniconda3",
        os.path.expanduser("~/anaconda3"),
        os.path.expanduser("~/miniconda3"),
        "/opt/conda",
    ):
        candidates.append(Path(base) / "envs" / ENV_NAME / exe_rel)
    for c in candidates:
        if c.exists():
            return c
    try:
        out = subprocess.run([_conda_exe(), "info", "--base"], capture_output=True, text=True, timeout=8)
        base = out.stdout.strip()
        if base:
            c = Path(base) / "envs" / ENV_NAME / exe_rel
            if c.exists():
                return c
    except Exception:  # noqa: BLE001 - conda may not be installed; fall back to PATH
        logger.debug("cannot probe conda base env for searxng python", exc_info=True)
    return None


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    logger.info("$ %s", " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True, **kw)


def apply_windows_patch(repo: Path) -> bool:
    f = repo / "searx" / "valkeydb.py"
    if not f.exists():
        return False
    src = f.read_text(encoding="utf-8")
    if "import pwd\n" not in src and "pwd = None" in src:
        return True  # already patched
    if "import pwd" not in src:
        return True  # upstream changed; nothing to do
    src = src.replace("import os\nimport pwd\nimport logging", "import os\nimport logging\n\ntry:  # POSIX only (not available on Windows)\n    import pwd\nexcept ImportError:\n    pwd = None", 1)
    src = src.replace(
        "        _pw = pwd.getpwuid(os.getuid())\n        logger.exception(\"[%s (%s)] can't connect valkey DB ...\", _pw.pw_name, _pw.pw_uid)",
        "        if pwd is not None:\n            _pw = pwd.getpwuid(os.getuid())\n            logger.exception(\"[%s (%s)] can't connect valkey DB ...\", _pw.pw_name, _pw.pw_uid)\n        else:  # e.g. Windows\n            logger.exception(\"can't connect valkey DB ...\")",
        1,
    )
    if "import pwd\n" in src and "pwd = None" not in src:
        # generic fallback: make the import optional wherever it is
        src = src.replace("import pwd", "try:\n    import pwd\nexcept ImportError:\n    pwd = None", 1)
    f.write_text(src, encoding="utf-8")
    logger.info("patched %s for Windows", f)
    return True


def apply_bing_international_patch(repo: Path) -> bool:
    """cn.bing.com needs ``ensearch=1`` to serve international (English) results; upstream's bing engine
    only sends ``setlang`` which cn.bing.com ignores.  Tiny, idempotent patch to the vendored engine."""
    f = repo / "searx" / "engines" / "bing.py"
    if not f.exists():
        return False
    src = f.read_text(encoding="utf-8")
    if "ensearch" in src:
        return True
    anchor = '    params["url"] = f"{base_url}/search?{urlencode(query_params)}"'
    if anchor not in src:
        logger.warning("bing engine changed upstream; ensearch patch not applied")
        return False
    patched = (
        '    if base_url.startswith("https://cn.bing.com") and str(params.get("searxng_locale", "")).startswith("en"):\n'
        '        query_params["ensearch"] = 1  # international version (WideSeek patch)\n'
        + anchor
    )
    f.write_text(src.replace(anchor, patched, 1), encoding="utf-8")
    logger.info("patched %s (ensearch for cn.bing.com)", f)
    return True


def apply_cn_engine_patches(repo: Path) -> None:
    """Fix upstream bugs in SearXNG's sogou.py (AttributeError on next_request) and 360search.py (URL concat)."""
    sogou = repo / "searx" / "engines" / "sogou.py"
    if sogou.exists():
        src = sogou.read_text(encoding="utf-8")
        old_sogou = (
            '    if (\n'
            '        resp.status_code == 302\n'
            '        and resp.next_request is not None\n'
            '        and str(resp.next_request.url).startswith("http://www.sogou.com/antispider")\n'
            '    ):\n'
            '        raise SearxEngineCaptchaException()'
        )
        new_sogou = (
            '    loc = resp.headers.get("location", "") or resp.headers.get("Location", "")\n'
            '    if resp.status_code in (301, 302, 303, 307) and (\n'
            '        "antispider" in loc or "/captcha" in loc or "verify" in loc\n'
            '    ):\n'
            '        raise SearxEngineCaptchaException()'
        )
        if old_sogou in src:
            sogou.write_text(src.replace(old_sogou, new_sogou, 1), encoding="utf-8")
            logger.info("patched %s (captcha header check)", sogou)

    s360 = repo / "searx" / "engines" / "360search.py"
    if s360.exists():
        src = s360.read_text(encoding="utf-8")
        old_360 = (
            '    for item in dom.xpath(\'//li[contains(@class, "res-list")]\'):\n'
            '        title = extract_text(item.xpath(\'.//h3[contains(@class, "res-title")]/a\'))\n\n'
            '        url = extract_text(item.xpath(\'.//h3[contains(@class, "res-title")]/a/@data-mdurl\'))\n'
            '        if not url:\n'
            '            url = extract_text(item.xpath(\'.//h3[contains(@class, "res-title")]/a/@href\'))'
        )
        new_360 = (
            '    for item in dom.xpath(\'//li[contains(@class, "res-list")]\'):\n'
            '        anchors = item.xpath(\'.//h3[contains(@class, "res-title")]/a\')\n'
            '        if not anchors:\n'
            '            continue\n'
            '        anchor = anchors[0]\n'
            '        title = extract_text(anchor)\n\n'
            '        url = (anchor.get("data-mdurl") or anchor.get("href") or "").strip()\n'
            '        if url.startswith("/"):\n'
            '            url = f"{base_url}{url}"'
        )
        if old_360 in src:
            s360.write_text(src.replace(old_360, new_360, 1), encoding="utf-8")
            logger.info("patched %s (single-anchor URL extraction)", s360)


def setup(force_deps: bool = False) -> Path:
    s = get_settings()
    repo: Path = s.searxng_dir
    if not (repo / "searx" / "webapp.py").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        logger.info("cloning SearXNG into %s", repo)
        _run(["git", "clone", "--depth", "1", SEARXNG_REPO, str(repo)])
    apply_windows_patch(repo)
    apply_bing_international_patch(repo)
    apply_cn_engine_patches(repo)
    py = env_python()
    if py is None or force_deps:
        logger.info("creating conda env %s (python 3.11)", ENV_NAME)
        _run([_conda_exe(), "create", "-y", "-n", ENV_NAME, "python=3.11"])
        py = env_python()
        if py is None:
            raise RuntimeError(f"could not locate python of conda env {ENV_NAME}")
        logger.info("installing SearXNG requirements")
        _run([str(py), "-m", "pip", "install", "-q", "-r", str(repo / "requirements.txt")])
    # settings
    (PROJECT_ROOT / "config" / "searxng").mkdir(parents=True, exist_ok=True)
    settings = s.searxng_settings
    if not settings.exists():
        raise RuntimeError(f"missing {settings}")
    logger.info("SearXNG ready at %s (env %s)", repo, py)
    return repo


def _settings_path() -> Path:
    s = get_settings()
    return s.searxng_settings_local if s.searxng_settings_local.exists() else s.searxng_settings


def _pid_file() -> Path:
    return get_settings().data_dir / "searxng.pid"


def _port() -> int:
    try:
        from urllib.parse import urlsplit

        return int(urlsplit(get_settings().searxng_url).port or 8888)
    except Exception:  # noqa: BLE001 - malformed URL falls back to the default port
        logger.debug("cannot parse searxng_url port; defaulting to 8888", exc_info=True)
        return 8888


def is_running() -> bool:
    try:
        r = httpx.get(get_settings().searxng_url.rstrip("/") + "/healthz", timeout=2.0)
        return r.status_code == 200
    except Exception:  # noqa: BLE001 - "not running" is a normal state
        logger.debug("searxng health check failed", exc_info=True)
        return False


def start(foreground: bool = False, wait: int = 25) -> bool:
    s = get_settings()
    if is_running():
        logger.info("SearXNG already running at %s", s.searxng_url)
        return True
    repo = s.searxng_dir
    py = env_python()
    if py is None or not (repo / "searx" / "webapp.py").exists():
        setup()
        py = env_python()
    env = dict(os.environ)
    env.update(
        {
            "SEARXNG_SETTINGS_PATH": str(_settings_path()),
            "SEARXNG_SECRET": os.environ.get("SEARXNG_SECRET") or secrets.token_urlsafe(32),
            "SEARXNG_PORT": str(_port()),
            "SEARXNG_BIND_ADDRESS": "127.0.0.1",
            "PYTHONPATH": str(repo),
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    cmd = [str(py), "-m", "searx.webapp"]
    log_dir = s.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.info("starting SearXNG: %s", " ".join(cmd))
    if foreground:
        _run(cmd, cwd=str(repo), env=env)
        return True
    with (log_dir / "searxng.log").open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(repo), env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    _pid_file().write_text(str(proc.pid))
    t0 = time.time()
    while time.time() - t0 < wait:
        if is_running():
            logger.info("SearXNG up at %s (%.1fs)", s.searxng_url, time.time() - t0)
            return True
        time.sleep(0.5)
    logger.warning("SearXNG did not answer within %ss (see %s)", wait, log_dir / "searxng.log")
    return False


def stop() -> bool:
    stopped = False
    pf = _pid_file()
    pids: set[int] = set()
    if pf.exists():
        try:
            pids.add(int(pf.read_text().strip()))
        except (OSError, ValueError):  # noqa: BLE001 - corrupt pid file is not fatal
            logger.warning("cannot read searxng pid file %s", pf, exc_info=True)
        pf.unlink(missing_ok=True)
    # also kill any process whose command line mentions searx.webapp
    if os.name == "nt":
        try:
            out = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*searx.webapp*' } | Select-Object -ExpandProperty ProcessId",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            for line in out.stdout.split():
                if line.strip().isdigit():
                    pids.add(int(line.strip()))
        except Exception:  # noqa: BLE001 - process enumeration is best-effort
            logger.debug("enumerating searx.webapp processes via PowerShell failed", exc_info=True)
        for pid in pids:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=10)
                stopped = True
            except Exception:  # noqa: BLE001 - already-exited processes are fine
                logger.debug("taskkill failed for pid %s", pid, exc_info=True)
    else:
        for pid in pids:
            try:
                os.kill(pid, 15)
                stopped = True
            except Exception:  # noqa: BLE001 - already-exited processes are fine
                logger.debug("SIGTERM failed for pid %s", pid, exc_info=True)
    if stopped:
        logger.info("SearXNG stopped")
    return stopped


def status() -> dict:
    s = get_settings()
    out = {"url": s.searxng_url, "running": is_running(), "repo": str(s.searxng_dir), "repo_present": s.searxng_dir.exists(), "env_python": str(env_python()) if env_python() else None, "settings": str(_settings_path())}
    if out["running"]:
        try:
            r = httpx.get(s.searxng_url.rstrip("/") + "/config", timeout=5.0)
            cfg = r.json()
            out["enabled_engines"] = [e["name"] for e in cfg.get("engines", []) if e.get("enabled")]
        except Exception as e:  # noqa: BLE001 - status endpoint reports the failure
            logger.warning("cannot read searxng /config", exc_info=True)
            out["error"] = str(e)[:100]
    return out
