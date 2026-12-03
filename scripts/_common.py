"""Спільне для скриптів: корінь проєкту, лог у файл, захист від сну Windows."""
import atexit
import ctypes
import datetime
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class _Tee:
    """Пише одночасно в консоль і в лог-файл."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()

    def isatty(self):
        return self.streams[0].isatty()

    def __getattr__(self, name):
        return getattr(self.streams[0], name)


def _keep_awake():
    """Не дає Windows заснути через бездіяльність, поки процес працює.
    Закриття кришки або ручний сон це не блокує."""
    if sys.platform != "win32":
        return
    es_continuous, es_system_required = 0x80000000, 0x00000001
    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    atexit.register(lambda: kernel32.SetThreadExecutionState(es_continuous))
    print("Windows не засне через бездіяльність, поки скрипт працює (екран може вимкнутись).")


def setup(name, keep_awake=True):
    """Переходить у корінь проєкту, дублює вивід у logs/<name>_<час>.log."""
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for st in (sys.stdout, sys.stderr):
        st.reconfigure(errors="replace")    # символи, яких немає в кодуванні консолі, не валять скрипт
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"
    log = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    print(f"Лог: {log_path}")
    if keep_awake:
        _keep_awake()
    return log_path


def elapsed(t0):
    s = int(datetime.datetime.now().timestamp() - t0)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
