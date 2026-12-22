import ctypes
import os
import sys
from pathlib import Path

from sar.gui import run


def resource_path(relative_path: str) -> Path:
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return Path(base_path) / relative_path


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mycompany.systemaudiorecorder.1.0")
    run(resource_path("icon.ico"))
