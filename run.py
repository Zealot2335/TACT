from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent / "reproduction"
subprocess.run([sys.executable, "verify.py"], cwd=root, check=True)
