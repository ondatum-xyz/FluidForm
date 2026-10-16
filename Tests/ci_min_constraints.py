"""Print pip constraints pinning each install_requires entry in setup.cfg to
its lower bound, so CI tests the minimum versions we claim to support."""
import configparser
import re
from pathlib import Path

cfg = configparser.ConfigParser()
cfg.read(Path(__file__).resolve().parents[1] / "setup.cfg")
for line in cfg["options"]["install_requires"].splitlines():
    line = line.split("#")[0].strip()
    m = re.match(r"([A-Za-z0-9_.-]+)\s*>=\s*([0-9][^,\s]*)", line)
    if m:
        print(f"{m.group(1)}=={m.group(2)}")
