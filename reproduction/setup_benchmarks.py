from __future__ import annotations
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / 'external'
SOURCES = (('agentdojo', 'https://github.com/ethz-spylab/agentdojo.git', '089ed468cf3ed0322acc66b0211f26d9d90dbf60'), ('AgentDyn', 'https://github.com/SaFo-Lab/AgentDyn.git', '5353cf7615b135cace8d07c8f12dac53a16b6db3'))

def main() -> None:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    for name, url, revision in SOURCES:
        destination = EXTERNAL / name
        if not destination.exists():
            subprocess.run(['git', 'clone', url, str(destination)], check=True)
        subprocess.run(['git', '-C', str(destination), 'checkout', revision], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-e', str(EXTERNAL / 'AgentDyn')], check=True)
if __name__ == '__main__':
    main()
