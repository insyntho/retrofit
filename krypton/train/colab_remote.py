"""Runs ON the Colab VM (sent there by scripts/colab_train.sh via `colab exec -f`). Don't run it locally.

Unpacks the code that colab_train.sh uploaded, installs scipy, trains, and leaves the checkpoint in /content/out.
Edit the numbers below to change the run size.
"""

import os
import subprocess
import sys

N_KEEPER = 20_000
N_BUILDER = 400_000
EPOCHS = 15
WIDTH = 192

os.chdir("/content")
subprocess.run(["rm", "-rf", "/content/krypton_src"], check=True)
os.makedirs("/content/krypton_src", exist_ok=True)
subprocess.run(["tar", "xzf", "/content/krypton_src.tgz", "-C", "/content/krypton_src"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scipy>=1.14", "numpy>=2.0"], check=True)
os.makedirs("/content/out", exist_ok=True)
cmd = [sys.executable, "-m", "krypton.train.train", "--n-keeper", str(N_KEEPER), "--n-builder", str(N_BUILDER),
       "--epochs", str(EPOCHS), "--width", str(WIDTH), "--workers", str(os.cpu_count() or 4),
       "--out", "/content/out/krypton_two_level.pt"]
print("running:", " ".join(cmd), flush=True)
env = dict(os.environ, PYTHONPATH="/content/krypton_src")
# Stream the trainer's output line by line (the Colab CLI only sees what THIS process prints) and print a
# heartbeat while data generation is quiet, so the CLI never thinks the kernel went silent.
import threading
import time

p = subprocess.Popen(cmd, cwd="/content/krypton_src", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, bufsize=1)
t_start = time.time()


def heartbeat():
    while p.poll() is None:
        time.sleep(20)
        print(f"  ... still running ({(time.time() - t_start) / 60:.0f} min)", flush=True)


threading.Thread(target=heartbeat, daemon=True).start()
for line in p.stdout:
    print(line, end="", flush=True)
print("exit code", p.wait(), flush=True)
