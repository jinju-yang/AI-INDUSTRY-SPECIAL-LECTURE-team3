"""Run from repository root; requires out/klue_model and dependencies."""
import argparse
import os
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=["oracle", "weighted", "focal", "pairs", "multiseed"])
a = parser.parse_args()

def run(script, **params):
    env = dict(os.environ, EPOCHS="5", LR="2e-5")
    env.update({k: str(v) for k, v in params.items()})
    subprocess.run([sys.executable, "-u", script], env=env, check=True)

if a.stage == "oracle":
    run("cv_oracle.py")
elif a.stage == "weighted":
    for alpha in [0, .25, .5, .75, 1]:
        run("cv_weighted.py", ALPHA=alpha)
elif a.stage == "focal":
    for alpha, gamma in [(0,1),(0,2),(.5,1),(.5,2),(.5,3),(.75,2)]:
        run("cv_focal.py", ALPHA=alpha, GAMMA=gamma)
elif a.stage == "pairs":
    for mode in ["top1", "top3", "top2", "gold_first"]:
        run("cv_pairs.py", PAIR_MODE=mode)
else:
    for seed in [42,123,777,2026,3407]:
        run("ms_cv_domain.py", SEED=seed)
        run("ms_cv_weighted.py", SEED=seed, ALPHA=.5)
        run("ms_cv_focal.py", SEED=seed, ALPHA=0, GAMMA=1)
        run("ms_cv_focal.py", SEED=seed, ALPHA=.5, GAMMA=2)
