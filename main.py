"""准备好优化集缓存和基线后，批量运行 GA 和贝叶斯优化。"""
from pathlib import Path
from argparse import ArgumentParser
import subprocess
import sys
import os

ROOT = Path(__file__).resolve().parent


def cli(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-m", "roadopt.cli", *args],
                   cwd=ROOT, env=env, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["ga", "bayesian", "both", "report"],
                        nargs="?", default="both")
    parser.add_argument("--rerun", action="store_true", help="重新运行并覆盖所选算法已有记录")
    args = parser.parse_args()
    if args.method == "report":
        cli("report")
        return

    import yaml
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    results = ROOT / config["results_dir"]
    if (results / "locked_params.json").exists():
        parser.error("参数已锁定，请勿继续搜索。")
    methods = ["ga", "bayesian"] if args.method == "both" else [args.method]
    jobs = [(method, seed) for method in methods for seed in config["search"]["seeds"]]
    for method, seed in jobs:
        path = results / method / str(seed)
        if path.exists() and not args.rerun:
            parser.error(f"已有记录 {path}。请备份后再用 --rerun 重跑。")
    for method, seed in jobs:
        cli("search", "--algorithm", method, "--seed", str(seed))
    cli("report")


if __name__ == "__main__":
    main()
