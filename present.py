"""单独生成课堂展示图，无需重跑搜索或更新原有报告。"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from roadopt.io import load_config
from roadopt.presentation import build_presentation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="读取 2000 张版本已有结果")
    parser.add_argument("--charts-only", action="store_true", help="跳过开发集图片回放")
    args = parser.parse_args()
    config = "experiment_2000.yaml" if args.large else "experiment.yaml"
    build_presentation(load_config(ROOT / "configs" / config), cases=not args.charts_only)
