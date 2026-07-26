"""按阶段运行离线数据处理、训练和结果生成流程。"""

import argparse
import subprocess
import sys
from pathlib import Path


SOURCE_DIR = Path(__file__).resolve().parent
PIPELINES = {
    "prepare": [
        "preprocess_satellite.py",
        "preprocess_station.py",
        "align_data.py",
        "merge_aligned_csv.py",
        "select_model_columns.py",
    ],
    "train": ["train_models.py"],
    "publish": ["predict.py", "generate_visualizations.py"],
}


def parse_args():
    parser = argparse.ArgumentParser(description="运行 AirPollution-DA 后端离线流程")
    parser.add_argument(
        "stage",
        choices=["prepare", "train", "publish", "all"],
        help="prepare=生成模型输入，train=训练模型，publish=预测并生成前端结果",
    )
    parser.add_argument("--dry-run", action="store_true", help="只显示将要执行的脚本")
    return parser.parse_args()


def scripts_for(stage):
    if stage == "all":
        return PIPELINES["prepare"] + PIPELINES["train"] + PIPELINES["publish"]
    return PIPELINES[stage]


def main():
    args = parse_args()
    scripts = scripts_for(args.stage)
    for index, script_name in enumerate(scripts, start=1):
        command = [sys.executable, str(SOURCE_DIR / script_name)]
        print(f"[{index}/{len(scripts)}] {' '.join(command)}", flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    print(f"阶段 {args.stage} 已完成。")


if __name__ == "__main__":
    main()
