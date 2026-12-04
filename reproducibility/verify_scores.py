from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_report(task):
    return json.loads((ROOT / f"{task}-report.json").read_text(encoding="utf-8"))


def main():
    for task in ("basic", "alphabet"):
        report = read_report(task)
        rows = report["predictions"]
        counts = Counter("拒识" if row["prediction"] in (None, "", "拒识")
                         else "正确" if row["prediction"] == row["truth"] else "错误"
                         for row in rows)
        assert len({row["trial_id"] for row in rows}) == len(rows)
        if task == "basic":
            digest = hashlib.sha256((ROOT / report["weight_file"]).read_bytes()).hexdigest()
            assert digest == report["weights_sha256"], "模型权重校验失败"
        print(f"{task} 候选 {report['candidate_index']}："
              f"{counts['正确']} 对，{counts['错误']} 错，{counts['拒识']} 拒识，"
              f"准确率 {counts['正确'] / len(rows):.1%}")


if __name__ == "__main__":
    main()
