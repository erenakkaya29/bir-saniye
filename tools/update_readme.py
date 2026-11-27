"""Replace the historical table with results from a completed, frozen experiment."""
import argparse
import json
from pathlib import Path


def update(results, readme):
    data = json.loads(results.read_text(encoding="utf-8"))
    if data["mode"] != "benchmark" or len(data["metrics"]) != 4:
        raise ValueError("Expected the four policies exported by the benchmark notebook.")
    names = {"Small": "Small only", "Medium": "Medium only", "Eşik": "Frozen threshold",
             "Rastgele": "Random, equal budget"}
    rows = [f"**Held-out result.** {data['nHoldout']} Turkish FLEURS validation recordings, "
            f"{data['gpu']}, threshold {data['threshold']:.4f}.", "",
            "| Policy | WER | CER | Decode time | Medium calls |",
            "|---|---:|---:|---:|---:|"]
    for metric in data["metrics"]:
        rows.append(f"| {names[metric['policy']]} | {metric['wer']:.2%} | {metric['cer']:.2%} "
                    f"| {metric['seconds']:.2f} s | {metric['mediumCalls']} |")
    start, end = "<!-- FINDINGS:START -->", "<!-- FINDINGS:END -->"
    source = readme.read_text(encoding="utf-8")
    before, _, rest = source.partition(start)
    if end not in rest:
        raise ValueError("README findings markers missing.")
    readme.write_text(before + start + "\n" + "\n".join(rows) + "\n" + end + rest.split(end, 1)[1],
                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--readme", type=Path, default=Path(__file__).resolve().parents[1] / "README.md")
    args = parser.parse_args()
    update(args.results, args.readme)
