"""Put the checks of several synthesizers on the same requests side by side.

    python competition/tools/analysis/voice_bakeoff.py kokoro=../data/bakeoff/kokoro/fifty,../data/bakeoff/kokoro/sample \
        qwen3=../data/bakeoff/qwen3-fifty,../data/bakeoff/qwen3-sample --out competition/project/results/voice-bakeoff

Each folder holds the ``check.json`` that ``check_clips.py`` wrote. A value that no synthesizer got through the
recognizer is most likely the recognizer's miss; a value that only one lost points at that synthesizer.
"""

import argparse
import collections
import json
from pathlib import Path


def load(folders):
    checks = [json.loads((Path(folder) / "check.json").read_text()) for folder in folders.split(",")]
    values = collections.Counter()
    for check in checks:
        for kind, counts in check["values"].items():
            values[kind, "said"] += counts["said"]
            values[kind, "heard"] += counts["heard"]
    clips = [clip for check in checks for clip in check["by_clip"]]
    said = sum(clip["characters_said"] for clip in clips)
    return {
        "clips": len(clips),
        "seconds": round(sum(clip["seconds"] for clip in clips)),
        "voices": len({clip["voice"] for clip in clips}),
        "refused_by_halo": sum(len(check["refused_by_halo"]) for check in checks),
        "longest_clip_seconds": max(clip["seconds"] for clip in clips),
        "turns_heard_exactly": sum(check["turns_heard_exactly"] for check in checks),
        "characters_changed": sum(clip["characters_changed"] for clip in clips),
        "characters_said": said,
        "values": {kind: [values[kind, "heard"], values[kind, "said"]] for kind in sorted({k for k, _ in values})},
        "values_missed": [missed for check in checks for missed in check["values_missed"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("synthesizers", nargs="+", help="name=folder[,folder...]")
    parser.add_argument("--out", required=True, help="folder for summary.json")
    args = parser.parse_args()

    summary = {name: load(folders) for name, folders in (item.split("=", 1) for item in args.synthesizers)}
    lost_by = collections.defaultdict(list)
    for name, result in summary.items():
        for missed in result["values_missed"]:
            lost_by[missed["id"], missed["argument"], missed["wanted"]].append(name)
    by_all = sum(len(names) == len(summary) for names in lost_by.values())
    for name, result in summary.items():
        result["values_lost_by_all"] = by_all
        result["values_lost_not_by_all"] = sum(name in names for names in lost_by.values()) - by_all
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    for name, result in summary.items():
        heard = sum(pair[0] for pair in result["values"].values())
        said = sum(pair[1] for pair in result["values"].values())
        print(  # noqa: T201
            f"{name}: {result['clips']} clips, {result['seconds']} s, {result['voices']} voices, "
            f"values heard {heard} of {said} ({result['values_lost_not_by_all']} lost by this one and not by all), "
            f"turns heard exactly {result['turns_heard_exactly']}, "
            f"characters changed {100 * result['characters_changed'] / result['characters_said']:.2f} per 100 said"
        )
    for (rid, argument, wanted), names in sorted(lost_by.items()):
        print(f"  {rid} {argument} {wanted}: not heard from {', '.join(names)}")  # noqa: T201


if __name__ == "__main__":
    main()
