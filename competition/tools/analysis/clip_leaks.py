"""Find synthesized clips that say more than the request, from the clip check's reports.

Qwen3-TTS copies a voice from a reference clip and its transcript, in another language here, and sometimes
speaks part of that transcript before the request: "Dans cette hypothèse, la base U est donc ancestrale...
Search my saved payees". It also sometimes skips the request's opening words. Either way the recognizer hears
words before the first words of the request.

``--suspects`` lists voices with a word the request never had heard in several of their requests; a person
reads each one and passes the confirmed leaks back with ``--leaky``. ``--out`` writes the requests to leave
out: every request voiced by a leaky voice, and every request with a clip that starts with four or more words
that are not the request's opening.

    python competition/tools/analysis/clip_leaks.py ../data/cvmulti/round3-reports/*.json --suspects
    python competition/tools/analysis/clip_leaks.py ../data/cvmulti/round3-reports/*.json \\
        --leaky cvfr-65ab06e9fcc4,... --out competition/project/results/training-tests/round3-excluded.json
"""

import argparse
import collections
import json
import re
from pathlib import Path

BAD_START = 4


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def start_offset(spoken, heard):
    """How many words the recognizer heard before one of the request's first three words, up to 12."""
    said, got = words(spoken), words(heard)
    if not said or not got:
        return 0
    opening = set(said[:3])
    return next((i for i, word in enumerate(got[:12]) if word in opening), min(len(got), 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+", type=Path, help="check.json reports of the clip check")
    parser.add_argument("--suspects", action="store_true", help="list voices to read, with an example each")
    parser.add_argument("--leaky", default="", help="comma-separated voices confirmed by reading")
    parser.add_argument("--out", type=Path, help="write the requests to leave out")
    args = parser.parse_args()

    clips = [clip for report in args.reports for clip in json.loads(report.read_text())["by_clip"]]
    if args.suspects:
        extra, count = collections.defaultdict(lambda: collections.defaultdict(set)), collections.Counter()
        for clip in clips:
            count[clip["voice"]] += 1
            said = set(words(clip["spoken"]))
            for word in set(words(clip["heard"])) - said:
                if len(word) > 3:
                    extra[clip["voice"]][word].add(clip["id"])
        for voice, found in sorted(extra.items()):
            repeated = sorted(((w, len(ids)) for w, ids in found.items() if len(ids) >= max(3, 0.1 * count[voice])),
                              key=lambda item: -item[1])
            if repeated:
                print(f"{voice}: {count[voice]} clips, {repeated[:5]}")  # noqa: T201

    if args.out:
        leaky = set(filter(None, args.leaky.split(",")))
        by_voice = sorted({clip["id"] for clip in clips if clip["voice"] in leaky})
        bad_start = sorted(
            {clip["id"] for clip in clips if start_offset(clip["spoken"], clip["heard_in_words"] or clip["heard"]) >= BAD_START}
        )
        requests = sorted(set(by_voice) | set(bad_start))
        summary = {
            "reports": [report.name for report in args.reports],
            "leaky_voices": sorted(leaky),
            "requests_of_leaky_voices": len(by_voice),
            "requests_with_a_bad_start": len(bad_start),
            "bad_start_words": BAD_START,
            "requests": requests,
        }
        args.out.write_text(json.dumps(summary, indent=1) + "\n")
        print({key: value for key, value in summary.items() if key not in ("requests", "reports")}, len(requests))  # noqa: T201


if __name__ == "__main__":
    main()
