"""Convert pytest JUnit outcomes into a per-case CSV and per-suite summary."""

import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


def write_report(xml_path, csv_path, summary_path):
    cases = list(ET.parse(xml_path).iter("testcase"))
    if not cases:
        raise ValueError(f"{xml_path} contains no executed test cases")

    counts = defaultdict(Counter)
    outcomes = ("passed", "failure", "error", "skipped")
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["suite", "case", "outcome", "seconds"])
        for case in cases:
            suite = case.get("classname", "")
            outcome = next((tag for tag in ("error", "failure", "skipped")
                            if case.find(tag) is not None), "passed")
            counts[suite][outcome] += 1
            writer.writerow([suite, case.get("name"), outcome, case.get("time")])
    with summary_path.open("a", encoding="utf-8") as summary:
        print("### Executed pytest cases\n", file=summary)
        print("| Suite | Passed | Failed | Error | Skipped |", file=summary)
        print("| --- | ---: | ---: | ---: | ---: |", file=summary)
        for suite, totals in sorted(counts.items()):
            values = " | ".join(str(totals[key]) for key in outcomes)
            print(f"| {suite} | {values} |", file=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("xml", "csv", "summary"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_report(args.xml, args.csv, args.summary)
