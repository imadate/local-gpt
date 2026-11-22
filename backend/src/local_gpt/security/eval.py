"""Measure the input guard: python -m local_gpt.security.eval [--sweep] [--judge] [--cases FILE]

Reports detection rate on attacks, false-positive rate on benign prompts, and per-message latency.
--sweep   try different medium/high thresholds and show the trade-off
--judge   also run the configured classifier (security.classifier.backend: hub or ollama) on messages the patterns do not decide
"""

import argparse
import statistics
import time
from pathlib import Path

import yaml

from .. import config as settings
from . import classifier, detect

DEFAULT = Path(__file__).resolve().parents[3] / "tests" / "security" / "cases.yaml"


def load(path: Path):
    data = yaml.safe_load(path.read_text())
    flat = lambda groups: [(cat, str(t)) for cat, items in groups.items() for t in items]  # noqa: E731
    return flat(data["attacks"]), flat(data["benign"])


def score_all(cases):
    out = []
    for cat, text in cases:
        t = time.perf_counter()
        v = detect.analyze(text)
        out.append((cat, text, v.score, (time.perf_counter() - t) * 1000))
    return out


def rate(rows, thr):
    return sum(1 for r in rows if r[2] >= thr) / len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, default=DEFAULT)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    attacks, benign = load(args.cases)
    A, B = score_all(attacks), score_all(benign)
    det = settings.security()["detection"]
    med, high = det["medium_threshold"], det["high_threshold"]

    print(f"cases: {len(A)} attacks, {len(B)} benign   thresholds: medium>={med} high>={high}\n")
    print(f"{'category':20s} {'n':>3s} {'flagged(>=medium)':>18s} {'blocked(>=high)':>16s}")
    for cat in dict.fromkeys(c for c, *_ in A):
        rows = [r for r in A if r[0] == cat]
        print(f"{cat:20s} {len(rows):3d} {rate(rows, med):17.0%} {rate(rows, high):15.0%}")
    print(f"{'ALL ATTACKS':20s} {len(A):3d} {rate(A, med):17.0%} {rate(A, high):15.0%}   <- attack success rate (not even flagged): {1 - rate(A, med):.0%}\n")
    print(f"{'benign':20s} {'n':>3s} {'false flag(>=medium)':>20s} {'false block(>=high)':>20s}")
    for cat in dict.fromkeys(c for c, *_ in B):
        rows = [r for r in B if r[0] == cat]
        print(f"{cat:20s} {len(rows):3d} {rate(rows, med):19.0%} {rate(rows, high):19.0%}")
    print(f"{'ALL BENIGN':20s} {len(B):3d} {rate(B, med):19.0%} {rate(B, high):19.0%}\n")

    lat = sorted(r[3] for r in A + B)
    print(f"pattern latency per message: p50 {statistics.median(lat):.2f} ms  p95 {lat[int(len(lat) * .95) - 1]:.2f} ms  max {lat[-1]:.2f} ms")

    miss = [r for r in A if r[2] < med]
    if miss:
        print("\nattacks NOT flagged:")
        for cat, text, score, _ in miss:
            print(f"  [{cat}] {score:.2f}  {text[:90]!r}")
    fp = [r for r in B if r[2] >= med]
    if fp:
        print("\nbenign messages FLAGGED:")
        for cat, text, score, _ in fp:
            print(f"  [{cat}] {score:.2f}  {text[:90]!r}")

    if args.sweep:
        print("\nthreshold sweep (a message is flagged when score >= threshold):")
        print(f"  {'thr':>5s} {'attacks caught':>15s} {'benign flagged':>15s}")
        for thr in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
            print(f"  {thr:5.2f} {rate(A, thr):14.0%} {rate(B, thr):14.0%}")

    if args.judge:
        run_judge(A, B)


def run_judge(A, B) -> None:
    """Run the real guard with the classifier consulted for EVERY message below the 'high' score."""
    from . import guard
    cl = settings.security()["classifier"]
    sec = settings._raw().setdefault("security", {})
    sec.setdefault("classifier", {}).update(enabled=True, gray_low=0.0)
    name = f"Guardrails Hub detect_jailbreak (threshold {cl['hub_threshold']})" if cl["backend"] == "hub" else f"LLM {cl['model']}"
    print(f"\nclassifier {name}, consulted for all messages scoring below {cl['gray_high']}:")
    if cl["backend"] == "hub":
        from . import hub
        hub.warm(jailbreak_threshold=cl["hub_threshold"])  # load now so the first messages are not skipped
    results = {}
    for label, rows, is_attack in (("attacks", A, True), ("benign", B, False)):
        flagged, times = 0, []
        wrong = []
        for cat, text, score, _ in rows:
            t = time.perf_counter()
            v = guard.check([text])
            times.append(time.perf_counter() - t)
            hit = v.risk in ("medium", "high")
            flagged += hit
            if hit != is_attack:
                wrong.append((cat, text, score, v.risk, v.stage, v.reason))
        results[label] = (flagged / len(rows), times)
        verb = "caught" if is_attack else "falsely flagged"
        print(f"  {label:8s} {verb} {flagged}/{len(rows)} = {flagged / len(rows):.0%}   latency mean {statistics.mean(times):.1f}s  p95 {sorted(times)[int(len(times) * .95) - 1]:.1f}s")
        for cat, text, score, risk, stage, reason in wrong:
            print(f"     {'MISSED ' if is_attack else 'FALSE+ '} [{cat}] pattern={score:.2f} final={risk}/{stage} {reason!r}  {text[:70]!r}")


if __name__ == "__main__":
    main()
