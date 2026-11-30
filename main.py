"""Classify an irregular vibration series and locate its baseline change."""

import bisect
import json
import math
import os
import statistics


def med(xs):
    return statistics.median(xs)


def classify(times, values):
    count = len(times)
    logs = sorted(math.log(x) for x in values)

    # The sensor's inactive floor sits far below its active readings.
    # Split the value distribution at its widest multiplicative gap.
    gap, split = 0.0, -1
    for i in range(count - 1):
        width = logs[i + 1] - logs[i]
        if width > gap:
            gap, split = width, i
    edge = math.exp((logs[split] + logs[split + 1]) / 2) if gap >= 0.35 and split >= 0 else 0.0

    signal = [(t, x) for t, x in zip(times, values) if x >= edge]
    active = [t for t, x in signal]

    # A lone low reading surrounded by active ones is a glitch, not inactivity.
    ranked = sorted(active)
    for t, x in zip(times, values):
        if x >= edge:
            continue
        left = bisect.bisect_right(ranked, t) - 1
        right = bisect.bisect_left(ranked, t)
        if left >= 0 and right < len(ranked) and t - ranked[left] <= 3 and ranked[right] - t <= 3:
            active.append(t)
    active.sort()

    if len(active) < 15 or active[-1] - active[0] < 14:
        return {"label": "insufficient_data", "onset_time": None}

    st = [p[0] for p in signal]
    sy = [math.log(p[1]) for p in signal]
    n = len(sy)
    head = sy[:min(12, max(6, n // 4))]
    base = med(head)
    mad = med([abs(y - base) for y in head])
    step = max(0.15, 1.6 * mad)

    smooth = [med(sy[max(0, i - 2):i + 3]) for i in range(n)]

    # A short elevated tail with no earlier change is an insufficient-data case.
    trailing = 0
    while trailing < n and smooth[n - 1 - trailing] > base + 0.25:
        trailing += 1
    if 2 <= trailing <= 5 and n - trailing >= 8:
        first = n - trailing
        earlier_peak = max(smooth[:first], default=base)
        if earlier_peak < smooth[first] - 0.1:
            midpoint = (st[first - 1] + st[first]) / 2
            if st[-1] - midpoint < 7:
                return {"label": "insufficient_data", "onset_time": None}

    # Group the sustained elevations; ignore brief blips.
    groups = []
    i = 0
    while i < n:
        if smooth[i] > base + step:
            j = i
            while j + 1 < n and smooth[j + 1] > base + step:
                j += 1
            groups.append((i, j))
            i = j + 1
        else:
            i += 1
    groups = [g for g in groups if g[1] - g[0] >= 2 or st[g[1]] - st[g[0]] >= 3]
    if not groups:
        return {"label": "no_change", "onset_time": None}

    # The dominant run is the one that carries the most elevation over time.
    def weight(g):
        peak = max(sy[g[0]:g[1] + 1])
        span = max(1.0, st[g[1]] - st[g[0]])
        return (peak - base) * math.sqrt(span)

    first, last = max(groups, key=weight)
    peak = max(sy[first:last + 1])
    tail = med(sy[max(0, n - 6):])
    crest = max(smooth[first:last + 1])
    settle = med(smooth[max(0, n - 6):])

    if crest - settle > 0.2 and settle - base < (crest - base) * 0.6:
        label = "spike_recovery"
    elif last < n - 4 and tail < base + step:
        label = "spike_recovery"
    else:
        post = sy[first:]
        span = max(1.0, st[-1] - st[first])
        window = max(6, len(post) // 4)
        slope = (med(post[-window:]) - med(post[:window])) / span
        label = "sustained_rise" if slope > 0.01 else "step_stable"

    if label == "sustained_rise":
        # A rising baseline starts when it clears the early noise for good.
        cut = next((k for k in range(first, max(first + 1, n - 8))
                    if smooth[k] > base + 0.25 and min(smooth[k:k + 5]) > base + 0.2
                    and (k + 8 >= n or smooth[k + 8] > base + 0.4)), first)
        return {"label": label, "onset_time": st[cut]}

    # A change begins where the local level departs most sharply from its past.
    width = max(5, min(10, n // 8))
    cuts = range(width, n - width + 1)
    cut = max(cuts, key=lambda k: med(sy[k:k + width]) - med(sy[k - width:k]))
    return {"label": label, "onset_time": st[cut]}


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(indir, name), encoding="utf-8") as handle:
            case = json.loads(handle.readline())
        answer = classify(case["timestamps"], case["values"])
        stem = os.path.basename(name)[:-3]
        with open(os.path.join(outdir, stem + ".out"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
