"""Primitive-boundary and seeded uniform full-timeline sampling."""

import hashlib
import random

POLICY = {
    "seed": 20260910,
    "uniform_stride": 8,
    "horizon": 32,
    "minimum_valid_length": 8,
    "streams": ["coverage_boundary", "random_stride"],
}


def windows(record):
    """Deduplicate (card,t), retaining every selection reason outside model inputs."""
    result = []
    for i, card in enumerate(record["cards"]):
        a, b = card["interval"]
        last = b - POLICY["minimum_valid_length"]
        if card.get("kind") == "observation" or last < a:
            continue
        seed = int(
            hashlib.sha256(f"{POLICY['seed']}:{record['id']}:{i}".encode()).hexdigest()[
                :16
            ],
            16,
        )
        rng = random.Random(seed)
        selected = {}

        def add(t, reason):
            if a <= t <= last:
                selected.setdefault(t, []).append(reason)

        add(a, {"stream": "coverage_boundary", "event": "primitive_start_forward_32"})
        add(
            max(a, b - POLICY["horizon"]),
            {"stream": "coverage_boundary", "event": "primitive_end_backward_32"},
        )
        offset = rng.randrange(POLICY["uniform_stride"])
        t = a + offset
        prior = None
        while t <= last:
            add(
                t,
                {
                    "stream": "random_stride",
                    "seed": seed,
                    "previous_frame": prior,
                    "start_offset": offset,
                    "stride": POLICY["uniform_stride"],
                },
            )
            prior = t
            t += POLICY["uniform_stride"]
        for t, reasons in sorted(selected.items()):
            valid = min(POLICY["horizon"], b - t)
            kinds = {x["stream"] for x in reasons}
            primary = next(k for k in POLICY["streams"] if k in kinds)
            result.append(
                {
                    "card": i,
                    "frame_index": t,
                    "target_start": t + 1,
                    "target_end": t + valid,
                    "valid_length": valid,
                    "action_mask": [1] * valid + [0] * (32 - valid),
                    "sampling_bucket": primary,
                    "sampling_memberships": reasons,
                }
            )
    return result
