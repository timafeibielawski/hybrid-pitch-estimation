"""Audit the Expose note-selection constraints for a fixed GuitarSet corpus.

The scoring rule is implemented by thesis_recheck.guitarset_track_data:
notes must last at least 150 ms and have at least 80% exactly-one-active-string
coverage. Because the duration rule is stricter than 100 ms, notes shorter than
100 ms are excluded from the scoring set.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import mirdata

from thesis_recheck import guitarset_track_data


def note_duration_counts(track):
    total = retained_150ms = shorter_100ms = 0
    for note_data in track.notes.values():
        if note_data is None:
            continue
        for interval in note_data.intervals:
            duration = float(interval[1] - interval[0])
            total += 1
            retained_150ms += duration >= 0.150
            shorter_100ms += duration < 0.100
    return total, retained_150ms, shorter_100ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-home", required=True)
    parser.add_argument("--track-ids", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    dataset = mirdata.initialize("guitarset", data_home=args.data_home)
    rows = []
    for track_id in args.track_ids:
        track = dataset.track(track_id)
        total, retained_150ms, shorter_100ms = note_duration_counts(track)
        _, _, ref_f0, _, eligible = guitarset_track_data(args.data_home, track_id)
        rows.append(
            {
                "track": track_id,
                "annotated_notes": total,
                "notes_at_least_150ms": retained_150ms,
                "notes_shorter_than_100ms_excluded": shorter_100ms,
                "eligible_sustained_monophonic_notes": eligible,
                "eligible_reference_frames_5ms": int(np.sum(ref_f0 > 0.0)),
                "eligible_reference_seconds": round(float(np.sum(ref_f0 > 0.0)) * 0.005, 3),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(
            f"{row['track']}: eligible={row['eligible_sustained_monophonic_notes']}, "
            f"scored={row['eligible_reference_seconds']}s, "
            f"short<100ms={row['notes_shorter_than_100ms_excluded']}"
        )


if __name__ == "__main__":
    main()
