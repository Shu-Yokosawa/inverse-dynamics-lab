"""Write a synthetic calibration example with paired, analytic reference values."""

import csv
import io
import json
from hashlib import sha256
from uuid import uuid4

import calibration_check as check
import experiment_loop as loop
from log_intake_study import example, write_example
from trial_record import digest


def fixture():
    meta, rows, known = example()
    meta["session_id"] = "synthetic-check"
    # A separate synthetic recording identifies the source of the fixed coefficients.
    previous = io.StringIO(newline="")
    writer = csv.writer(previous)
    writer.writerow(rows[0])
    for row in rows[1:]:
        writer.writerow([str(int(row[0]) - 10**9), str(int(row[1]) - 10**9),
                         *rows[1][2:16], *(["0"] * 14), *rows[1][30:]])
    start = int(known["time_ns"][0])
    record = {
        "schema": check.SCHEMA, **{k: meta[k] for k in check.MATCH},
        "calibration_session_id": "synthetic-calibration",
        "calibration_samples_sha256": sha256(previous.getvalue().encode()).hexdigest(),
        "valid_ns": [start, start + 10**9],
        "clock_id": meta["clock"]["id"], "reference_clock_id": "synthetic-reference",
        "clock_correction": {"anchor_ns": start, "offset_ns": 50001, "drift_ppb": 1500},
    }
    refs = {
        "kind": "synthetic", "session_id": meta["session_id"],
        "reference_id": "synthetic-analytic", "clock_id": record["reference_clock_id"],
        "points": [
            {"time_ns": int(t), "reference_ns": int(t) + 50001 + 3 * i,
             "q_rad": dict(zip(check.NAMES, known["q"][i].tolist(), strict=True)),
             "tau_Nm": dict(zip(check.NAMES, known["tau"][i].tolist(), strict=True))}
            for i, t in enumerate(known["time_ns"])
        ],
    }
    return meta, rows, record, refs


def write_fixture(folder, meta, rows, record, refs):
    if meta["kind"] != "synthetic":
        raise ValueError("synthetic_only")
    session, evidence = folder / "session", folder / "evidence"
    write_example(session, meta, rows)
    evidence.mkdir(mode=0o700)
    path = evidence / "calibration.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    refs = dict(refs, input_sha256={p.name: digest(p) for p in session.iterdir()},
                calibration_sha256=digest(path))
    (evidence / "references.json").write_text(json.dumps(refs, indent=2) + "\n")
    return session, evidence


if __name__ == "__main__":
    root = loop.ROOT / "runs"
    if root.is_symlink():
        raise ValueError("invalid_output_root")
    folder = root / ("calibration-example-" + uuid4().hex)
    folder.mkdir(mode=0o700, parents=True)
    write_fixture(folder, *fixture())
    print(folder)
