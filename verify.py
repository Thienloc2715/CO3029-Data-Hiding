"""Reproduce the submitted F318 CSV from the included F337 prediction."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "submissions" / "F_final_4family_huber_k337.csv"
EXPECTED = ROOT / "submissions" / "F318_final_huber_cliff_k318.csv"
GENERATED = ROOT / "generated" / "F318_final_huber_cliff_k318.csv"
K_SELECT = 318
SOURCE_SHA256 = "0314558730e28ed80170250de6388de713fe26f6ed79513c4279b7d24eb316ed"
FINAL_SHA256 = "0e4ecccdd5a5a3aceaff19861ae3f1e5e191a2510f5aace43e216762052efa0c"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    assert digest(source_bytes) == SOURCE_SHA256, "F337 source hash does not match"
    with SOURCE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 596
    assert len({row["id"] for row in rows}) == 596
    positive_source = [row for row in rows if float(row["priority"]) > 0]
    assert len(positive_source) == 337
    ranked = sorted(positive_source, key=lambda row: (-float(row["priority"]), row["id"]))
    keep = {row["id"] for row in ranked[:K_SELECT]}

    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["id", "priority"])
    for row in rows:
        writer.writerow([row["id"], row["priority"] if row["id"] in keep else "0.0"])
    rebuilt = stream.getvalue().encode("utf-8")

    GENERATED.parent.mkdir(exist_ok=True)
    GENERATED.write_bytes(rebuilt)
    expected = EXPECTED.read_bytes()
    assert rebuilt == expected, "Generated CSV differs byte-for-byte from submitted CSV"
    assert digest(rebuilt) == FINAL_SHA256

    priorities = [float(row.split(",")[1]) for row in rebuilt.decode().splitlines()[1:]]
    positive = [value for value in priorities if value > 0]
    assert len(positive) == 318 and len(set(positive)) == 318
    assert len(priorities) - len(positive) == 278
    print("PASS: reproduced F318 byte-for-byte")
    print("rows=596 positive=318 zero=278")
    print(f"sha256={FINAL_SHA256}")
    print(f"generated={GENERATED}")
    print("Kaggle score 0.68066 is recorded externally; hidden labels are not available locally.")


if __name__ == "__main__":
    main()
