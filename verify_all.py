"""Verify all three selected Kaggle CSV files; no third-party libraries required."""
from pathlib import Path
import argparse, csv, hashlib, json, math

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "submissions" / "manifest.json"

def check(cond, msg):
    if not cond:
        raise ValueError(msg)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_ids(p):
    with p.open(encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        check(rd.fieldnames == ["id", "priority"], f"{p.name}: invalid header")
        rows = list(rd)
    ids = [int(r["id"]) for r in rows]
    priority = [float(r["priority"]) for r in rows]
    check(len(ids)==596 and len(set(ids))==596, f"{p.name}: invalid ID count")
    check(all(math.isfinite(v) and v>=0 for v in priority), f"{p.name}: invalid priority")
    return set(ids), priority

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="optional directory containing original train.csv, Test.csv and Submission.csv")
    args=parser.parse_args()
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.data_dir:
        for line in (ROOT/"audit"/"source_sha256.txt").read_text().splitlines():
            expected,name=line.split(maxsplit=1)
            check(digest(args.data_dir/name)==expected, f"{name}: checksum differs from archived official copy")
            print(f"PASS source SHA256 {name}")
        ids,_=read_ids(args.data_dir/"Submission.csv")
        print("Using official Submission.csv ID set")
    else:
        ids,_=read_ids(ROOT/"submissions"/"ketthucroinhe.csv")
        print("Using archived F318 ID set; pass --data-dir to verify against original sample")
    for item in manifest["submissions"]:
        p=ROOT/item["path"]
        actual,pri=read_ids(p)
        check(actual==ids,f"{p.name}: ID set differs")
        check(digest(p)==item["sha256"],f"{p.name}: checksum mismatch")
        check(sum(v>0 for v in pri)==item["positive"],f"{p.name}: wrong positive count")
        check(len([v for v in pri if v>0])==len({v for v in pri if v>0}),f"{p.name}: tied positive priorities")
        print(f"PASS {p.name}: {len(actual)} rows, {item['positive']} positive, SHA256={item['sha256']}")
    print("PASS all three selected submissions; leaderboard scores are not computed locally.")

if __name__=="__main__":
    main()
