"""Rebuild the recorded F337 and F318 from the actual team predictions."""
from pathlib import Path
import csv, hashlib, io, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from make_final_F import build_final_F

PRED = ROOT / "predictions"
SUB = ROOT / "submissions"
OUT = ROOT / "generated"
FILES = {
    "S1": "final_twostage_stack_mix_a0_25_t0_31_20261202_093312.csv",
    "S1_iso": "final_twostage_stack_iso_20261202_093312.csv",
    "B10": "bench10_HM_fwd_sel_stack_iso_ref_20261112_115557.csv",
    "S4": "bench2_HM_REF_c_u_h_nh_n_p_egthr_0_22_20261104_070423.csv",
    "v8": "submission_v8_decoupled_grand22.csv",
}

def check(condition, message):
    if not condition:
        raise ValueError(message)

def load(name):
    d = pd.read_csv(PRED / FILES[name])
    check(list(d.columns)==["id","priority"], f"{name}: wrong schema")
    check(len(d)==596 and d.id.is_unique and d.id.notna().all(), f"{name}: bad IDs")
    check(np.isfinite(d.priority).all() and (d.priority>=0).all(), f"{name}: bad priorities")
    return d

def digest(data):
    return hashlib.sha256(data).hexdigest()

def main():
    data = {k: load(k) for k in FILES}
    ids = data["S1"].id.to_numpy()
    values = {}
    for k, d in data.items():
        check(set(d.id)==set(ids), f"{k}: mismatching IDs")
        values[k] = d.set_index("id").priority.reindex(ids).to_numpy()
    f = build_final_F(values["S1"], values["S1_iso"], values["B10"], values["S4"], values["v8"], ids)
    check(np.count_nonzero(f)==337, "F337: wrong positive count")
    f337 = pd.DataFrame({"id":ids, "priority":np.round(f,6)}).to_csv(index=False,lineterminator="\n").encode()
    rows = list(csv.DictReader(io.StringIO(f337.decode())))
    pos = sorted((r for r in rows if float(r["priority"])>0), key=lambda r:(-float(r["priority"]),r["id"]))
    keep = {r["id"] for r in pos[:318]}
    buf = io.StringIO(newline="")
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["id","priority"])
    writer.writerows((r["id"],r["priority"] if r["id"] in keep else "0.0") for r in rows)
    f318 = buf.getvalue().encode()
    OUT.mkdir(exist_ok=True)
    for name, result, expected in [
        ("F_final_4family_huber_k337.csv", f337, "0314558730e28ed80170250de6388de713fe26f6ed79513c4279b7d24eb316ed"),
        ("F318_final_huber_cliff_k318.csv", f318, "0e4ecccdd5a5a3aceaff19861ae3f1e5e191a2510f5aace43e216762052efa0c"),
    ]:
        (OUT / name).write_bytes(result)
        check(digest(result)==expected and result==(SUB / name).read_bytes(), f"{name}: reference mismatch")
        print(f"PASS {name} SHA256={digest(result)}")
    check(f318==(SUB/"ketthucroinhe.csv").read_bytes(), "Kaggle download mismatch")
    print("PASS: all 596 IDs; F337=337 positive; F318=318 positive, 278 zero")
    print("PASS: F318 byte-for-byte matches Kaggle download ketthucroinhe.csv")
    print("No hidden labels or GPU training used in this reconstruction.")

if __name__ == "__main__":
    main()
