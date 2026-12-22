"""Audit supplied official CSVs and optional train-only OOF priority CSV.
Run from project root: python audit/audit_data.py train.csv Test.csv
Optional: --oof ref_oof.csv (id,priority; predictions for labeled rows only).
Output contains aggregate data quality counts and verified-label error examples.
"""
import argparse
import csv
import html
import hashlib
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def load(path):
    raw = Path(path).read_bytes()
    if raw.lstrip().startswith(b"{\\rtf"):
        text=raw.decode("latin1")
        # RTF wrapper from official Test.csv; preserve CSV quoting.
        data=text[text.index("id,title,venue"):].rstrip()
        if data.endswith("}"): data=data[:-1]
        data=re.sub(r"\\uc\d ?", "", data)
        data=re.sub(r"\\u(-?\d+) ?", lambda m:chr(int(m.group(1))%65536),data)
        data=re.sub(r"\\'([0-9a-fA-F]{2})",lambda m:bytes([int(m.group(1),16)]).decode("cp1252"),data)
        data=data.replace("\\\n","\n").replace("\\{","{").replace("\\}","}").replace("\\\\","\\")
    else:
        data=raw.decode("utf-8-sig")
    reader = csv.DictReader(data.splitlines(keepends=True))
    if not reader.fieldnames:
        raise ValueError(f"{path}: missing CSV header")
    names = {x.strip().casefold() for x in reader.fieldnames}
    if not {"id", "title", "authors", "venue", "year", "doi"} <= names:
        raise ValueError(f"{path}: unexpected fields {reader.fieldnames}")
    return [{k.strip().casefold(): (v or "").strip() for k, v in row.items()} for row in reader]

def norm_title(s):
    s = unicodedata.normalize("NFKC", html.unescape(s)).casefold()
    return " ".join(re.findall(r"\w+", s))

def norm_doi(s):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", s.casefold()).strip()

def duplicates(xs):
    c = Counter(x for x in xs if x)
    return sum(v-1 for v in c.values() if v>1)

def tex(s):
    mapping = {"\\":r"\textbackslash{}", "&":r"\&", "%":r"\%", "$":r"\$", "#":r"\#", "_":r"\_", "{":r"\{", "}":r"\}", "~":r"\textasciitilde{}", "^":r"\textasciicircum{}"}
    return "".join(mapping.get(c,c) for c in str(s))

def audit(rows):
    title = [norm_title(x["title"]) for x in rows]
    doi = [norm_doi(x["doi"]) for x in rows]
    lengths = [len(t.split()) for t in title if t]
    return {
        "Số bài": len(rows),
        **{f"Thiếu {k}":sum(not r[k] for r in rows) for k in ("title","authors","venue","year","doi")},
        "ID trùng (dòng dư)": duplicates(r["id"] for r in rows),
        "Tiêu đề trùng (dòng dư)": duplicates(title),
        "DOI trùng (dòng dư)": duplicates(doi),
        "Trung vị số từ tiêu đề": statistics.median(lengths) if lengths else "NA",
        "Bài dạng proceedings/preface/introduction":sum(bool(re.search(r"^(?:joint proceedings|proceedings|preface|front matter|introduction$)",t)) for t in title),
    }

def tab(rows):
    return "\n".join([r"\begin{table}[H]\centering",r"\caption{Kiểm kê dữ liệu CSV gốc}",r"\begin{tabularx}{\linewidth}{@{}Xrr@{}}",r"\toprule Chỉ tiêu & Train & Test\\\midrule"] + [f"{tex(k)} & {tex(a)} & {tex(b)}"+r"\\" for k,a,b in rows]+[r"\bottomrule\end{tabularx}\end{table}"])

def cases(train,oof_file):
    with open(oof_file,encoding="utf-8-sig",newline="") as f:
        pred=list(csv.DictReader(f))
    lookup={r["id"]:r for r in train}
    if len({r["id"] for r in pred})!=len(pred):
        raise ValueError("OOF IDs must be unique")
    if not set(r["id"] for r in pred)<=set(lookup):
        raise ValueError("OOF must contain only labeled train IDs")
    scored=[(lookup[r["id"]],float(r["priority"])) for r in pred]
    if any(not math.isfinite(s) for _,s in scored):
        raise ValueError("OOF priorities must be finite")
    missed=sorted(((r,s) for r,s in scored if int(r["label"])>=4 and s<=0),key=lambda a:(-int(a[0]["label"]),a[0]["id"]))
    wrong=sorted(((r,s) for r,s in scored if int(r["label"])==1 and s>0),key=lambda a:-a[1])
    lines=[r"\begin{table}[H]\centering",r"\caption{Trường hợp lỗi từ tệp dự đoán OOF do nhóm cung cấp}",r"\small\begin{tabularx}{\linewidth}{@{}lr r X@{}}",r"\toprule ID & Nhãn & Priority & Tiêu đề\\\midrule"]
    for group in (missed[:2],wrong[:2]):
        for r,s in group:
            lines.append(f'{tex(r["id"])} & {tex(r["label"])} & {s:.4f} & {tex(r["title"])}'+r"\\")
    if not missed and not wrong: lines.append(r"\multicolumn{4}{l}{Không tìm thấy trường hợp theo hai tiêu chí.}\\")
    lines += [r"\bottomrule\end{tabularx}\end{table}",r"\cho{Giải thích nguyên nhân từng trường hợp dựa trên tiêu đề và đặc trưng thực tế; xác nhận đây là dự đoán OOF.}"]
    (ROOT/"error_cases.tex").write_text("\n".join(lines),encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("train");p.add_argument("test");p.add_argument("--oof");p.add_argument("--sample")
    args=p.parse_args()
    train,test=load(args.train),load(args.test)
    if not train or not test: raise ValueError("Empty dataset")
    if any("label" not in row or row["label"] not in {"1","2","3","4","5"} for row in train):
        raise ValueError("Train labels must be integers 1--5")
    if any(row.get("label") for row in test): raise ValueError("Test must be unlabeled")
    a,b=audit(train),audit(test)
    if args.sample:
        with open(args.sample,encoding="utf-8-sig",newline="") as f: sample=list(csv.DictReader(f))
        assert len(sample)==len(test) and len({x["id"] for x in sample})==len(sample)
        assert {x["id"] for x in sample}=={x["id"] for x in test}
    assert len({x["id"] for x in train})==len(train) and len({x["id"] for x in test})==len(test)
    assert not ({x["id"] for x in train}&{x["id"] for x in test})
    paths=[args.train,args.test]+([args.sample] if args.sample else [])
    (ROOT/"source_sha256.txt").write_text("\n".join(f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {Path(p).name}" for p in paths)+"\n")
    t=tab([(k,a[k],b[k]) for k in a])
    overlap=sum(1 for k in ({norm_title(r["title"]) for r in train}&{norm_title(r["title"]) for r in test}) if k)
    doi_overlap=sum(1 for k in ({norm_doi(r["doi"]) for r in train}&{norm_doi(r["doi"]) for r in test}) if k)
    t+=f"\nCó {overlap} tiêu đề chuẩn hóa và {doi_overlap} DOI không rỗng xuất hiện ở cả hai tập. Số trùng ở bảng là số dòng dư sau khi giữ một dòng mỗi khóa, không tính khóa rỗng. Các cờ tiêu đề chỉ là dấu hiệu kiểm tra, cần đọc nội dung để xác nhận.\n"
    (ROOT/"data_stats.tex").write_text(t,encoding="utf-8")
    if args.oof: cases(train,args.oof)
    print("Wrote audit/data_stats.tex",a,b)
if __name__=="__main__":main()
