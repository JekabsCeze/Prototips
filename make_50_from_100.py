import os
from pathlib import Path

SRC_DIR = Path("instances_100")
DST_DIR = Path("instances_50")
DST_DIR.mkdir(exist_ok=True)

def make_50_file(text: str) -> str:
    lines = text.splitlines()
    out = []
    in_table = False
    kept_rows = 0  # customer rows including depot
    for ln in lines:
        out.append(ln)
        # detect start of customer table rows (first row usually starts with "0 ")
        if not in_table:
            if ln.strip().startswith("0") and len(ln.split()) >= 7:
                in_table = True
                kept_rows = 1
        else:
            # already in table; keep only up to customer 50 (0..50 => 51 rows total)
            if kept_rows >= 51:
                # stop after we have 51 customer rows
                break
            # count next customer rows
            if ln.strip() and ln.split()[0].isdigit():
                kept_rows += 1
    return "\n".join(out) + "\n"

for fp in SRC_DIR.glob("*.txt"):
    text = fp.read_text(encoding="utf-8", errors="ignore")
    out_text = make_50_file(text)
    (DST_DIR / fp.name).write_text(out_text, encoding="utf-8")
    print("Created:", DST_DIR / fp.name)