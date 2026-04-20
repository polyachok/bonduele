#!/usr/bin/env python3
"""
Data Engineer script: Parse CSV files, classify operations,
compute linear regressions for stable ops, medians for periodic ops,
and output a JSON model for JS embedding.
"""

import csv
import json
import io
import math
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────
# 1. Parse tonnage file (факт вход выход.csv) — CP1251 encoded
# ─────────────────────────────────────────────────────────────────────

RU_MONTH_NAMES_SHORT = [
    "янв", "фев", "мар", "апр", "май", "июн",
    "июл", "авг", "сен", "окт", "ноя", "дек"
]

def gen_month_labels():
    labels = []
    year = 23
    month = 7  # July
    while True:
        ru = RU_MONTH_NAMES_SHORT[month - 1]
        labels.append(f"{ru}.{year}")
        month += 1
        if month > 12:
            month = 1
            year += 1
        if year == 26 and month == 3:
            break
    return labels

expected_months = gen_month_labels()

with open("/mnt/c/users/upolyakov/documents/dev/bonduele/факт вход выход.csv", "rb") as f:
    raw_bytes = f.read()
raw = raw_bytes.decode("cp1251")

# Split by lines
lines = [l.strip() for l in raw.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n") if l.strip()]
header_line = lines[0]
inbound_line = lines[1]
outbound_line = lines[2]

inbound_values = inbound_line.split(";")[1:]
outbound_values = outbound_line.split(";")[1:]

def clean_number(s):
    """Parse a number string. Returns int or float or None."""
    s = s.strip().replace(" ", "").replace("\u00a0", "")
    # Fix garbled Cyrillic К that should be removed (data quality issue)
    s = s.replace("\u041a", "").replace("К", "")
    if not s:
        return None
    s = s.replace(",", ".")
    try:
        val = float(s)
        return int(val) if val == int(val) else val
    except ValueError:
        return None

tonnage_data = []
for i, label in enumerate(expected_months):
    inv = clean_number(inbound_values[i]) if i < len(inbound_values) else None
    outv = clean_number(outbound_values[i]) if i < len(outbound_values) else None
    tonnage_data.append({
        "month": label,
        "inbound": inv,
        "outbound": outv
    })

# ─────────────────────────────────────────────────────────────────────
# 2. Parse operations file (факт операцииl.csv) — CP1251
# ─────────────────────────────────────────────────────────────────────

# Columns: склад;Наименование;Дата;Тип склада;Код;Поставщик;Тип;Блок;Операция;Ед.изм;Кол-во;Валюта;Ставка;Сумма

# Key = (type, block, name, unit) — captures schema changes over time
operations_raw = defaultdict(lambda: defaultdict(lambda: {
    "quantity": None,
    "rate": None,
    "amount": None,
}))

all_meta = {}  # op_key -> latest metadata

with open("/mnt/c/users/upolyakov/documents/dev/bonduele/факт операцииl.csv", "rb") as f:
    reader = csv.reader(io.TextIOWrapper(f, encoding="cp1251"), delimiter=";")
    next(reader)
    for row in reader:
        if len(row) < 14:
            continue
        date_str = row[2].strip()
        op_type = row[6].strip()
        block = row[7].strip()
        name = row[8].strip()
        unit = row[9].strip()
        currency = row[11].strip()
        qty_str = row[10].strip()
        rate_str = row[12].strip()
        amount_str = row[13].strip()

        if not name:
            continue

        op_key = f"{op_type}|{block}|{name}|{unit}"

        qty = clean_number(qty_str)
        rate = clean_number(rate_str)
        amount = clean_number(amount_str)

        # For each month, keep the last seen record (handles duplicates)
        operations_raw[op_key][date_str]["quantity"] = qty
        operations_raw[op_key][date_str]["rate"] = rate
        operations_raw[op_key][date_str]["amount"] = amount

        # Track metadata (update with latest)
        all_meta[op_key] = {
            "type": op_type,
            "block": block,
            "name": name,
            "unit": unit,
            "currency": currency if currency else "руб"
        }

all_dates_sorted = sorted(set(
    d for op_key in operations_raw for d in operations_raw[op_key]
))

# Map YYYYMM → tonnage index
def yyyymm_to_tonnage_index(yyyymm):
    year = int(yyyymm[:4])
    month = int(yyyymm[4:])
    y = year - 2000
    return (y - 23) * 12 + (month - 7)

# ─────────────────────────────────────────────────────────────────────
# 3. Classify operations
# ─────────────────────────────────────────────────────────────────────

def classify_operation(month_data):
    quantities = []
    for d in all_dates_sorted:
        if d in month_data:
            q = month_data[d]["quantity"]
            if q is not None:
                quantities.append(q)
    if not quantities:
        return "zero", []
    has_nonzero = any(q != 0 for q in quantities)
    has_zero = any(q == 0 for q in quantities)
    if has_nonzero and not has_zero:
        return "stable", quantities
    elif has_nonzero:
        return "periodic", quantities
    else:
        return "zero", quantities

# ─────────────────────────────────────────────────────────────────────
# 4. Linear regression
# ─────────────────────────────────────────────────────────────────────

def linear_regression(x_vals, y_vals):
    n = len(x_vals)
    if n < 2:
        return None, None
    sum_x = sum(x_vals)
    sum_y = sum(y_vals)
    sum_xy = sum(x * y for x, y in zip(x_vals, y_vals))
    sum_x2 = sum(x * x for x in x_vals)
    denom = n * sum_x2 - sum_x * sum_x
    if abs(denom) < 1e-10:
        return None, None
    a = (n * sum_xy - sum_x * sum_y) / denom
    b = (sum_y - a * sum_x) / n
    return round(a, 4), round(b, 2)

# ─────────────────────────────────────────────────────────────────────
# 5. Build model
# ─────────────────────────────────────────────────────────────────────

stable_ops = []
periodic_ops = []
zero_ops = []

for op_key in sorted(operations_raw.keys()):
    month_data = operations_raw[op_key]
    category, quantities = classify_operation(month_data)
    meta = all_meta.get(op_key, {})

    op_type = meta.get("type", "")
    block = meta.get("block", "")
    name = meta.get("name", "")
    unit = meta.get("unit", "")
    currency = meta.get("currency", "руб")

    # Latest rate
    latest_rate = None
    for d in reversed(all_dates_sorted):
        if d in month_data and month_data[d]["rate"] is not None:
            latest_rate = month_data[d]["rate"]
            break

    # Historical quantities
    hist_quantities = []
    for d in all_dates_sorted:
        if d in month_data:
            q = month_data[d]["quantity"]
            hist_quantities.append(q if q is not None else 0)
        else:
            hist_quantities.append(0)

    if category == "stable":
        # Determine dependency
        if op_type == "IN":
            dependency = "inbound"
        elif op_type == "OUT":
            dependency = "outbound"
        elif op_type == "Storage":
            dependency = "average_volume"
        else:
            dependency = "inbound"  # default for Other, Pallets

        # Try the default dependency first, then fall back
        def try_regression(dep):
            xv, yv = [], []
            for d in all_dates_sorted:
                if d not in month_data:
                    continue
                q = month_data[d]["quantity"]
                if q is None:
                    continue
                t_idx = yyyymm_to_tonnage_index(d)
                if t_idx < 0 or t_idx >= len(tonnage_data):
                    continue
                td = tonnage_data[t_idx]
                if dep == "inbound":
                    xv_val = td["inbound"]
                elif dep == "outbound":
                    xv_val = td["outbound"]
                else:
                    inv, out = td["inbound"], td["outbound"]
                    if inv is not None and out is not None:
                        xv_val = (inv + out) / 2
                    else:
                        continue
                if xv_val is None:
                    continue
                xv.append(float(xv_val))
                yv.append(float(q))
            return linear_regression(xv, yv), dep

        a, b = None, None
        best_dep = dependency
        a, b = try_regression(dependency)[0] if try_regression(dependency)[0] else (None, None)
        if a is None:
            for dep in ["inbound", "outbound", "average_volume"]:
                result, dep_used = try_regression(dep)
                if result[0] is not None:
                    a, b = result
                    best_dep = dep_used
                    break

        stable_ops.append({
            "id": op_key,
            "type": op_type,
            "block": block,
            "name": name,
            "unit": unit,
            "currency": currency,
            "category": "stable",
            "regression": {
                "a": a,
                "b": b,
                "dependency": best_dep
            },
            "latestRate": latest_rate,
            "historicalQuantities": hist_quantities
        })

    elif category == "periodic":
        nonzero_q = sorted([q for q in quantities if q != 0])
        if nonzero_q:
            n = len(nonzero_q)
            if n % 2 == 1:
                median = nonzero_q[n // 2]
            else:
                median = (nonzero_q[n // 2 - 1] + nonzero_q[n // 2]) / 2
            if median == int(median):
                median = int(median)
        else:
            median = 0

        periodic_ops.append({
            "id": op_key,
            "type": op_type,
            "block": block,
            "name": name,
            "unit": unit,
            "currency": currency,
            "category": "periodic",
            "medianQuantity": median,
            "latestRate": latest_rate,
            "historicalQuantities": hist_quantities
        })
    else:
        zero_ops.append({
            "id": op_key,
            "type": op_type,
            "block": block,
            "name": name,
            "unit": unit,
            "currency": currency,
            "category": "zero",
            "latestRate": latest_rate,
            "historicalQuantities": hist_quantities
        })

# ─────────────────────────────────────────────────────────────────────
# 6. Build final JSON
# ─────────────────────────────────────────────────────────────────────

model = {
    "tonnageData": [
        {"month": td["month"], "inbound": td["inbound"], "outbound": td["outbound"]}
        for td in tonnage_data
    ],
    "operations": stable_ops,
    "periodicOperations": periodic_ops,
    "zeroOperations": zero_ops,
    "summary": {
        "totalMonths": len(tonnage_data),
        "totalUniqueOps": len(operations_raw),
        "stableOps": len(stable_ops),
        "periodicOps": len(periodic_ops),
        "zeroOps": len(zero_ops)
    }
}

with open("/mnt/c/users/upolyakov/documents/dev/bonduele/model.json", "w", encoding="utf-8") as f:
    json.dump(model, f, ensure_ascii=False, indent=2)

# ─────────────────────────────────────────────────────────────────────
# 7. Print summary
# ─────────────────────────────────────────────────────────────────────

print(f"{'='*90}")
print(f"SUMMARY")
print(f"{'='*90}")
print(f"Total months in tonnage data: {len(tonnage_data)}")
print(f"Total unique operations: {len(operations_raw)}")
print(f"  Stable operations: {len(stable_ops)}")
print(f"  Periodic operations: {len(periodic_ops)}")
print(f"  Zero operations: {len(zero_ops)}")

print(f"\n{'='*90}")
print(f"TONNAGE DATA (32 months)")
print(f"{'='*90}")
for td in tonnage_data:
    print(f"  {td['month']:10s}  in={str(td['inbound']):>6s}  out={str(td['outbound']):>6s}")

print(f"\n{'='*90}")
print(f"STABLE OPERATIONS — Regression (y = a × x + b)")
print(f"{'='*90}")
for op in stable_ops:
    r = op["regression"]
    a_str = f"{r['a']:>10.4f}" if r['a'] is not None else "   N/A   "
    b_str = f"{r['b']:>10.2f}" if r['b'] is not None else "   N/A  "
    dep = r['dependency']
    print(f"  [{op['type']:8s}] {op['name'][:50]:50s}")
    print(f"           dep={dep:16s}  a={a_str}  b={b_str}  rate={op['latestRate']} {op['currency']}")

print(f"\n{'='*90}")
print(f"PERIODIC OPERATIONS — Median quantities")
print(f"{'='*90}")
for op in periodic_ops:
    print(f"  [{op['type']:8s}] {op['name'][:50]:50s}  median={str(op['medianQuantity']):>8s}  rate={op['latestRate']} {op['currency']}")

print(f"\n{'='*90}")
print(f"ZERO OPERATIONS")
print(f"{'='*90}")
for op in zero_ops:
    print(f"  [{op['type']:8s}] {op['name'][:50]:50s}")

print(f"\nJSON written to model.json ({len(json.dumps(model, ensure_ascii=False)):,} bytes)")
