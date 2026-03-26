import logging

import pandas as pd

log = logging.getLogger(__name__)

try:
    import great_expectations as gx
    from great_expectations.core import ExpectationSuite
    HAS_GX = True
except Exception:
    HAS_GX = False


def validate_tables(tables, version):
    checks = []

    _not_null(tables, "people", "user_id", checks)
    _unique(tables, "people", "user_id", checks)

    _not_null(tables, "transaction", "user_id", checks)
    _not_null(tables, "transaction", "brand_dk", checks)
    _unique(tables, "transaction", "transaction_id", checks)

    _not_null(tables, "offer", "offer_id", checks)
    _unique(tables, "offer", "offer_id", checks)
    _date_order(tables, "offer", "start_date", "end_date", checks)

    _not_null(tables, "merchant", "merchant_id_offer", checks)

    _ref_integrity(tables, "transaction", "user_id", "people", "user_id", checks)
    _ref_integrity(tables, "offer", "merchant_id_offer", "merchant", "merchant_id_offer", checks)

    for t in ("people", "transaction", "offer", "merchant"):
        _min_rows(tables, t, 10, checks)

    _values_in(tables, "transaction", "online_transaction_flg", {"Y", "N"}, checks)

    required = {"people", "transaction", "offer", "merchant"}
    missing = required - set(tables.keys())
    checks.append({
        "table": "schema", "check": "required_tables_present",
        "passed": not missing,
        "details": f"missing: {sorted(missing)}" if missing else "",
    })

    passed = sum(1 for c in checks if c["passed"])
    failed = sum(1 for c in checks if not c["passed"])
    failed_list = [
        {"table": c["table"], "check": c["check"], "details": c["details"]}
        for c in checks if not c["passed"]
    ]

    critical = {"user_id_not_null", "user_id_unique", "offer_id_not_null",
                "merchant_id_offer_not_null", "required_tables_present"}
    crit_fail = any(c["check"] in critical and not c["passed"] for c in checks)

    result = {
        "version": version, "valid": not crit_fail,
        "checks_total": len(checks), "checks_passed": passed,
        "checks_failed": failed, "failed_checks": failed_list,
    }
    log.info("validation %s: valid=%s %d/%d", version, result["valid"], passed, len(checks))
    return result


def _not_null(tables, tname, col, checks):
    df = tables.get(tname)
    if df is None or df.empty:
        checks.append({"table": tname, "check": f"{col}_not_null", "passed": False,
                        "details": f"{tname} missing or empty"})
        return
    if col not in df.columns:
        checks.append({"table": tname, "check": f"{col}_not_null", "passed": False,
                        "details": f"column {col} missing"})
        return
    n = int(df[col].isnull().sum())
    checks.append({"table": tname, "check": f"{col}_not_null", "passed": n == 0,
                    "details": f"{n} nulls" if n else ""})


def _unique(tables, tname, col, checks):
    df = tables.get(tname)
    if df is None or df.empty:
        checks.append({"table": tname, "check": f"{col}_unique", "passed": False,
                        "details": f"{tname} missing or empty"})
        return
    if col not in df.columns:
        checks.append({"table": tname, "check": f"{col}_unique", "passed": False,
                        "details": f"column {col} missing"})
        return
    n = int(df[col].duplicated().sum())
    checks.append({"table": tname, "check": f"{col}_unique", "passed": n == 0,
                    "details": f"{n} dupes" if n else ""})


def _date_order(tables, tname, c_start, c_end, checks):
    df = tables.get(tname)
    name = f"{c_start}_before_{c_end}"
    if df is None or df.empty:
        checks.append({"table": tname, "check": name, "passed": False,
                        "details": f"{tname} missing or empty"})
        return
    if c_start not in df.columns or c_end not in df.columns:
        checks.append({"table": tname, "check": name, "passed": False,
                        "details": "date columns missing"})
        return
    s = pd.to_datetime(df[c_start], errors="coerce")
    e = pd.to_datetime(df[c_end], errors="coerce")
    bad = int(((s > e) & s.notna() & e.notna()).sum())
    checks.append({"table": tname, "check": name, "passed": bad == 0,
                    "details": f"{bad} rows out of order" if bad else ""})


def _ref_integrity(tables, child_tbl, child_col, parent_tbl, parent_col, checks):
    name = f"{child_tbl}_{child_col}_ref_{parent_tbl}_{parent_col}"
    child = tables.get(child_tbl)
    parent = tables.get(parent_tbl)
    if child is None or parent is None:
        checks.append({"table": child_tbl, "check": name, "passed": False,
                        "details": "table missing"})
        return
    if child_col not in child.columns or parent_col not in parent.columns:
        checks.append({"table": child_tbl, "check": name, "passed": False,
                        "details": "column missing"})
        return
    p_vals = set(parent[parent_col].dropna().unique())
    c_vals = set(child[child_col].dropna().unique())
    orphans = c_vals - p_vals
    ratio = len(orphans) / max(len(c_vals), 1)
    checks.append({"table": child_tbl, "check": name, "passed": ratio < 0.5,
                    "details": f"{len(orphans)} orphans ({ratio:.0%})" if orphans else ""})


def _min_rows(tables, tname, threshold, checks):
    df = tables.get(tname)
    name = f"{tname}_min_rows_{threshold}"
    if df is None:
        checks.append({"table": tname, "check": name, "passed": False,
                        "details": f"{tname} missing"})
        return
    n = len(df)
    checks.append({"table": tname, "check": name, "passed": n >= threshold,
                    "details": f"only {n} rows" if n < threshold else ""})


def _values_in(tables, tname, col, allowed, checks):
    df = tables.get(tname)
    name = f"{col}_values_valid"
    if df is None or col not in (df.columns if df is not None else []):
        checks.append({"table": tname, "check": name, "passed": True, "details": ""})
        return
    bad = set(df[col].dropna().unique()) - allowed
    checks.append({"table": tname, "check": name, "passed": len(bad) == 0,
                    "details": f"unexpected: {sorted(bad)[:5]}" if bad else ""})
