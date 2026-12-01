"""Reconcile existing ZenML receipts with MLflow by exact run ID.

Dry run by default. Pass --apply to back up and correct mismatched versions.
Receipts for registrations no longer in MLflow are preserved.
"""

import argparse
import json
from pathlib import Path
import shutil
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    connection = sqlite3.connect((project / "mlflow.db").as_uri() + "?mode=ro", uri=True)
    with connection:
        versions = connection.execute(
            "SELECT run_id, version FROM model_versions WHERE name = ?",
            ("energy-forecaster",),
        ).fetchall()
    connection.close()
    by_run = {}
    for run_id, version in versions:
        by_run.setdefault(run_id, []).append(str(version))
    root = project / ".zen" / "wrapper-validation" / "local_stores"
    for receipt in root.glob("*/log_and_register/registration_result/*/*/data.json"):
        data = json.loads(receipt.read_text(encoding="utf-8"))
        matches = by_run.get(data["run_id"], [])
        if len(matches) != 1:
            print(f"Preserved historical receipt {data['run_id']}: no unique current registration")
            continue
        if str(data["version"]) == matches[0]:
            continue
        print(f"{data['run_id']}: version {data['version']} -> {matches[0]}")
        if args.apply:
            backup = receipt.with_name("data.json.before-version-reconciliation")
            if backup.exists():
                raise RuntimeError(f"Backup already exists; review before updating {receipt}")
            shutil.copy2(receipt, backup)
            data["version"] = matches[0]
            receipt.write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    main()
