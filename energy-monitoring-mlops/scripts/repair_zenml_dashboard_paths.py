"""Run inside the dashboard container to expose existing Windows artifacts.

PowerShell (from the project directory):
  Get-Content -Raw scripts/repair_zenml_dashboard_paths.py |
    docker exec -i energy-zenml-dashboard python -

The alias survives container restarts. Reapply after recreating the container.
No database records or artifact files are changed.
"""

import json
import os
import inspect
from pathlib import Path, PureWindowsPath
from urllib.error import HTTPError
from urllib.request import urlopen


def get_json(path):
    try:
        with urlopen(f"http://localhost:8080/api/v1/{path}", timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{path}: {error.code} {error.read().decode()}") from error


def main():
    if os.name != "posix" or not Path("/zenconfig/local_stores").is_dir():
        raise RuntimeError("Run this script inside the ZenML dashboard container.")

    artifacts = []
    page = 1
    while True:
        result = get_json(f"artifact_versions?size=100&page={page}")
        artifacts.extend(result["items"])
        if page >= result["total_pages"]:
            break
        page += 1

    roots = set()
    for artifact in artifacts:
        uri = artifact["body"]["uri"]
        if PureWindowsPath(uri).is_absolute() and "/local_stores/" in uri:
            roots.add(uri.split("/local_stores/", 1)[0])
    if len(roots) != 1:
        raise RuntimeError(f"Expected one Windows artifact config root, found {roots}")

    root = roots.pop()
    # On Linux, C:/... is relative to the server working directory (/zenml).
    alias = Path.cwd() / root
    target = Path("/zenconfig")
    if alias.is_symlink():
        if alias.resolve() != target.resolve():
            raise RuntimeError(f"Existing alias has a different target: {alias}")
    elif alias.exists():
        raise RuntimeError(f"Refusing to replace an existing path: {alias}")
    else:
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(target, target_is_directory=True)
    print(f"Artifact path alias: {alias} -> {target}")

    # The default store has no configured path. ZenML derives its validation
    # root from the server config directory, which differs from the client.
    server_stores = Path(os.environ.get("ZENML_CONFIG_PATH", "/serverconfig")) / "local_stores"
    for store_id in {a["body"].get("artifact_store_id") for a in artifacts} - {None}:
        source = target / "local_stores" / store_id
        destination = server_stores / store_id
        if not source.is_dir():
            raise RuntimeError(f"Mounted artifact store is missing: {source}")
        if destination.is_symlink() and destination.resolve() == source.resolve():
            continue
        if destination.exists() or destination.is_symlink():
            # ZenML may have created an empty default directory during startup.
            if destination.is_dir() and not destination.is_symlink() and not any(destination.iterdir()):
                destination.rmdir()
            else:
                raise RuntimeError(f"Refusing to replace nonempty store: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source, target_is_directory=True)
        print(f"Default store alias: {destination} -> {source}")

    # ZenML 0.98 resolves requested filenames but compares them with an
    # unresolved store root. Canonicalize both sides without relaxing bounds.
    import zenml.artifact_stores.base_artifact_store as base_store

    module = Path(inspect.getfile(base_store))
    original = "self.fixed_root_path = fixed_root_path"
    replacement = (
        "self.fixed_root_path = (str(Path(fixed_root_path).resolve()) "
        "if not io_utils.is_remote(fixed_root_path) else fixed_root_path)"
    )
    code = module.read_text()
    restart_required = False
    if original in code:
        backup = module.with_suffix(".py.before-dashboard-path-repair")
        if not backup.exists():
            backup.write_text(code)
        module.write_text(code.replace(original, replacement, 1))
        code = code.replace(original, replacement, 1)
        restart_required = True
    elif replacement not in code:
        raise RuntimeError("Unrecognized ZenML path validation; no package change applied.")

    original_path = '        if path.startswith(IN_MEMORY_ARTIFACT_URI_PREFIX):\n            return path'
    normalized_path = (
        '        if os.name != "nt":\n'
        '            import ntpath\n'
        '            if ntpath.isabs(path) and ntpath.splitdrive(path)[0]:\n'
        '                path = path.replace(chr(92), "/")\n\n'
        + original_path
    )
    if normalized_path not in code:
        if original_path not in code:
            raise RuntimeError("Unrecognized ZenML filename validation.")
        code = code.replace(original_path, normalized_path, 1)
        module.write_text(code)
        restart_required = True
    if restart_required:
        print("Repaired container path validation. Restart the dashboard, then rerun this script.")
        return

    checked = 0
    failures = []
    for artifact in artifacts:
        detail = get_json(f"artifact_versions/{artifact['id']}")
        visualizations = (detail.get("metadata") or {}).get("visualizations", [])
        for index in range(len(visualizations)):
            try:
                preview = get_json(f"artifact_versions/{artifact['id']}/visualize?index={index}")
            except RuntimeError as error:
                failures.append(str(error))
                continue
            if not preview.get("value"):
                raise RuntimeError(f"Empty visualization for {artifact['id']}, index {index}")
            checked += 1
    print(f"Verified {checked} visualizations across {len(artifacts)} existing artifacts.")
    log_streams = {}
    page = 1
    while True:
        result = get_json(f"steps?size=100&page={page}&hydrate=true")
        for step in result["items"]:
            for stream in (step.get("resources") or {}).get("log_collection", []):
                log_streams[stream["id"]] = step.get("name")
        if page >= result["total_pages"]:
            break
        page += 1
    log_count = 0
    for stream_id, step_name in log_streams.items():
        try:
            get_json(f"logs/{stream_id}/entries")
            log_count += 1
        except RuntimeError as error:
            failures.append(f"{step_name}: {error}")
    print(f"Verified {log_count} step log streams.")
    if failures:
        raise RuntimeError("Preview failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
