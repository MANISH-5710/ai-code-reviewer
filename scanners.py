"""Deterministic scanners that ground the AI review in verified findings.

- run_bandit: Bandit static analysis on changed Python files.
- scan_dependencies: query OSV.dev for known CVEs in pinned PyPI deps.

Both fail soft — any error returns [] so the AI review still posts.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import httpx

_SEVERITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def run_bandit(files: dict[str, str]) -> list[dict]:
    """Run Bandit over {repo_path: content} for the .py files. Returns findings."""
    py_files = {p: c for p, c in files.items() if p.endswith(".py") and c}
    if not py_files:
        return []

    findings: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for path, content in py_files.items():
            dest = os.path.join(tmp, path)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(content)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "bandit", "-r", tmp, "-f", "json", "-q"],
                capture_output=True, text=True, timeout=120,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return []
        try:
            data = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            return []

        for r in data.get("results", []):
            cwe = r.get("issue_cwe") or {}
            findings.append({
                "path": os.path.relpath(r.get("filename", ""), tmp).replace(os.sep, "/"),
                "line": r.get("line_number"),
                "severity": r.get("issue_severity", "LOW"),
                "test_id": r.get("test_id", ""),
                "text": r.get("issue_text", "").strip(),
                "cwe": f"CWE-{cwe.get('id')}" if cwe.get("id") else "",
            })

    findings.sort(key=lambda f: _SEVERITY_ORDER.get(f["severity"], 3))
    return findings


_DEP_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([A-Za-z0-9_.\-]+)")


def scan_dependencies(requirements_text: str) -> list[dict]:
    """Query OSV.dev for known vulnerabilities in pinned PyPI deps."""
    findings: list[dict] = []
    for raw in requirements_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        m = _DEP_RE.match(line)
        if not m:
            continue
        pkg, ver = m.group(1), m.group(2)
        try:
            resp = httpx.post(
                "https://api.osv.dev/v1/query",
                json={"package": {"name": pkg, "ecosystem": "PyPI"}, "version": ver},
                timeout=20,
            )
            vulns = resp.json().get("vulns", []) if resp.status_code == 200 else []
        except Exception:
            vulns = []
        for v in vulns:
            findings.append({
                "package": pkg,
                "version": ver,
                "id": v.get("id", ""),
                "summary": (v.get("summary") or v.get("details") or "").strip().split("\n")[0][:140],
            })
    return findings
