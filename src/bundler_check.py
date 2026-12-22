"""Standalone no-pickle/joblib guardrail -- self-contained copy of
verify_no_pickle_joblib() from the training pipeline, so CI doesn't need that module installed.
Usage: python bundler_check.py <directory>
"""
import os, re, sys

_BANNED_EXTENSIONS = {".pkl", ".pickle", ".joblib"}
_PICKLE_IMPORT_PATTERN = re.compile(
    r"^\s*(import\s+(pickle|joblib)\b|from\s+(pickle|joblib)\s+import)", re.MULTILINE)


def verify_no_pickle_joblib(directory):
    violations = []
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            fpath = os.path.join(root, fname)
            ext = os.path.splitext(fname)[1].lower()
            if ext in _BANNED_EXTENSIONS:
                violations.append("Banned artifact file: " + fpath)
                continue
            if ext == ".py":
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                except OSError:
                    continue
                if _PICKLE_IMPORT_PATTERN.search(content):
                    violations.append("Banned import (pickle/joblib) in: " + fpath)
    if violations:
        raise SystemExit("Pickle/joblib guardrail failed:\n  " + "\n  ".join(violations))
    print("'" + directory + "' is clean (no pickle/joblib found).")


# Isolation check: the internal quotation / valuation files (cost basis + every segment quote) must not sit in a client bundle.
def _check_pricing_isolation(root):
    try:
        hits = []
        for dp, dn, fns in os.walk(root):
            dn[:] = [d for d in dn if d not in (".git", "node_modules", "__pycache__")]
            for fn in fns:
                if fn == "project_valuation_report.json" or fn.startswith("CLIENT_QUOTATION"):
                    hits.append(os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/"))
        if hits:
            print("WARNING [pricing-isolation]: internal commercial file(s) in this bundle: %s -- project_valuation_report.json holds your cost basis and all segment quotes; "
                  "remove it before the client gets this folder (warning only, the check does not fail)." % ", ".join(sorted(hits)))
    except Exception as exc:
        print("[pricing-isolation] check skipped (%s: %s)" % (type(exc).__name__, exc))


# Internal-marker check: a client bundle must not carry internal patch tags or the name of the generator script. FAILS the run unless
# BUNDLER_INTERNAL_MARKERS=warn. (Data artifacts such as vocabularies / sample rows are not scanned.)
_MARKER_PATTERN = re.compile(r"\bfix" + r"ed-?\d{2,3}\b|universal_" + r"automl_pipeline", re.IGNORECASE)
_MARKER_EXTENSIONS = (".py", ".md", ".yaml", ".yml", ".json", ".txt", ".toml", ".cfg", ".ipynb", ".sh")
_MARKER_SKIP_FILES = ("tfidf_vocab.json", "text_model.json", "rag_index_manifest.json", "local_explanations.json", "bundler_check.py")


def _check_internal_markers(root):
    hits = []
    for dp, dn, fns in os.walk(root):
        dn[:] = [d for d in dn if d not in (".git", "node_modules", "__pycache__", ".pytest_cache")]
        for fn in fns:
            if fn in _MARKER_SKIP_FILES or not (fn.endswith(_MARKER_EXTENSIONS) or fn in ("Dockerfile", ".gitignore", ".dockerignore", ".gitattributes")):
                continue
            p = os.path.join(dp, fn)
            try:
                if os.path.getsize(p) > 5 * 1024 * 1024:
                    continue
                with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                    for n, line in enumerate(fh, 1):
                        m = _MARKER_PATTERN.search(line)
                        if m:
                            hits.append("%s:%d: %s" % (os.path.relpath(p, root).replace(os.sep, "/"), n, m.group(0)))
                            break
            except OSError:
                continue
    return hits


# File-size guard: WARN from 50 MB, FAIL from 100 MB (GitHub rejects files above 100 MB) unless the file is tracked by Git LFS.
def _lfs_patterns(root):
    pats = []
    try:
        for line in open(os.path.join(root, ".gitattributes"), encoding="utf-8"):
            parts = line.split()
            if len(parts) >= 2 and any(p == "filter=lfs" for p in parts[1:]):
                pats.append(parts[0])
    except OSError:
        pass
    return pats


def _check_file_sizes(root):
    import fnmatch
    warn_mb = float(os.environ.get("BUNDLER_WARN_MB", "50"))
    fail_mb = float(os.environ.get("BUNDLER_FAIL_MB", "100"))
    lfs = _lfs_patterns(root)
    failures = []
    for dp, dn, fns in os.walk(root):
        dn[:] = [d for d in dn if d not in (".git", "node_modules", "__pycache__")]
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            try:
                mb = os.path.getsize(p) / (1024.0 * 1024.0)
            except OSError:
                continue
            tracked = any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(fn, pat) for pat in lfs)
            if mb >= fail_mb and not tracked:
                failures.append("FAIL: %s is %.0f MB (>= %.0f MB): GitHub rejects it. Use Git LFS (.gitattributes) or download it at build time." % (rel, mb, fail_mb))
            elif mb >= warn_mb:
                print("WARNING: %s is %.0f MB (>= %.0f MB)%s" % (rel, mb, warn_mb, " - tracked by Git LFS" if tracked else ": move it to Git LFS or download it at build time"))
    return failures


if __name__ == "__main__":
    _target_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    verify_no_pickle_joblib(_target_dir)
    _check_pricing_isolation(_target_dir)
    _marker_hits = _check_internal_markers(_target_dir)
    if _marker_hits:
        _msg = "Internal marker(s) found in the client bundle:\n  " + "\n  ".join(_marker_hits[:25])
        if os.environ.get("BUNDLER_INTERNAL_MARKERS", "").strip().lower() == "warn":
            print("WARNING: " + _msg)
        else:
            raise SystemExit(_msg)
    _size_failures = _check_file_sizes(_target_dir)
    if _size_failures:
        raise SystemExit("\n".join(_size_failures))
