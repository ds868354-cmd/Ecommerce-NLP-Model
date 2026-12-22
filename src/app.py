"""
app.py -- AUTO-GENERATED production serving script for NLP.
This file contains ONLY the code needed to serve this one model type.

Reconstructs the fitted TF-IDF vectorizer from tfidf_vocab.json and scores it with ONNX Runtime if
text_model.onnx is present, otherwise against the plain-JSON classifier weights
(logistic_regression / naive_bayes / linear_svm). CPU-only, no torch/GPU, no pickle/joblib.
Endpoint: POST /predict/text

Prediction endpoints are ASYNC and run the CPU-bound scoring step via asyncio.to_thread so the event
loop stays responsive under concurrent request load.
"""
import asyncio
import base64
import collections
import glob
import hashlib
import hmac
import json
import os
import re
import shutil
import tempfile
import threading
import time

import numpy as np
from fastapi import FastAPI, BackgroundTasks, HTTPException, Response, Header, Depends, Request
from pydantic import BaseModel

# [DOCS FIX] /docs, /redoc and /openapi.json are served WITHOUT an API key (they are not behind require_api_key), so in
# production they handed every visitor the full request schema + feature names. They are now off whenever APP_ENV is
# production/prod; set ENABLE_DOCS=true to switch them back on (or run with APP_ENV=staging/dev locally).
_DOCS_ON = (os.environ.get("ENABLE_DOCS", "").strip().lower() in ("1", "true", "yes", "on")
            or os.environ.get("APP_ENV", "").strip().lower() not in ("production", "prod"))
_DOCS_KW = {} if _DOCS_ON else {"docs_url": None, "redoc_url": None, "openapi_url": None}


APP_PY_VERSION = '1.0.0'
GENERATOR_VERSION = '1.0.0'
app = FastAPI(title="Model Serving API (NLP)", **_DOCS_KW)

MODEL_TYPE = "NLP"
# [DEPLOYMENT FIX] Every *_PATH below used to be the FULL path recorded at training time (e.g.
# "/content/output/rnn_model.onnx" from a Colab run) baked in verbatim -- correct on the training
# machine, but Docker/k8s copy artifacts next to THIS file (e.g. /app/), not into the original
# output_dir, so os.path.isfile(...) was always False at serving time and every artifact silently
# failed to load. generate_app_py() now passes only each artifact's basename (see bundler._bundle_relpath),
# and every path below is resolved against this script's own directory instead -- the identical bundle
# then works unmodified from Colab, a bare checkout, or a container, with no environment-specific path
# ever baked in. BUNDLE_DIR_OVERRIDE (env var) is an escape hatch for the rare case artifacts are
# deliberately staged somewhere else.
_BUNDLE_DIR = os.environ.get("BUNDLE_DIR_OVERRIDE") or os.path.dirname(os.path.abspath(__file__))


def _artifact_roots():
    """[STRUCTURED-LAYOUT FIX] Directories searched for artifacts, in priority order (existing directories only, de-duplicated):
      1. the bundle dir itself (flat layout: /app, or /app/src when app.py lives in src/)
      2. <bundle>/artifacts      3. <bundle>/config
      4. <bundle>/../config      5. <bundle>/../artifacts      6. <bundle>/..  (repository root fallback)
    4-6 are only searched when app.py sits in a sub-folder (src/, deployment/, app/) and the parent is not the filesystem root:
    a flat Docker layout (/app/app.py) must never scan "/" and a stray model in some unrelated parent folder must never be served.
    The Dockerfile copies the whole (allow-listed) build context, so flat bundles and src/ + config/ + artifacts/ bundles both work
    without any manual path edit."""
    _b = os.path.abspath(_BUNDLE_DIR)
    _cands = [_b, os.path.join(_b, "artifacts"), os.path.join(_b, "config")]
    _parent = os.path.dirname(_b)
    if os.path.basename(_b).lower() in ("src", "deployment", "app") and _parent and _parent != _b and os.path.dirname(_parent) != _parent:
        _cands += [os.path.abspath(os.path.join(_b, "..", "config")),
                   os.path.abspath(os.path.join(_b, "..", "artifacts")),
                   os.path.abspath(os.path.join(_b, ".."))]
    _roots = []
    for _c in _cands:
        if os.path.isdir(_c) and _c not in _roots:
            _roots.append(_c)
    return tuple(_roots) if _roots else (_b,)


def _resolve_bundle_path(name, default=None):
    """[PATH-RESOLUTION FIX] Resolve an artifact path against this script's own directory, then every other standard bundle
    location (see _artifact_roots: artifacts/, config/, ../config, ../artifacts, ..).

    * `name` given   -> the first <root>/<name> that exists, else <bundle dir>/<name>.
    * `name` empty   -> the caller did not know the artifact at generation time (e.g. the bundle was rebuilt
      from a folder, or the file was added later). Instead of returning "" (artifact silently never loaded)
      or the bare bundle directory, look for `default` -- an exact filename, a glob, or a tuple of either -- in the
      bundle dir and in every other root of _artifact_roots().
    * Nothing matches -> "" (callers already treat "" as "artifact not shipped").
    The result is therefore either "" or an existing file/directory, never the bundle directory itself."""
    if name:
        for _root in _artifact_roots():
            _p = os.path.join(_root, name)
            if os.path.exists(_p):
                return _p
        return os.path.join(_BUNDLE_DIR, name)
    for pattern in ((default,) if isinstance(default, str) else (default or ())):
        for _root in _artifact_roots():
            candidate = os.path.join(_root, pattern)
            is_glob = any(c in pattern for c in "*?[")
            hits = [h for h in (sorted(glob.glob(candidate)) if is_glob else ([candidate] if os.path.exists(candidate) else []))
                    if os.path.abspath(h) != os.path.abspath(_root)]
            if is_glob and len(hits) > 1:
                # never guess between several candidate files -- serving the wrong model is worse than not starting
                print("[Startup] WARNING: %d files match %s in the bundle (%s) -- ambiguous, none loaded. Ship exactly one, "
                      "or regenerate app.py so it names the file." % (len(hits), pattern,
                                                                      ", ".join(os.path.basename(h) for h in hits)))
                continue
            if hits:
                return hits[0]
    return ""

API_KEYS_PATH = _resolve_bundle_path("api_keys.json", "api_keys.json")
# [SECRETS FIX] api_keys.json is NOT baked into the Docker image / committed to git: a deployer mounts it (k8s Secret volume,
# `docker run -v`) and points API_KEYS_PATH at the mounted file. The copy next to app.py stays the default for local runs.
_API_KEYS_PATH_ENV = os.environ.get("API_KEYS_PATH", "").strip()
if _API_KEYS_PATH_ENV:
    API_KEYS_PATH = _API_KEYS_PATH_ENV


def _env_int(name, default):
    """[ENV-PARSE FIX] a typo such as RATE_LIMIT_PER_MINUTE=sixty used to raise ValueError at import time -> the pod crashed
    in a restart loop before it could even answer /health. A bad value now falls back to the default, with a startup warning."""
    raw = os.environ.get(name, "")
    if not str(raw).strip():
        return default
    try:
        return int(float(str(raw).strip()))
    except ValueError:
        print("[Startup] WARNING: " + name + "=" + repr(raw)[:40] + " is not a number -- using the default " + str(default) + ".")
        return default


# [LOAD-ROBUSTNESS FIX] a truncated / hand-edited / wrong-version JSON artifact used to raise at IMPORT time (KeyError, JSONDecodeError)
# -> uvicorn never bound a port and the pod sat in CrashLoopBackOff with the cause buried in the last log lines. Artifacts are now
# loaded through this helper: a failure is logged, remembered in _ARTIFACT_LOAD_ERRORS, shown on /health (503 + the reason) and
# the app still starts, so `kubectl describe` / the readiness probe point straight at the broken file.
_ARTIFACT_LOAD_ERRORS = {}


def _load_json_artifact(path, label, build=None):
    if not (path and os.path.isfile(path)):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return build(data) if build else data
    except Exception as e:  # noqa: BLE001 -- any parse / schema problem is reported, never raised at import time
        _ARTIFACT_LOAD_ERRORS[label] = type(e).__name__ + ": " + str(e)[:200]
        print("[Startup] WARNING: could not load " + str(path) + " -- " + _ARTIFACT_LOAD_ERRORS[label])
        return None


def _missing_artifact_detail(label):
    """[DIAGNOSTIC FIX] "X.json not found" used to be the answer for TWO different problems: the file is not in the deployed bundle, or it IS there
    but failed to parse (truncated upload, Git LFS pointer, hand edit). The message now says which one, so a deploy (Render, k8s, ...) can be fixed
    without guessing. The searched folders and the files actually present are printed once at start-up ([Startup] bundle ...)."""
    if label in _ARTIFACT_LOAD_ERRORS:
        return label + " exists but could not be loaded (" + _ARTIFACT_LOAD_ERRORS[label] + ")"
    return label + " is not in the deployed bundle (see the [Startup] bundle lines in the server log for the folders searched)"


# [DOS FIX v2] nothing bounded the request body: one multi-GB POST (or a huge base64 image) was read fully into memory. The old guard only
# looked at the Content-Length HEADER, so a chunked / streamed upload (no header, or a lying one) bypassed it. This pure-ASGI middleware
# refuses a declared length above MAX_BODY_BYTES up front AND counts the bytes of a streamed body as they arrive (HTTP 413 either way).
# The default is sized per model type at generation time (small for JSON-only models, larger for image uploads); override with the env var.
_MAX_BODY_DEFAULT = 1000000
MAX_BODY_BYTES = _env_int("MAX_BODY_BYTES", _MAX_BODY_DEFAULT)


async def _send_413(send):
    _body = json.dumps(dict(detail="Request body too large (limit " + str(MAX_BODY_BYTES) + " bytes).")).encode("utf-8")
    await send(dict(type="http.response.start", status=413,
                    headers=[(b"content-type", b"application/json"), (b"content-length", str(len(_body)).encode("ascii"))]))
    await send(dict(type="http.response.body", body=_body))


class _BodyLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        _cl = ""
        for _k, _v in scope.get("headers") or []:
            if _k == b"content-length":
                _cl = _v.decode("latin-1").strip()
                break
        if _cl.isdigit() and int(_cl) > MAX_BODY_BYTES:
            await _send_413(send)
            return
        _seen = [0]

        async def _limited_receive():
            _msg = await receive()
            if _msg["type"] == "http.request":
                _seen[0] += len(_msg.get("body", b""))
                if _seen[0] > MAX_BODY_BYTES:
                    # an HTTPException raised while the route reads the body is turned into a clean 413 JSON response
                    raise HTTPException(413, "Request body too large (limit " + str(MAX_BODY_BYTES) + " bytes).")
            return _msg

        await self.app(scope, _limited_receive, send)


app.add_middleware(_BodyLimitMiddleware)

# [HEALTH REDACTION] /health is unauthenticated (probes need it), so the raw exception text of a failed artifact load (file paths,
# parser messages) must not be handed to every visitor: only the artifact LABELS are shown. The full reason is always in the pod log;
# HEALTH_VERBOSE=true restores the detailed text for a staging debug session.
_HEALTH_VERBOSE = os.environ.get("HEALTH_VERBOSE", "").strip().lower() in ("1", "true", "yes", "on")


def _public_err(msg):
    """Text that may be shown to a caller. Raw exception messages (library internals, file paths) stay in the pod log unless
    HEALTH_VERBOSE=true; used by every unauthenticated / client-facing error that used to echo them."""
    if msg is None:
        return None
    return str(msg)[:300] if _HEALTH_VERBOSE else "details are in the server log (set HEALTH_VERBOSE=true to show them here)"


# ======================================================================================================================
# [RULE 4] NON-BLOCKING MONITORING -- latency, sliding windows and PSI drift run AFTER the response, never inside it.
# check_rate_limit() (every prediction endpoint depends on it) stamps the start time and queues _observe_request() as a FastAPI
# BackgroundTask: Starlette runs it once the response has been sent. The request path therefore pays only for one perf_counter()
# call and one list append -- no window copy, no histogram, no PSI. The windows are fixed-size deques (DRIFT_WINDOW_SIZE, default 200).
# ======================================================================================================================
def _env_float(name, default):
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return float(default)


_DRIFT_WINDOW_SIZE = max(10, _env_int("DRIFT_WINDOW_SIZE", 200))
_DRIFT_MIN_WINDOW = max(10, min(_DRIFT_WINDOW_SIZE, _env_int("DRIFT_MIN_WINDOW", 100)))    # PSI on fewer rows is noise
_DRIFT_EVAL_EVERY = max(1, _env_int("DRIFT_EVAL_EVERY", max(1, _DRIFT_WINDOW_SIZE // 4)))  # PSI recomputed at most once per N rows
_DRIFT_PSI_THRESHOLD = _env_float("DRIFT_PSI_THRESHOLD", 0.2)
_LOG_LATENCY = os.environ.get("LOG_LATENCY", "").strip().lower() in ("1", "true", "yes", "on")

_monitor_lock = threading.Lock()
_latency_window = collections.deque(maxlen=_DRIFT_WINDOW_SIZE)     # seconds, newest last
_drift_rows = collections.deque(maxlen=_DRIFT_WINDOW_SIZE)         # preprocessed feature rows (tabular-style models only)
_monitor_counters = {"observed": 0, "since_eval": 0}
_drift_state = {"drifted": False, "max_psi": None, "worst_feature_index": None, "window_rows": 0, "evaluated_at": None}
_drift_eval_lock = threading.Lock()
_drift_evaluator = [None]    # set by the tabular drift block: callable(2-D array) -> (max_psi, worst_feature_index)


def _evaluate_drift(snapshot):
    """Runs the PSI maths on a snapshot of the window. Background only; one evaluation at a time (a busy evaluator is skipped)."""
    _ev = _drift_evaluator[0]
    if _ev is None or not _drift_eval_lock.acquire(blocking=False):
        return
    try:
        _arr = np.asarray(snapshot, dtype=np.float64)
        _max_psi, _worst = _ev(_arr)
        with _monitor_lock:
            _drift_state.update(drifted=bool(_max_psi > _DRIFT_PSI_THRESHOLD), max_psi=round(float(_max_psi), 4),
                                worst_feature_index=int(_worst), window_rows=int(_arr.shape[0]), evaluated_at=time.time())
    except Exception as _e:  # noqa: BLE001 -- monitoring must never affect serving
        print("[Monitor] drift evaluation failed (ignored): " + type(_e).__name__ + ": " + str(_e)[:200])
    finally:
        _drift_eval_lock.release()


def _record_observation(started, row=None):
    """BACKGROUND work for one served request: latency into the sliding window, the feature row into the drift window, and -- every
    DRIFT_EVAL_EVERY rows once DRIFT_MIN_WINDOW rows exist -- a PSI evaluation."""
    try:
        _latency = max(0.0, time.perf_counter() - started) if started is not None else None
        if row is not None:
            row = np.asarray(row, dtype=np.float64).ravel().tolist()
        _snapshot = None
        with _monitor_lock:
            if _latency is not None:
                _latency_window.append(_latency)
            _monitor_counters["observed"] += 1
            if row is not None and _drift_evaluator[0] is not None:
                _drift_rows.append(row)
                _monitor_counters["since_eval"] += 1
                if len(_drift_rows) >= _DRIFT_MIN_WINDOW and _monitor_counters["since_eval"] >= _DRIFT_EVAL_EVERY:
                    _monitor_counters["since_eval"] = 0
                    _snapshot = list(_drift_rows)
        if _LOG_LATENCY and _latency is not None:
            print("[Latency] %.2f ms" % (_latency * 1000.0))
        if _snapshot is not None:
            _evaluate_drift(_snapshot)
    except Exception as _e:  # noqa: BLE001
        print("[Monitor] observation failed (ignored): " + type(_e).__name__ + ": " + str(_e)[:200])


def _observe_request(request):
    """Background task body: pick up what the request path left on request.state and record it."""
    _st = getattr(request, "state", None)
    _record_observation(getattr(_st, "monitor_t0", None), getattr(_st, "monitor_row", None))


def _monitoring_snapshot():
    with _monitor_lock:
        _lat = sorted(_latency_window)
        _observed = _monitor_counters["observed"]
        _drift = dict(_drift_state)
    def _pct(p):
        return round(_lat[min(len(_lat) - 1, int(p * len(_lat)))] * 1000.0, 3) if _lat else None
    _names = None
    _rec = globals().get("_recipe")
    if isinstance(_rec, dict) and _drift.get("worst_feature_index") is not None:
        _fn = _rec.get("feature_names") or []
        if 0 <= _drift["worst_feature_index"] < len(_fn):
            _names = _fn[_drift["worst_feature_index"]]
    _drift["worst_feature"] = _names
    _drift.update(monitoring_active=_drift_evaluator[0] is not None, psi_threshold=_DRIFT_PSI_THRESHOLD, min_window=_DRIFT_MIN_WINDOW)
    return {"window_size": _DRIFT_WINDOW_SIZE, "observations_total": _observed,
            "latency_ms": {"count": len(_lat), "p50": _pct(0.50), "p95": _pct(0.95), "max": round(_lat[-1] * 1000.0, 3) if _lat else None},
            "drift": _drift}


# ======================================================================================================================
# [RULE 3] SAFE ONNX + LARGE-WEIGHT LOADING -- companion-file (.onnx.data / sharded weights) resolution that never crashes the import.
# ======================================================================================================================
_ORT_PROVIDERS_ENV = [p.strip() for p in os.environ.get("ORT_PROVIDERS", "CPUExecutionProvider").split(",") if p.strip()]


def _onnx_external_names(model_path):
    """File names the ONNX graph asks for as external data (e.g. 'model.onnx.data'). They are plain strings inside the protobuf, so a
    bounded byte scan finds them without the `onnx` package. Only used on the rare repair path."""
    try:
        if os.path.getsize(model_path) > 256 * 1024 * 1024:
            return []
        with open(model_path, "rb") as _f:
            _blob = _f.read()
        _names = {m.decode("ascii", "ignore") for m in re.findall(rb"[A-Za-z0-9_.\-]{1,200}\.(?:onnx\.data|onnx_data|data)(?![A-Za-z0-9_])", _blob)}
        return sorted(n for n in _names if "/" not in n)
    except OSError:
        return []


def _stage_onnx(model_path, data_src, needed_name, mode):
    """Writable staging directory (TMPDIR) holding the model and its external data under the name the graph expects -- for a read-only
    root filesystem (the Kubernetes default here) where nothing can be repaired next to the model. mode 'link' symlinks both files
    (no extra disk); mode 'copy' copies them (when the runtime refuses symlinked external data)."""
    _stage = tempfile.mkdtemp(prefix="onnx_stage_")
    _sm, _sd = os.path.join(_stage, os.path.basename(model_path)), os.path.join(_stage, needed_name)
    try:
        if mode == "link":
            os.symlink(os.path.abspath(model_path), _sm)
            os.symlink(os.path.abspath(data_src), _sd)
        else:
            _need = os.path.getsize(model_path) + os.path.getsize(data_src)
            if shutil.disk_usage(_stage).free < _need * 1.1:
                raise OSError("not enough free space in the staging directory")
            shutil.copyfile(model_path, _sm)
            shutil.copyfile(data_src, _sd)
    except OSError:
        shutil.rmtree(_stage, ignore_errors=True)
        raise
    return _sm


def _load_onnx_session(ort_module, model_path):
    """Returns (session, None) or (None, reason) and NEVER raises, so a missing / renamed / unreadable ONNX file or companion can no
    longer crash the import (CrashLoopBackOff before uvicorn binds a port). Steps: (1) load as shipped; (2) when that fails because the
    external-data companion has a different name than the graph asks for ('rnn_model_onnx.data' vs 'rnn_model.onnx.data'), and exactly one
    other *.data / *.onnx_data file sits next to the model, give it the expected name -- in place (hard link, then copy) when the
    directory is writable, otherwise through a staging directory in TMPDIR (symlinks, then copies). Zero or several candidates are never
    guessed between."""
    if ort_module is None:
        return None, "onnxruntime is not installed in this image"
    if not (model_path and os.path.isfile(model_path)):
        return None, "ONNX model file not found: " + os.path.basename(str(model_path))
    try:
        _avail = ort_module.get_available_providers()
    except Exception:  # noqa: BLE001
        _avail = ["CPUExecutionProvider"]
    _providers = [p for p in _ORT_PROVIDERS_ENV if p in _avail] or ["CPUExecutionProvider"]

    def _try(path):
        try:
            return ort_module.InferenceSession(path, providers=_providers), None
        except Exception as _e:  # noqa: BLE001
            return None, type(_e).__name__ + ": " + str(_e)[:300]

    _sess, _err = _try(model_path)
    if _sess is not None:
        return _sess, None
    _errors = [_err]
    _dir = os.path.dirname(model_path)
    _wanted = _onnx_external_names(model_path) or [os.path.basename(model_path) + ".data"]
    if len(_wanted) != 1:
        return None, _errors[0] + " | external-data repair skipped: the graph references %d data files" % len(_wanted)
    _needed = _wanted[0]
    _needed_path = os.path.join(_dir, _needed)
    if os.path.isfile(_needed_path):
        return None, _errors[0]            # the companion is there under the right name: the failure is something else
    _cands = sorted(set(glob.glob(os.path.join(_dir, "*.data")) + glob.glob(os.path.join(_dir, "*.onnx_data"))))
    if len(_cands) != 1:
        return None, _errors[0] + " | external-data repair skipped: %d candidate file(s) next to the model" % len(_cands)
    _src = _cands[0]
    for _how in ("hardlink", "copy"):                       # 1) repair in place (writable filesystem)
        try:
            if _how == "hardlink":
                os.link(_src, _needed_path)
            else:
                shutil.copyfile(_src, _needed_path)
        except OSError:
            continue
        _sess, _err = _try(model_path)
        if _sess is not None:
            print("[Startup] Self-heal: ONNX external-data file '%s' provided as '%s' (%s)" % (os.path.basename(_src), _needed, _how))
            return _sess, None
        _errors.append(_err)
        try:
            os.remove(_needed_path)
        except OSError:
            pass
    for _mode in ("link", "copy"):                           # 2) read-only filesystem -> stage in TMPDIR
        try:
            _staged = _stage_onnx(model_path, _src, _needed, _mode)
        except OSError as _e:
            _errors.append("staging (%s) failed: %s" % (_mode, str(_e)[:120]))
            continue
        _sess, _err = _try(_staged)
        if _sess is not None:
            print("[Startup] Self-heal: ONNX model staged in %s with '%s' as '%s' (%s)" % (os.path.dirname(_staged), os.path.basename(_src), _needed, _mode))
            return _sess, None
        _errors.append(_err)
        shutil.rmtree(os.path.dirname(_staged), ignore_errors=True)
    return None, " | ".join(e for e in _errors if e)[:700]


def _check_weight_dir(path):
    """Problems (list of strings; empty = fine) with a local transformers / peft / sentence-transformers weights directory: no weight
    file at all, or a sharded checkpoint whose index lists shard files that are missing. No weight file is opened here."""
    if not os.path.isdir(path):
        return ["directory not found: " + os.path.basename(str(path))]
    _names = os.listdir(path)
    _probs = []
    if not [n for n in _names if n.endswith((".safetensors", ".bin", ".pt", ".pth"))]:
        _probs.append("no weight file (*.safetensors / *.bin) in " + os.path.basename(str(path)))
    for _n in _names:
        if _n.endswith(".index.json"):
            try:
                with open(os.path.join(path, _n), "r", encoding="utf-8") as _f:
                    _wm = json.load(_f).get("weight_map", {})
            except (OSError, ValueError, AttributeError):
                _probs.append("unreadable shard index " + _n)
                continue
            _missing = sorted({v for v in _wm.values() if isinstance(v, str) and not os.path.isfile(os.path.join(path, v))})
            if _missing:
                _probs.append("shard file(s) listed in %s are missing: %s" % (_n, ", ".join(_missing[:5])))
    return _probs


def _hf_safe_kwargs(path):
    """use_safetensors=True whenever the local directory ships *.safetensors, so a pickle-based *.bin next to it is never chosen."""
    try:
        if os.path.isdir(path) and any(n.endswith(".safetensors") for n in os.listdir(path)):
            return {"use_safetensors": True}
    except OSError:
        pass
    return {}



# ---- API-key authentication -------------------------------------------
# SECURITY FIX: every prediction endpoint used to have NO
# authentication at all -- auth.py already implemented APIKeyStore
# (salted HMAC-SHA256 key hashing, never plaintext) and even shipped a
# FASTAPI_AUTH_DEPENDENCY_SNIPPET meant to be wired into this file, but
# generate_app_py() never actually called it, so every generated app.py
# served predictions to anyone who could reach the port. This closes
# that gap without pulling in auth.py's file-locking machinery (that
# module's write-path concurrency guarantees matter for issuing/revoking
# keys, not for this read-only verification at request time): this file
# reads api_keys.json directly and verifies the same salted-hash format
# APIKeyStore.create_key() writes.
#
# Provisioning a key (run once, from the bundle folder -- create_api_key.py ships with the bundle):
#   python create_api_key.py --owner my-service
#   # -> save the printed key now; it is never recoverable from api_keys.json again
#
# Callers then send it as:  -H "X-API-Key: <raw_key>"
#
# REQUIRE_AUTH is tri-state (true / false / auto) -- see the block below.
# [AUTH FALLBACK FIX] REQUIRE_AUTH is now tri-state instead of "true unless exactly 'false'":
#   REQUIRE_AUTH=true  (or 1/yes/on)  -> always enforce. Missing api_keys.json => clear 503 (server misconfigured),
#                                        not a confusing 401 for every caller.
#   REQUIRE_AUTH=false (or 0/no/off)  -> never enforce (local / staging).
#   unset or "auto"                   -> enforce when api_keys.json exists and holds at least one key; if it does
#                                        not exist, fall back to open access with a loud startup warning -- EXCEPT
#                                        when APP_ENV=production, which stays fail-closed.
# /health always reports the effective value as "auth_enforced" so the mode is never a surprise.
_REQUIRE_AUTH_RAW = os.environ.get("REQUIRE_AUTH", "auto").strip().lower() or "auto"
_APP_ENV = os.environ.get("APP_ENV", "").strip().lower()


# [RULE 2] SECRET SOURCES + GRACEFUL FAILURE. The key store is read from a MOUNTED FILE (k8s Secret volume / `docker run -v`, pointed at by
# API_KEYS_PATH) or, when no file exists, from the API_KEYS_JSON ENVIRONMENT VARIABLE (the same JSON as api_keys.json, e.g. a k8s Secret
# exposed with secretKeyRef). Nothing is ever baked into the image. If authentication is required and neither source yields a valid
# key store, the app does NOT crash: it logs a StartupError, keeps running, answers 503 on the prediction endpoints and reports
# auth_ready=false (HTTP 503) on /health until a key store is provided.
class StartupError(RuntimeError):
    """A mandatory runtime secret is missing. Created and LOGGED at start-up (see _startup_auth_check), never raised at import."""


_AUTH_STORE_MSG = "Authentication enabled but no valid key-store or env found at runtime."
_API_KEYS_ENV_RAW = os.environ.get("API_KEYS_JSON", "").strip()
_env_keys_cache = [None]


def _keys_from_env():
    """Key dict parsed from API_KEYS_JSON (empty when unset). Accepts the api_keys.json layout (an object with a "keys" object) or a
    bare object mapping key ids to entries. The error text never contains the variable's content."""
    if not _API_KEYS_ENV_RAW:
        return {}
    if _env_keys_cache[0] is None:
        try:
            _data = json.loads(_API_KEYS_ENV_RAW)
        except ValueError:
            raise ValueError("API_KEYS_JSON is not valid JSON")
        _keys = _data.get("keys", _data) if isinstance(_data, dict) else None
        if not isinstance(_keys, dict):
            raise ValueError("API_KEYS_JSON has no valid 'keys' object")
        _env_keys_cache[0] = _keys
    return _env_keys_cache[0]


def _api_keys_file_has_keys():
    if not (API_KEYS_PATH and os.path.isfile(API_KEYS_PATH)):
        if _API_KEYS_ENV_RAW:
            try:
                return bool(_keys_from_env())
            except ValueError:
                print("[Startup] WARNING: API_KEYS_JSON is set but is not valid JSON -- authentication stays ENFORCED and every "
                      "request gets 503 until it is fixed.")
                return True
        return False
    try:
        with open(API_KEYS_PATH, "r", encoding="utf-8") as f:
            return bool(json.load(f).get("keys"))
    except (OSError, ValueError, AttributeError):
        # [CORRUPT api_keys.json FIX] a file that EXISTS but cannot be parsed must never silently switch authentication
        # off: treat it as "keys configured" so auth stays enforced (require_api_key then answers a clear 503).
        print("[Startup] WARNING: " + str(API_KEYS_PATH) + " exists but is unreadable / not valid JSON -- authentication "
              "stays ENFORCED and every request gets 503 until the file is fixed or re-provisioned.")
        return True


def _resolve_require_auth():
    if _REQUIRE_AUTH_RAW in ("false", "0", "no", "off"):
        return False
    if _REQUIRE_AUTH_RAW in ("true", "1", "yes", "on"):
        return True
    if _api_keys_file_has_keys():
        return True
    if _APP_ENV in ("production", "prod"):
        return True
    print("[Startup] WARNING: no api_keys.json (or no keys in it) found at "
          + (API_KEYS_PATH or "<bundle dir>/api_keys.json")
          + " -- running with authentication DISABLED. Set REQUIRE_AUTH=true and provision a key before exposing "
            "this service beyond local/staging use, or set APP_ENV=production to refuse to start open.")
    return False


REQUIRE_AUTH = _resolve_require_auth()
if not REQUIRE_AUTH and _APP_ENV in ("production", "prod") and _REQUIRE_AUTH_RAW in ("false", "0", "no", "off"):
    print("[Startup] WARNING: APP_ENV=production with REQUIRE_AUTH=false -- the prediction endpoints are OPEN to every caller. "
          "Only do this behind a gateway that authenticates requests.")


# [KEY-FILE CACHE] api_keys.json used to be opened + parsed on EVERY request -- including every unauthenticated guess, so a flood of bad
# keys was a cheap disk/CPU DoS. The parsed file is now cached and re-read only when its (mtime, size) changes, so a rotated / revoked key
# (or a k8s Secret update, which swaps the file) still takes effect on the next request.
_api_keys_cache = [None, None]   # [(mtime_ns, size), parsed keys dict]
_api_keys_cache_lock = threading.Lock()


def _load_api_keys():
    if not (API_KEYS_PATH and os.path.isfile(API_KEYS_PATH)):
        return _keys_from_env()          # no mounted file: the API_KEYS_JSON environment variable (or {} when unset)
    try:
        _st = os.stat(API_KEYS_PATH)
        _sig = (_st.st_mtime_ns, _st.st_size)
        with _api_keys_cache_lock:
            if _api_keys_cache[0] == _sig and _api_keys_cache[1] is not None:
                return _api_keys_cache[1]
        with open(API_KEYS_PATH, "r", encoding="utf-8") as f:
            keys = json.load(f).get("keys", {})
    except (OSError, ValueError, AttributeError) as e:
        raise ValueError("api_keys.json is unreadable or not valid JSON: %s" % e)
    if not isinstance(keys, dict):
        raise ValueError("api_keys.json has no valid 'keys' object")
    with _api_keys_cache_lock:
        _api_keys_cache[0], _api_keys_cache[1] = _sig, keys
    return keys


_PREDICT_ROLES = frozenset(r.strip().lower() for r in os.environ.get("PREDICT_ROLES", "reader,predictor,admin").split(",") if r.strip())

# [BRUTE-FORCE / DoS GUARD] failed authentications used to be rejected BEFORE the rate limiter ever ran, so nothing throttled guessing.
# Each client IP may now fail AUTH_FAIL_LIMIT_PER_MINUTE (default 20) times a minute; further failures get 429 (and Retry-After) instead of
# 401 until the window clears (0 disables). Only 401s count -- a valid key with the wrong role (403) or a server-side problem (503) is not
# the caller guessing. A VALID key is never blocked by this guard: behind a proxy several clients may share one IP, and an attacker must
# not be able to lock the legitimate ones out by failing on purpose.
_AUTH_FAIL_LIMIT = _env_int("AUTH_FAIL_LIMIT_PER_MINUTE", 20)
_auth_fail_lock = threading.Lock()
_auth_fail_windows = {}   # client ip -> collections.deque of failure timestamps within the last 60 s
_DUMMY_SALT = "0" * 32


def _auth_fail_record(ip):
    """Records one failed attempt; returns True when this IP is now over its failure budget."""
    if _AUTH_FAIL_LIMIT <= 0:
        return False
    now = time.time()
    with _auth_fail_lock:
        if len(_auth_fail_windows) > 50000:
            for _k in [k for k, b in _auth_fail_windows.items() if not b or b[-1] < now - 60.0]:
                del _auth_fail_windows[_k]
            if len(_auth_fail_windows) > 50000:
                _auth_fail_windows.clear()      # attacker-controlled keys: reset rather than grow without bound
        bucket = _auth_fail_windows.setdefault(ip, collections.deque())
        while bucket and bucket[0] < now - 60.0:
            bucket.popleft()
        bucket.append(now)
        return len(bucket) > _AUTH_FAIL_LIMIT


def _verify_api_key(x_api_key):
    if not x_api_key:
        raise HTTPException(401, "Missing X-API-Key header.")
    key_id, _sep, raw_key = str(x_api_key).partition(".")
    try:
        entry = _load_api_keys().get(key_id) if _sep else None
    except ValueError as e:
        # the reason (parser message) goes to the pod log, never to an unauthenticated caller
        print("[Auth] api_keys.json cannot be read: " + str(e))
        raise HTTPException(503, "Authentication is enabled but the key store cannot be read. Check the server log.")
    # [UNIFORM FAILURE] unknown id, malformed key, revoked key and wrong secret all give the SAME 401 text and do the SAME work (one
    # HMAC, against a dummy salt when the id does not exist), so neither the message nor the response time tells a caller which key ids exist.
    _known = isinstance(entry, dict)
    _salt = str(entry.get("salt")) if _known and entry.get("salt") is not None else _DUMMY_SALT
    expected_hash = hmac.new(_salt.encode("utf-8"), (raw_key if _sep else str(x_api_key)).encode("utf-8"), hashlib.sha256).hexdigest()
    try:
        hash_ok = hmac.compare_digest(expected_hash, str(entry.get("hash")) if _known else "0" * 64)
    except (TypeError, ValueError):
        hash_ok = False
    if not (_known and hash_ok and not entry.get("revoked")):
        raise HTTPException(401, "Invalid API key.")
    try:
        _expired = entry.get("expires_at") is not None and time.time() > float(entry["expires_at"])
    except (TypeError, ValueError):
        _expired = True
    if _expired:
        raise HTTPException(401, "API key expired.")
    # [ROLE ENFORCEMENT] the role stored in api_keys.json used to be recorded for audit only: ANY valid key could call the endpoints.
    # Only roles listed in PREDICT_ROLES (default reader,predictor,admin) may score; a key with any other role (e.g. "disabled",
    # "billing") gets 403. With auth OFF the caller is "anonymous" (never "admin").
    _role = str(entry.get("role") or "").strip().lower()
    if _role not in _PREDICT_ROLES:
        raise HTTPException(403, "API key role '" + _role[:30] + "' is not allowed to call the prediction endpoints.")
    return {"key_id": key_id, "owner": entry.get("owner"), "role": _role}


def _auth_store_ok():
    """True when at least one key can be read from the mounted file or from API_KEYS_JSON."""
    try:
        return bool(_load_api_keys())
    except ValueError:
        return False


def _auth_ready():
    """Authentication is either not required, or its key store is present and valid (re-checked on every call: cheap, cached by mtime)."""
    return (not REQUIRE_AUTH) or _auth_store_ok()


def _startup_auth_check():
    """[RULE 2] Logs a StartupError -- and returns it -- when auth is required but no valid key store exists. Never raises."""
    if not REQUIRE_AUTH or _auth_store_ok():
        return None
    _err = StartupError(_AUTH_STORE_MSG)
    print("[StartupError] " + str(_err))
    print("[StartupError] Looked for api_keys.json at " + (API_KEYS_PATH or "<bundle dir>/api_keys.json")
          + (" (API_KEYS_PATH=" + _API_KEYS_PATH_ENV + ")" if _API_KEYS_PATH_ENV else "") + " and for the API_KEYS_JSON environment variable. "
          "The service keeps running: prediction endpoints answer 503 and /health reports auth_ready=false until a key store is mounted "
          "(Kubernetes Secret volume / docker -v) or API_KEYS_JSON is set.")
    return _err


def require_api_key(x_api_key: str = Header(default=None), request: Request = None):
    """FastAPI dependency -- add `identity: dict = Depends(require_api_key)`
    to any endpoint that must be authenticated."""
    if not REQUIRE_AUTH:
        return {"key_id": None, "owner": "anonymous", "role": "anonymous"}
    if not ((API_KEYS_PATH and os.path.isfile(API_KEYS_PATH)) or _API_KEYS_ENV_RAW):
        raise HTTPException(503, _AUTH_STORE_MSG)
    try:
        return _verify_api_key(x_api_key)
    except HTTPException as _e:
        if _e.status_code == 401 and _auth_fail_record(_client_ip(request) if request is not None else "unknown"):
            raise HTTPException(429, "Too many failed authentication attempts. Retry later.", headers={"Retry-After": "60"})
        raise


_AUTH_STARTUP_ERROR = _startup_auth_check()

# ---- Rate limiting (per API key / per IP) -------------------------------
# GAP FIX: nothing in the served API throttled request volume -- one
# noisy or abusive client could exhaust the process. This adds an
# in-memory sliding-window limiter keyed by the authenticated key_id
# (falls back to caller IP when REQUIRE_AUTH=false), so a single caller
# can't starve everyone else sharing this process.
# LIMITATION, stated plainly rather than silently ignored (the shipped k8s-ingress.yaml adds a cluster-wide limit at the ingress to cover it):
# the window is per-process. Behind multiple uvicorn/gunicorn workers or replicas, each
# process throttles independently, so the effective ceiling is
# RATE_LIMIT_PER_MINUTE * worker_count, not RATE_LIMIT_PER_MINUTE. For a
# multi-process deployment, swap _rate_limit_windows for a shared store
# (e.g. Redis INCR + EXPIRE) behind the same check_rate_limit() interface.
RATE_LIMIT_PER_MINUTE = _env_int("RATE_LIMIT_PER_MINUTE", 60)
_rate_limit_lock = threading.Lock()
_rate_limit_windows = {}  # caller key -> collections.deque of timestamps within the last 60s (popleft is O(1); list.pop(0) was O(n))
_rate_limit_last_purge = [0.0]
_RATE_LIMIT_MAX_BUCKETS = 50000   # hard cap on distinct callers kept in memory (purged early when exceeded)
# [PROXY-AWARE IP] behind an ingress / load balancer request.client.host is the PROXY's address, so with auth off every caller shared one
# bucket. TRUSTED_PROXY_HOPS=N (default 0 = ignore X-Forwarded-For, spoof-proof) takes the N-th address from the RIGHT of X-Forwarded-For,
# i.e. the one written by your own outermost trusted proxy. Set it to 1 behind a single ingress controller.
_TRUSTED_PROXY_HOPS = _env_int("TRUSTED_PROXY_HOPS", 0)


def _client_ip(request: Request) -> str:
    if _TRUSTED_PROXY_HOPS > 0:
        _xff = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(_xff) >= _TRUSTED_PROXY_HOPS:
            return _xff[-_TRUSTED_PROXY_HOPS][:64]
    return request.client.host if request.client else "unknown"


def _rate_limit_caller_key(identity: dict, request: Request) -> str:
    if identity.get("key_id"):
        return f"key:{identity['key_id']}"
    return f"ip:{_client_ip(request)}"


def _rate_limit_check(request, identity):
    """The rate limiter proper (see check_rate_limit). Set RATE_LIMIT_PER_MINUTE=0 to disable throttling entirely."""
    if RATE_LIMIT_PER_MINUTE <= 0:
        return identity
    caller_key = _rate_limit_caller_key(identity, request)
    now = time.time()
    window_start = now - 60.0
    with _rate_limit_lock:
        # [MEMORY FIX] with auth off every client IP gets its own bucket and nothing ever removed them -> unbounded growth.
        # Once a minute, drop buckets whose newest request is older than the window.
        if now - _rate_limit_last_purge[0] > 60.0 or len(_rate_limit_windows) > _RATE_LIMIT_MAX_BUCKETS:
            _rate_limit_last_purge[0] = now
            for _k in [k for k, b in _rate_limit_windows.items() if not b or b[-1] < window_start]:
                del _rate_limit_windows[_k]
        bucket = _rate_limit_windows.get(caller_key)
        if bucket is None:
            bucket = _rate_limit_windows[caller_key] = collections.deque()
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_PER_MINUTE:
            retry_after = max(1, int(bucket[0] + 60.0 - now))
            raise HTTPException(
                429,
                f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE} requests/min). Retry later.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)
    return identity


def check_rate_limit(request: Request, identity: dict = Depends(require_api_key), background_tasks: BackgroundTasks = None):
    """FastAPI dependency -- use in place of `Depends(require_api_key)` on any endpoint that should be both authenticated AND
    rate-limited (it depends on require_api_key itself, so auth still runs first and a 401 still takes priority over a 429).
    [RULE 4] It also stamps the request start time and queues the monitor (latency window + drift) as a BackgroundTask, which runs
    AFTER the response has been sent -- the request path pays for one perf_counter() call."""
    _rate_limit_check(request, identity)
    _st = getattr(request, "state", None)
    if _st is not None:
        _st.monitor_t0 = time.perf_counter()
    if background_tasks is not None:
        background_tasks.add_task(_observe_request, request)
    return identity


# ---- Deployability gate: the training-time verdict now reaches RUNTIME ---------------------------------------------------
# Previously app.py never read deployability_gate.json, /health did not show the verdict and a DEMO-ONLY model could be served
# silently. Rules: BLOCKED -> every non-probe endpoint answers 503, in every environment. DEMO-ONLY -> 503 when APP_ENV=production
# unless ALLOW_DEMO_ONLY=true is set explicitly. The verdict is always shown on /health and in the X-Model-Verdict response header.
_GATE_PATH = _resolve_bundle_path("deployability_gate.json", "deployability_gate.json")
_GATE_DATA = _load_json_artifact(_GATE_PATH, "deployability_gate")


def _gate_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _gate_state():
    # dict(verdict, allowed, reason). Evaluated per call so the env switches are honoured without a code change.
    _prod = os.environ.get("APP_ENV", "").strip().lower() in ("production", "prod")
    _allow_demo = _gate_flag("ALLOW_DEMO_ONLY")
    if "deployability_gate" in _ARTIFACT_LOAD_ERRORS:
        # a gate file that exists but cannot be parsed is never treated as fine in production
        return dict(verdict="UNREADABLE", allowed=not _prod, reason="deployability_gate.json could not be parsed")
    if not isinstance(_GATE_DATA, dict) or not _GATE_DATA.get("verdict"):
        if _gate_flag("REQUIRE_DEPLOYABILITY_GATE"):
            return dict(verdict="MISSING", allowed=False, reason="deployability_gate.json was not shipped with this bundle")
        return dict(verdict="UNVERIFIED", allowed=True, reason="no deployability_gate.json in the bundle")
    _verdict = str(_GATE_DATA.get("verdict")).strip().upper()
    _banner = str(_GATE_DATA.get("banner") or "")
    _reason = (_banner.splitlines() or [""])[0][:300]
    if _verdict == "BLOCKED":
        return dict(verdict=_verdict, allowed=False, reason=_reason or "model failed the deployability gate")
    if _verdict == "DEMO-ONLY":
        if _prod and not _allow_demo:
            return dict(verdict=_verdict, allowed=False,
                        reason=(_reason or "demo-only model") + " | production serving is refused unless ALLOW_DEMO_ONLY=true")
        return dict(verdict=_verdict, allowed=True, reason=_reason)
    return dict(verdict=_verdict, allowed=True, reason=_reason)


_GATE_EXEMPT_PATHS = ("/health", "/healthz")


class _DeployGateMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        _st = _gate_state()
        _verdict_hdr = (b"x-model-verdict", str(_st["verdict"]).encode("latin-1", "replace"))

        async def _send_with_verdict(message):
            if message["type"] == "http.response.start":
                _h = [h for h in (message.get("headers") or []) if h[0].lower() != b"x-model-verdict"]
                _h.append(_verdict_hdr)
                message = dict(message)
                message["headers"] = _h
            await send(message)

        if (not _st["allowed"]) and scope.get("path", "") not in _GATE_EXEMPT_PATHS:
            _body = json.dumps(dict(detail="Model is not cleared for serving: deployability verdict " + str(_st["verdict"]) + ".",
                                    verdict=_st["verdict"], reason=_st["reason"])).encode("utf-8")
            await _send_with_verdict(dict(type="http.response.start", status=503,
                                          headers=[(b"content-type", b"application/json"),
                                                   (b"content-length", str(len(_body)).encode("ascii"))]))
            await _send_with_verdict(dict(type="http.response.body", body=_body))
            return
        await self.app(scope, receive, _send_with_verdict)


app.add_middleware(_DeployGateMiddleware)


try:
    import onnxruntime as ort
except ImportError:
    ort = None

ONNX_MODEL_PATH = _resolve_bundle_path("text_model.onnx", "*.onnx")

# [RULE 3] the session is created by _load_onnx_session() (core block): safe try/except, external-data (.onnx.data) name repair that also
# works on a read-only root filesystem, explicit providers. It never raises -- a bad model file leaves _session None and /health reports it.
_session = None
_session_load_error = None
if ONNX_MODEL_PATH and os.path.isfile(ONNX_MODEL_PATH):
    _session, _session_load_error = _load_onnx_session(ort, ONNX_MODEL_PATH)
    if _session_load_error:
        print("[Startup] WARNING: failed to load ONNX model " + os.path.basename(ONNX_MODEL_PATH) + ": " + _session_load_error)


TFIDF_VOCAB_JSON_PATH = _resolve_bundle_path("tfidf_vocab.json", "tfidf_vocab.json")
TEXT_MODEL_JSON_PATH = _resolve_bundle_path("text_model.json", "text_model.json")

# ---- NLP: plain-JSON TF-IDF vocabulary + text-classifier weights ----
# BOTH are plain JSON (see nlp_tasks.save_tfidf_vocabulary /
# save_text_model_weights) -- no pickle/joblib. TfidfVectorizer is
# reconstructed here (scikit-learn is a lightweight CPU-only dependency,
# not a deep-learning/GPU one) so tokenization/ngrams/stopwords/idf
# weighting exactly match training; the actual classifier scoring below
# is pure NumPy against the JSON weights, matching every other branch's
# serving-time contract in this file.
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _nlp_preprocess_text(text):
    """Same as the training pipeline's nlp_preprocess_text: strip HTML tags, then lower-case. Only used when tfidf_vocab.json says
    "strip_html": true and no "clean_version" (bundles trained before the v2 cleaner keep this behaviour)."""
    return _HTML_TAG_RE.sub(" ", text).lower()


# [NLP TEXT-CLEANING v2] byte-for-byte the same source the training pipeline exec()s (see _NLP_CLEAN_V2_CODE there): Unicode NFKC +
# casefold, HTML/URL/e-mail removal, Latin accent folding, elongation squeeze, CJK/Thai character splitting, punctuation -> space
# (letters + combining vowel signs + digits + emoji kept). Used when tfidf_vocab.json says "clean_version": 2.

_NLP_V2_TAG_RE = re.compile(r"<[^>]+>")
_NLP_V2_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_NLP_V2_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_NLP_V2_APOS_RE = re.compile("(?<=\\w)['\u2019\u02bc\u00b4](?=\\w)")
_NLP_V2_ACCENT_RE = re.compile("(?<=[a-z])[\u0300-\u036f]+")
_NLP_V2_REPEAT_RE = re.compile(r"([^\W\d_])\1\1+")
_NLP_V2_NOSPACE_RE = re.compile("([\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u0e00-\u0e7f])")
_NLP_V2_WS_RE = re.compile(r"\s+")
_NLP_V2_TABLE = []


def _nlp_v2_table():
    if not _NLP_V2_TABLE:
        import sys as _sys
        import unicodedata as _ud
        tbl = dict()
        for cp in range(_sys.maxunicode + 1):
            ch = chr(cp)
            cat = _ud.category(ch)
            if cat == "So":
                tbl[cp] = " " + ch + " "
            elif cat[0] in "PSZ" or cat in ("Cc", "Cf", "Cs", "Co") or ch == "_":
                tbl[cp] = " "
        for cp in range(0xFE00, 0xFE10):
            tbl[cp] = ""
        _NLP_V2_TABLE.append(tbl)
    return _NLP_V2_TABLE[0]


def nlp_clean_text_v2(text):
    import html as _html
    import unicodedata as _ud
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    t = _html.unescape(t)
    t = _NLP_V2_TAG_RE.sub(" ", t)
    t = _NLP_V2_URL_RE.sub(" ", t)
    t = _NLP_V2_EMAIL_RE.sub(" ", t)
    t = _ud.normalize("NFKC", t).casefold()
    t = _ud.normalize("NFD", t)
    t = _NLP_V2_ACCENT_RE.sub("", t)
    t = _ud.normalize("NFC", t)
    t = _NLP_V2_APOS_RE.sub("", t)
    t = _NLP_V2_REPEAT_RE.sub(r"\1\1", t)
    t = _NLP_V2_NOSPACE_RE.sub(r" \1 ", t)
    t = t.translate(_nlp_v2_table())
    return _NLP_V2_WS_RE.sub(" ", t).strip()



# same source the training pipeline exec()s (_NLP_WORD_CHAR_CODE): word n-grams + character n-grams in one vocabulary.

def make_word_char_analyzer(clean_fn, word_ngram_range=(1, 2), char_ngram_range=(2, 5)):
    w_lo, w_hi = int(word_ngram_range[0]), int(word_ngram_range[1])
    c_lo, c_hi = int(char_ngram_range[0]), int(char_ngram_range[1])
    clean = clean_fn if clean_fn is not None else (lambda s: ("" if s is None else str(s)).lower())

    def _analyze(doc):
        toks = clean(doc).split()
        feats = []
        for n in range(w_lo, w_hi + 1):
            if n == 1:
                feats.extend(toks)
            else:
                feats.extend(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
        for tok in toks:
            padded = " " + tok + " "
            size = len(padded)
            for n in range(c_lo, c_hi + 1):
                if n > size:
                    break
                for i in range(size - n + 1):
                    feats.append("c|" + padded[i:i + n])
        return feats
    return _analyze




# ---- shared source: validators + source-marker stripper + serving-time preparation engine (exec'd by the pipeline, pasted into NLP app.py) ----
def _pf_luhn(s):
    d = [int(c) for c in re.sub(r"\D", "", s)]
    if not 13 <= len(d) <= 19 or len(set(d)) == 1:
        return False
    tot = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            if x > 9:
                x -= 9
        tot += x
    return tot % 10 == 0


_PF_VD = ((0,1,2,3,4,5,6,7,8,9),(1,2,3,4,0,6,7,8,9,5),(2,3,4,0,1,7,8,9,5,6),(3,4,0,1,2,8,9,5,6,7),(4,0,1,2,3,9,5,6,7,8),
          (5,9,8,7,6,0,4,3,2,1),(6,5,9,8,7,1,0,4,3,2),(7,6,5,9,8,2,1,0,4,3),(8,7,6,5,9,3,2,1,0,4),(9,8,7,6,5,4,3,2,1,0))
_PF_VP = ((0,1,2,3,4,5,6,7,8,9),(1,5,7,6,2,8,3,0,9,4),(5,8,0,3,7,9,6,1,4,2),(8,9,1,6,0,4,3,5,2,7),(9,4,5,3,1,2,6,8,7,0),
          (4,2,8,6,5,7,3,9,0,1),(2,7,9,3,8,0,6,4,1,5),(7,0,4,6,9,1,3,2,5,8))


def _pf_verhoeff(s):
    d = re.sub(r"\D", "", s)
    if len(d) != 12 or d[0] in "01":
        return False
    c = 0
    for i, ch in enumerate(reversed(d)):
        c = _PF_VD[c][_PF_VP[i % 8][int(ch)]]
    return c == 0


def _pf_iban_ok(s):
    t = re.sub(r"\s", "", s).upper()
    if not 15 <= len(t) <= 34:
        return False
    r = t[4:] + t[:4]
    try:
        return int("".join(str(int(c, 36)) for c in r)) % 97 == 1
    except ValueError:
        return False


def _pf_phone_ok(s):
    digits = re.sub(r"\D", "", s)
    if not 9 <= len(digits) <= 15:
        return False
    if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", s.strip()):
        return False
    if re.search(r"\d\.\d{1,2}(?!\d)", s):          # decimals in a table of numbers are not a phone number
        return False
    if not re.search(r"[-.()+]", s) and not re.fullmatch(r"\d{3} \d{3} \d{4}|\d{4} \d{3} \d{4}|\d{5} \d{5}", s.strip()):
        return False                                   # space-only digit groups ("2019 2020 2021") are not phone numbers
    if max(len(g) for g in re.findall(r"\d+", s)) <= 2 and not s.lstrip().startswith(("+", "(")):
        return False
    return True


def _pf_ip_ok(s):
    try:
        return all(0 <= int(p) <= 255 for p in s.split("."))
    except ValueError:
        return False


_F156_AGENCY = (r"Reuters|Associated Press|AP|AFP|UPI|Bloomberg|CNN|BBC|Fox News|FOX News|NPR|PTI|IANS|Xinhua|TASS|EFE|dpa|Al Jazeera|Sputnik|"
                r"NBC News|ABC News|CBS News|Yahoo News|Newsweek|Getty Images|Agence France-Presse|Press Association|Canadian Press")
_F156_MARKER_PATTERNS = [
    # "NEW YORK (Reuters) -", "WASHINGTON, D.C. (AFP) -": a dateline at the start of the text
    ("dateline", re.compile(r"^\s*[A-Z][A-Za-z.'\u2019\-]*(?:\s+[A-Z][A-Za-z.'\u2019\-]*){0,3}(?:,\s*[A-Za-z.' ]{2,25})?\s*"
                            r"\((?:" + _F156_AGENCY + r"|[A-Z][A-Za-z.&/\- ]{1,24})\)\s*[-\u2013\u2014:]+\s*")),
    ("featured_image", re.compile(r"\b[Ff]eatured\s+[Ii]mage\b(?:\s*(?:[Vv]ia|[Bb]y|[Cc]redit|[Cc]ourtesy of)\b[^.\n]{0,60})?")),
    ("image_credit", re.compile(r"\b(?:[Ii]mage|[Pp]hoto|[Pp]icture|[Vv]ideo|[Ss]creenshot)\s+(?:[Cc]opyright|[Cc]aption|[Cc]redit|[Cc]ourtesy|[Ss]ource|[Vv]ia|[Bb]y)\b[^.\n]{0,80}")),
    ("getty_pic", re.compile(r"(?:\bGetty Images\b|\bpic\.twitter\.com/\S+|\bpic twitter com \S+|\bImage\s*\u00a9\S*)")),
    ("via_credit", re.compile(r"\b[Vv]ia\s+(?:@\w+|[A-Z][\w.&'\-]*(?:\s+[A-Z][\w.&'\-]*){0,2})")),
    ("agency_paren", re.compile(r"\(\s*(?:" + _F156_AGENCY + r")\s*\)")),
]


def f156_strip_source_markers(texts, extra_agencies=None):
    """ Remove publisher / source markers from the TEXT before any vectoriser sees it: the 'CITY (Agency) -' dateline, '(Reuters)',
    'via X', 'featured image', 'image copyright / caption / credit'. Returns (new_texts, report). A text that would become empty is kept as it was."""
    pats = list(_F156_MARKER_PATTERNS)
    extra = [a for a in (extra_agencies or []) if str(a).strip()]
    if extra:
        pats.append(("agency_paren_extra", re.compile(r"\(\s*(?:" + "|".join(re.escape(str(a)) for a in extra) + r")\s*\)")))
    counts = {name: 0 for name, _ in pats}
    out, changed, chars = [], 0, 0
    for t in texts:
        orig = t if isinstance(t, str) else ("" if t is None else str(t))
        s = orig
        for name, rx in pats:
            s2, n = rx.subn(" ", s)
            if n:
                counts[name] += n
                s = s2
        if s != orig:
            s = re.sub(r"\s{2,}", " ", s).strip()
            if not s:
                s = orig
            else:
                changed += 1
                chars += len(orig) - len(s)
        out.append(s)
    n_rows = len(out)
    return out, {"enabled": True, "rows_total": n_rows, "rows_changed": changed, "share_changed": (changed / float(n_rows)) if n_rows else 0.0,
                 "chars_removed": int(chars), "matches_by_pattern": {k: v for k, v in counts.items() if v}}


# ---- serving-time text preparation: the SAME steps training applied before the vectoriser ----------------
# training order: (1) PII / PHI masking (privacy_fairness.text, "[EMAIL]" ...)  (2) source / publisher-marker stripping (nlp_settings.strip_source_markers)
# tfidf_vocab.json["serving_prep"] carries the compiled-rule recipe; nlpsp_prepare_text() replays it. Nothing here is dataset-specific.
_NLPSP_VALIDATORS = dict(_pf_luhn=_pf_luhn, _pf_verhoeff=_pf_verhoeff, _pf_iban_ok=_pf_iban_ok, _pf_phone_ok=_pf_phone_ok, _pf_ip_ok=_pf_ip_ok)
_NLPSP_CACHE = dict()
_NLPSP_DIGIT = re.compile(r"\d")
_NLPSP_NER = dict(loaded=False, nlp=None)


def _nlpsp_sub_factory(label, ok, grp):
    def _sub(m):
        if ok is not None and not ok(m.group(0)):
            return m.group(0)
        if grp:
            s0 = m.start()
            return m.group(0)[:m.start("v") - s0] + "[" + label + "]" + m.group(0)[m.end("v") - s0:]
        return "[" + label + "]"
    return _sub


def _nlpsp_compiled(prep):
    c = _NLPSP_CACHE.get(id(prep))
    if c is not None and c[0] is prep:
        return c[1]
    pii = prep.get("pii_redaction") or dict()
    rules = []
    if pii.get("enabled"):
        for r in (pii.get("rules") or []):
            ok = None
            if r.get("ok"):
                ok = _NLPSP_VALIDATORS.get(r["ok"])
                if ok is None:
                    raise ValueError("serving_prep: unknown validator " + str(r["ok"]))
            rules.append((str(r["label"]), re.compile(r["pattern"], int(r.get("flags") or 0)), r.get("gate"),
                          _nlpsp_sub_factory(str(r["label"]), ok, bool(r.get("group")))))
    mk = prep.get("source_markers") or dict()
    compiled = dict(rules=rules, strip=bool(mk.get("enabled")), extra=list(mk.get("extra_agencies") or []))
    _NLPSP_CACHE[id(prep)] = (prep, compiled)
    return compiled


def nlpsp_redact(text, rules):
    # same loop as PIIRedactor.redact (gates, checksum validators, group replacement)
    t = text
    if not t:
        return t
    has_digit = _NLPSP_DIGIT.search(t) is not None
    has_at = "@" in t
    for label, rx, gate, sub in rules:
        if (gate == "digit" and not has_digit) or (gate == "at" and not has_at):
            continue
        t = rx.sub(sub, t)
    return t


def _nlpsp_ner(prep):
    # spaCy PERSON masking is OPTIONAL at serving: it is used only if training used it AND spaCy + the model are installed here
    pii = prep.get("pii_redaction") or dict()
    if not pii.get("ner_used_in_training"):
        return None
    if not _NLPSP_NER["loaded"]:
        _NLPSP_NER["loaded"] = True
        try:
            import spacy
            _NLPSP_NER["nlp"] = spacy.load(str(pii.get("ner_model") or "en_core_web_sm"), disable=["parser", "lemmatizer", "attribute_ruler", "tagger"])
        except Exception:
            _NLPSP_NER["nlp"] = None
    return _NLPSP_NER["nlp"]


def _nlpsp_apply_ner(nlp, t, max_chars):
    doc = nlp(t[:max_chars] if max_chars else t)
    ents = [e for e in doc.ents if e.label_ == "PERSON" and e.text.strip() and not e.text.startswith("[")]
    for e in sorted(ents, key=lambda e: e.start_char, reverse=True):
        t = t[:e.start_char] + "[PERSON]" + t[e.end_char:]
    return t


def nlpsp_prepare_text(text, prep, use_ner=True):
    t = text if isinstance(text, str) else ("" if text is None else str(text))
    c = _nlpsp_compiled(prep)
    if c["rules"]:
        t = nlpsp_redact(t, c["rules"])
        if use_ner:
            nlp = _nlpsp_ner(prep)
            if nlp is not None:
                t = _nlpsp_apply_ner(nlp, t, int((prep.get("pii_redaction") or dict()).get("ner_max_chars") or 0))
    if c["strip"]:
        t = f156_strip_source_markers([t], c["extra"] or None)[0][0]
    return t


def nlpsp_status(prep):
    pii = prep.get("pii_redaction") or dict()
    mk = prep.get("source_markers") or dict()
    s = "serving text preparation (same as training): PII masking " + (str(len(pii.get("rules") or [])) + " rule(s)" if pii.get("enabled") else "OFF") + \
        ", source-marker stripping " + ("ON" if mk.get("enabled") else "OFF") + "."
    if pii.get("enabled") and pii.get("ner_used_in_training") and _nlpsp_ner(prep) is None:
        s += (" WARNING: training also masked PERSON names with spaCy NER; spaCy / " + str(pii.get("ner_model") or "en_core_web_sm") +
              " is not installed here, so names WITHOUT a cue (Dr., Name:, ...) are NOT masked at serving (the model just sees unknown words).")
    return s



_NLP_GUARD_STATE = {}


def _nlp_prepare_for_model(prompt):
    # training masked PII and stripped source / publisher markers before fitting the vectoriser; do the same to the live text
    prep = _NLP_GUARD_STATE.get("prep")
    if not prep:
        return prompt
    try:
        return nlpsp_prepare_text(prompt, prep)
    except Exception as e:  # noqa: BLE001
        print("[NLP] serving text preparation failed (" + type(e).__name__ + ")")
        if prep.get("fail_closed", True):
            raise HTTPException(500, "Text preparation failed; the request was not scored.")
        return prompt


def _nlp_text_guard(prompt):
    # tfidf_vocab.json["language_guard"] (written at training time) records the Unicode scripts of the training text and how many
    # words of a typical training document were outside the vocabulary. A request written in a script the model never saw is refused (422); a request whose words
    # are almost all unknown is flagged (response "warnings"). NLP_LANGUAGE_GUARD = reject (default) | warn | off; NLP_OOV_GUARD = warn (default) | reject | off.
    g = _NLP_GUARD_STATE.get("guard") or {}
    warns = []
    if not g or not isinstance(prompt, str):
        return warns
    mode_lang = os.environ.get("NLP_LANGUAGE_GUARD", "reject").strip().lower()
    mode_oov = os.environ.get("NLP_OOV_GUARD", "warn").strip().lower()
    import unicodedata as _ud
    counts = {}
    for ch in prompt[:2000]:
        if ch.isalpha():
            try:
                key = _ud.name(ch).split(" ")[0]
            except ValueError:
                key = "UNKNOWN"
            counts[key] = counts.get(key, 0) + 1
    total = float(sum(counts.values()))
    share_tr = g.get("script_share_by_char") or {}
    if mode_lang != "off" and total >= 3 and share_tr:
        foreign = sum(v for k, v in counts.items() if float(share_tr.get(k, 0.0)) < 0.01)
        try:
            lim = float(os.environ.get("NLP_FOREIGN_SCRIPT_SHARE", "0.5"))
        except ValueError:
            lim = 0.5
        if foreign / total >= lim:
            msg = ("unsupported language / script: %.0f%% of the letters are in a script this model was not trained on (trained on: %s)"
                   % (100.0 * foreign / total, ", ".join(g.get("scripts_present") or [])))
            if mode_lang == "reject":
                raise HTTPException(422, msg)
            warns.append(msg)
    vocab = _NLP_GUARD_STATE.get("vocab")
    if mode_oov != "off" and vocab:
        toks, cur = [], []
        for ch in prompt.lower()[:20000]:
            if ch.isalnum():
                cur.append(ch)
            elif cur:
                toks.append("".join(cur))
                cur = []
        if cur:
            toks.append("".join(cur))
        toks = [t for t in toks if len(t) >= 2]
        if len(toks) >= 3:
            oov = sum(1 for t in toks if t not in vocab) / float(len(toks))
            ref = g.get("oov_rate") or {}
            try:
                floor_ = float(os.environ.get("NLP_OOV_MIN_LIMIT", "0.8"))
            except ValueError:
                floor_ = 0.8
            limit = min(max(float(ref.get("p95") or 0.0) + 0.25, floor_), 0.98)
            if oov >= limit:
                msg = ("%.0f%% of the words are outside the training vocabulary (a typical training text: %.0f%%) -- the prediction is unreliable"
                       % (100.0 * oov, 100.0 * float(ref.get("median") or 0.0)))
                if mode_oov == "reject":
                    raise HTTPException(422, msg)
                warns.append(msg)
    return warns


def _build_tfidf_vectorizer(_tfidf_payload):
    _NLP_GUARD_STATE["guard"] = _tfidf_payload.get("language_guard") or {}
    _NLP_GUARD_STATE["prep"] = _tfidf_payload.get("serving_prep") or None
    if _NLP_GUARD_STATE["prep"]:
        print("[NLP] " + nlpsp_status(_NLP_GUARD_STATE["prep"]))
    _NLP_GUARD_STATE["vocab"] = set(_tfidf_payload["vocabulary_"].keys()) if _NLP_GUARD_STATE["guard"] else None
    from sklearn.feature_extraction.text import TfidfVectorizer as _TfidfVectorizer
    _cv = _tfidf_payload.get("clean_version")
    _cv = int(_cv) if _cv is not None else (1 if _tfidf_payload.get("strip_html") else 0)
    _pre = nlp_clean_text_v2 if _cv >= 2 else (_nlp_preprocess_text if _cv == 1 else None)
    if _tfidf_payload.get("analyzer") == "word_char":
        import warnings as _warnings
        _vec = _TfidfVectorizer(vocabulary=_tfidf_payload["vocabulary_"], stop_words=None, sublinear_tf=True, preprocessor=_pre,
                                analyzer=make_word_char_analyzer(_pre, tuple(_tfidf_payload["ngram_range"]), tuple(_tfidf_payload.get("char_ngram_range") or (2, 5))))
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            _vec.fit(["x"])
        _vec.idf_ = np.array(_tfidf_payload["idf_"])
        return _vec
    _vec = _TfidfVectorizer(vocabulary=_tfidf_payload["vocabulary_"],
                            ngram_range=tuple(_tfidf_payload["ngram_range"]),
                            stop_words=_tfidf_payload.get("stop_words", "english"), sublinear_tf=True,
                            analyzer=(_tfidf_payload.get("analyzer") or "word"),
                            preprocessor=_pre, token_pattern=(_tfidf_payload.get("token_pattern") or r"(?u)\b\w\w+\b"))
    _vec.fit([" ".join(_tfidf_payload["vocabulary_"].keys())])
    _vec.idf_ = np.array(_tfidf_payload["idf_"])
    return _vec


_tfidf_vectorizer = _load_json_artifact(TFIDF_VOCAB_JSON_PATH, "tfidf_vocab.json", _build_tfidf_vectorizer)
_text_model = _load_json_artifact(TEXT_MODEL_JSON_PATH, "text_model.json")
_MAX_TEXT_CHARS = _env_int("MAX_TEXT_CHARS", 100000)


class TextRequest(BaseModel):
    prompt: str


_torch_text_cache = dict()


def _predict_text_json(x, model_payload):
    """Pure-NumPy inference for an nlp_tasks.save_text_model_weights
    payload -- covers all three TEXT_CLASSIFIERS families (no sklearn
    needed for THIS step; x is already a dense TF-IDF row produced by
    _tfidf_vectorizer.transform() above)."""
    classes = model_payload["classes_"]
    model_class = model_payload["model_class"]

    if model_class == "TorchTextClassifier":
        _c = _torch_text_cache.get(id(model_payload))
        if _c is None:
            import base64
            _W = np.frombuffer(base64.b64decode(model_payload["W_b64"]), dtype="<f4").reshape(model_payload["W_shape"]).astype(np.float64)
            _c = (_W, np.asarray(model_payload["b1"], dtype=np.float64), np.asarray(model_payload["W2"], dtype=np.float64),
                  np.asarray(model_payload["b_out"], dtype=np.float64))
            _torch_text_cache[id(model_payload)] = _c
        _W, _b1, _W2, _bo = _c
        _H = int(model_payload["bottleneck"])
        _z = np.asarray(x, dtype=np.float64) @ _W
        _h = np.maximum(_z[:, :_H] + _b1, 0.0)
        _lg = ((_z[:, _H:] + _h @ _W2 + _bo) / float(model_payload["temperature"])).ravel()
        if _lg.shape[0] == 1:
            _p1 = 1.0 / (1.0 + np.exp(-_lg[0]))
            return dict(prediction=classes[int(_lg[0] > 0)], scores=dict(zip(classes, [float(1.0 - _p1), float(_p1)])))
        _e = np.exp(_lg - _lg.max())
        _pr = _e / _e.sum()
        return dict(prediction=classes[int(np.argmax(_lg))], scores=dict(zip(classes, [float(v) for v in _pr])))

    if model_class in ("LogisticRegression", "LinearSVC", "SGDClassifier"):
        coef = np.asarray(model_payload["coef_"], dtype=np.float64)
        intercept = np.asarray(model_payload["intercept_"], dtype=np.float64)
        scores = (x @ coef.T + intercept).ravel()
        _prob_model = model_class == "LogisticRegression" or (
            model_class == "SGDClassifier" and str(model_payload.get("loss", "")) in ("log_loss", "log"))
        if scores.shape[0] == 1:  # binary: single decision column, matches sklearn's convention
            idx = int(scores[0] > 0)
            if _prob_model and len(classes) == 2:
                # same probabilities the ONNX ZipMap output returns (sigmoid of the decision value)
                _p1 = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
                return {"prediction": classes[idx],
                         "scores": {classes[0]: float(1.0 - _p1[0]), classes[1]: float(_p1[0])}}
            return {"prediction": classes[idx], "scores": None}
        idx = int(np.argmax(scores))
        return {"prediction": classes[idx],
                 "scores": {c: float(s) for c, s in zip(classes, scores)}}

    if model_class == "MultinomialNB":
        class_log_prior = np.asarray(model_payload["class_log_prior_"], dtype=np.float64)
        feature_log_prob = np.asarray(model_payload["feature_log_prob_"], dtype=np.float64)
        jll = (x @ feature_log_prob.T + class_log_prior).ravel()
        idx = int(np.argmax(jll))
        return {"prediction": classes[idx], "scores": {c: float(s) for c, s in zip(classes, jll)}}

    raise HTTPException(503, f"Unsupported text model_class '{model_class}' in TEXT_MODEL_JSON_PATH.")


def _onnx_text_result(outputs):
    """[RESPONSE-CONTRACT FIX] the ONNX path used to answer {"prediction": ["positive"]} (a one-element LIST, probabilities dropped)
    while the JSON fallback answered {"prediction": "positive", "scores": ...} -- the same endpoint returned two shapes depending on
    which artifact happened to load. Both paths now return {"prediction": <class label>, "scores": {class: probability} | None}."""
    _lab = np.asarray(outputs[0]).reshape(-1)
    if _lab.shape[0] < 1:
        raise HTTPException(500, "ONNX model returned no label.")
    _label = _lab[0].item() if hasattr(_lab[0], "item") else _lab[0]
    _classes = _text_model.get("classes_") if isinstance(_text_model, dict) else None
    if _classes and isinstance(_label, int) and 0 <= _label < len(_classes):
        _label = _classes[_label]        # integer-coded ONNX label -> the class name the JSON path would give
    _scores = None
    if len(outputs) > 1:
        _p = outputs[1]
        if isinstance(_p, (list, tuple)) and _p and isinstance(_p[0], dict):          # skl2onnx ZipMap output
            _scores = {str(k): float(v) for k, v in _p[0].items()}
        else:
            try:
                _arr = np.asarray(_p, dtype=np.float64)
                if _arr.ndim == 2 and _classes and _arr.shape[1] == len(_classes):
                    _scores = {str(c): float(v) for c, v in zip(_classes, _arr[0])}
            except (TypeError, ValueError):
                _scores = None
    return {"prediction": _label, "scores": _scores}


def _score_text_core(prompt):
    """The actual CPU-bound scoring work for the NLP branch -- run
    inside asyncio.to_thread by the endpoint below, same pattern as
    every other branch's _score_* function in this file.

    COMPLETENESS FIX (.onnx for every model, NLP half): previously this
    always used the plain-JSON classifier weights (_predict_text_json)
    even when text_model.onnx existed and was passed in as onnx_path --
    the ONNX file sat in the bundle but nothing ever actually served
    from it. Now mirrors _score_tabular's exact ONNX-first, JSON-
    fallback priority instead of ignoring _session entirely."""
    if _tfidf_vectorizer is None:
        raise HTTPException(503, _missing_artifact_detail("tfidf_vocab.json") + " -- cannot vectorize raw text.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(422, "'prompt' must be a non-empty string.")
    if len(prompt) > _MAX_TEXT_CHARS:
        raise HTTPException(413, "'prompt' is too long (limit " + str(_MAX_TEXT_CHARS) + " characters).")
    x = _tfidf_vectorizer.transform([_nlp_prepare_for_model(prompt)]).toarray()      #

    if _session is not None:
        input_name = _session.get_inputs()[0].name
        outputs = _session.run(None, {input_name: x.astype(np.float32)})
        return _onnx_text_result(outputs)
    if _text_model is None:
        raise HTTPException(503, "Neither text_model.onnx nor text_model.json found -- "
                                  "no text classifier weights loaded.")
    return _predict_text_json(x, _text_model)


def _score_text(prompt):
    # language / OOV guard around the scorer (see _nlp_text_guard)
    _w = _nlp_text_guard(prompt)
    _res = _score_text_core(prompt)
    if _w and isinstance(_res, dict):
        _res["warnings"] = _w
    return _res


@app.post("/predict/text")
async def predict_text_endpoint(req: TextRequest, identity: dict = Depends(check_rate_limit)):
    return await asyncio.to_thread(_score_text, req.prompt)


@app.get("/health")
def health(response: Response):
    # Deliberately NOT behind require_api_key: load balancers / k8s probes must reach it without a
    # credential. It exposes only readiness flags, never predictions or model internals.
    # Returns a real 503 when this model's artifact failed to load -- or when authentication is required but no key store is
    # available (auth_ready=false) -- so k8s's readinessProbe keeps a broken pod out of the load balancer instead of marking it Ready.
    _required_loaded = _tfidf_vectorizer is not None and (_text_model is not None or _session is not None)
    _auth_ok = _auth_ready()
    _gate = _gate_state()
    response.headers["X-Model-Verdict"] = str(_gate["verdict"])
    if not (_required_loaded and _auth_ok and _gate["allowed"]):
        response.status_code = 503
    return {"status": "ok" if (_required_loaded and _auth_ok and _gate["allowed"]) else ("gate_refused" if not _gate["allowed"] else ("auth_not_ready" if _required_loaded else "model_not_loaded")),
            "deployability_verdict": _gate["verdict"],
            "serving_allowed": _gate["allowed"],
            "deployability_reason": _gate["reason"],
            "allow_demo_only": _gate_flag("ALLOW_DEMO_ONLY"),
            "model_type": "NLP",
            "model_loaded": _required_loaded,
            "auth_enforced": REQUIRE_AUTH,
            "auth_ready": _auth_ok,
            "airgapped": os.environ.get("AIRGAPPED_MODE", "false").lower() == "true",
            "app_version": APP_PY_VERSION,
            "generator_version": GENERATOR_VERSION,
            "onnx_loaded": _session is not None,
            "tfidf_vectorizer_loaded": _tfidf_vectorizer is not None,
            "text_model_loaded": _text_model is not None,
            "artifact_load_errors": (_ARTIFACT_LOAD_ERRORS if _HEALTH_VERBOSE else sorted(_ARTIFACT_LOAD_ERRORS))}


@app.get("/healthz")
def healthz():
    # LIVENESS only: the process is up and serving HTTP. Deliberately independent of model / key-store state, so a pod that is merely
    # waiting for a Secret or still loading weights is never restarted by the livenessProbe (readiness uses /health).
    return {"status": "alive"}


@app.get("/monitoring")
def monitoring(identity: dict = Depends(require_api_key)):
    """[RULE 4] Rolling latency (p50 / p95 / max over the last DRIFT_WINDOW_SIZE requests) and, for models that ship a drift baseline, the
    latest PSI evaluation. Read-only view of what the background monitor has collected; authenticated like the prediction endpoints."""
    return _monitoring_snapshot()


# ---- Startup artifact report: one line per artifact path this bundle looks for ----------------------------
def _report_artifacts():
    try:
        print("[Startup] bundle dir: %s | searched folders: %s" % (_BUNDLE_DIR, ", ".join(_artifact_roots())))
        for _r in _artifact_roots():
            _names = sorted(os.listdir(_r))
            print("[Startup] bundle files in %s: %s%s" % (_r, ", ".join(_names[:40]), " ... (+%d more)" % (len(_names) - 40) if len(_names) > 40 else ""))
    except OSError as _e:
        print("[Startup] could not list the bundle folders: " + str(_e))
    for _name in sorted(k for k, v in list(globals().items()) if k.endswith("_PATH") and isinstance(v, str)):
        _p = globals()[_name]
        if _p and os.path.exists(_p):
            print("[Startup] artifact %s: found -> %s" % (_name, _p))
        elif _p:
            print("[Startup] artifact %s: MISSING -> %s (named in app.py but not in the bundle)" % (_name, _p))
        else:
            print("[Startup] artifact %s: not shipped (fine when this model uses another artifact)" % _name)


_report_artifacts()

# the helper only exists in apps that serve a tabular/ANN classifier (NLP / CNN / RNN / RAG / ... apps don't carry it)
_startup_thr = globals()["_decision_threshold_cfg"]() if "_decision_threshold_cfg" in globals() else None
if _startup_thr is not None:
    print("[Startup] manual decision threshold %s (positive_index=%d) loaded from feature_recipe.json -- binary predictions "
          "use P(positive) >= this manual threshold." % (_startup_thr["threshold"], _startup_thr["positive_index"]))
elif "_threshold_required" in globals() and globals()["_threshold_required"]():
    # [STARTUP WARNING] without a threshold every binary /predict answers HTTP 500 (the automatic 0.50 default was removed on
    # purpose). /health stays green, so the first caller used to be the one to find out -- say it in the pod log at boot.
    print("[Startup] WARNING: this is a BINARY classifier but feature_recipe.json has no decision_threshold and the "
          "DECISION_THRESHOLD env var is unset -- every prediction will answer HTTP 500 until one is set "
          "(e.g. DECISION_THRESHOLD=0.35).")
