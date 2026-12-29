"""Flask app to list local models and download new ones from Hugging Face."""
import glob
import json
import os
import shutil
import signal
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request
from huggingface_hub import HfApi, ModelInfo, constants, get_session, snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    HFValidationError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils import (
    build_hf_headers,
    hf_raise_for_status,
    parse_ratelimit_headers,
    validate_repo_id,
)

from runner import ModelRunner, RunError

DEFAULT_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).parent / "models")).resolve()
DEFAULT_DIR.mkdir(parents=True, exist_ok=True)

# The folder chosen on the page: {"models_dir": str, "recent": [str]}
SETTINGS_FILE = Path(os.environ.get("SETTINGS_FILE", Path(__file__).parent / "settings.json"))
try:
    settings = json.loads(SETTINGS_FILE.read_text())
except (OSError, ValueError):
    settings = {}

# Where models are listed and saved. Changed by set_folder(), while holding jobs_lock.
MODELS_DIR = DEFAULT_DIR
folder_notice = None
if settings.get("models_dir") and "MODELS_DIR" not in os.environ:
    if Path(settings["models_dir"]).is_dir():
        MODELS_DIR = Path(settings["models_dir"])
    else:  # such as a disk that is not connected
        folder_notice = f"Your folder {settings['models_dir']} is not available, so the default is in use."

MODEL_FILES = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".npz", ".mlpackage")

# Written into each model folder so its state survives a server restart.
MARKER = ".hfm.json"

FAVORITES_FILE = Path(os.environ.get("FAVORITES_FILE", Path(__file__).parent / "favorites.json"))

# Your shortlist: a JSON list of words to search for, such as ["qwen", "kimi"].
LIST_FILE = Path(os.environ.get("LIST_FILE", Path(__file__).parent / "fav_list.json"))

# Hugging Face sort name -> the matching field in describe()
SORTS = {
    "downloads": "downloads", "likes": "likes", "trendingScore": "trending",
    "createdAt": "created", "lastModified": "updated",
}

# How many search results to look through for the "base models only" filter.
BASE_ONLY_SCAN = 1000

# Hugging Face allows 500 requests per 5 minutes without a login. Sizes and MLX
# versions cost up to two requests per model, so they are kept on disk for a day.
CACHE_TTL = 24 * 3600
CACHE_FILE = DEFAULT_DIR / ".hfm-cache.json"
SEARCH_TTL = 300
# Stop looking up sizes and MLX versions when this few requests remain, so that
# searching and downloading keep working.
RESERVED_REQUESTS = 100

app = Flask(__name__)
# Refuse other host names, so a website cannot reach this app by pointing its own name here.
app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
try:
    cache = json.loads(CACHE_FILE.read_text())  # key -> [time fetched, value]
except (OSError, ValueError):
    cache = {}
cache_lock = threading.Lock()
searches = {}  # request parameters -> (time fetched, models)
limits = {"blocked_until": 0.0, "extras_paused_until": 0.0}  # time.monotonic() values

runner = ModelRunner(
    server=os.environ.get("MLX_SERVER", Path(__file__).parent / ".venv-mlx/bin/mlx_lm.server"),
    port=int(os.environ.get("MLX_PORT", 8080)),
    log_file=DEFAULT_DIR / ".mlx-server.log",
)

api = HfApi()  # uses HF_TOKEN or the token saved by `hf auth login`

# repo_id -> {"status": "downloading" | "error", "error": str | None,
#             "total": int | None, "files": list[str] | None (None means the whole repo)}
jobs = {}
jobs_lock = threading.Lock()

favorites = set(json.loads(FAVORITES_FILE.read_text())) if FAVORITES_FILE.exists() else set()
favorites_lock = threading.Lock()


class RateLimited(Exception):
    def __init__(self, until):
        seconds = max(1, round(until - time.monotonic()))
        super().__init__(
            f"Hugging Face request limit reached. Try again in {seconds} seconds, "
            "or run `hf auth login` for a higher limit.")


def note_limits(response):
    """Remember from the response headers how long to hold back requests."""
    info = parse_ratelimit_headers(response.headers)
    until = time.monotonic() + (info.reset_in_seconds if info else 60)
    if response.status_code == 429:
        limits["blocked_until"] = limits["extras_paused_until"] = until
        raise RateLimited(until)
    if info and info.remaining < RESERVED_REQUESTS:
        limits["extras_paused_until"] = until


def check_blocked():
    if time.monotonic() < limits["blocked_until"]:
        raise RateLimited(limits["blocked_until"])


def model_info(repo_id):
    check_blocked()
    try:
        return api.model_info(repo_id, files_metadata=True, timeout=15)
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code == 429:
            note_limits(exc.response)
        raise


def list_models(limit, search=None, filter=(), sort="downloads"):
    """Top models matching the search, highest or newest first.

    HfApi.list_models is not used because it sleeps for up to 5 minutes at a time
    when rate limited, leaving the page waiting. This fails straight away.
    """
    params = [("sort", sort), ("limit", str(limit))]
    params += [("search", search)] if search else []
    params += [("filter", f) for f in filter]
    key = tuple(params)
    found = searches.get(key)
    if found and time.monotonic() - found[0] < SEARCH_TTL:
        return found[1]
    check_blocked()
    response = get_session().get(
        f"{constants.ENDPOINT}/api/models", params=params, headers=build_hf_headers(), timeout=15)
    note_limits(response)
    hf_raise_for_status(response)
    models = [ModelInfo(**m) for m in response.json()]
    for old in [k for k, v in list(searches.items()) if time.monotonic() - v[0] >= SEARCH_TTL]:
        searches.pop(old, None)
    searches[key] = (time.monotonic(), models)
    return models


def folder_for(repo_id):
    return MODELS_DIR / repo_id.replace("/", "--")


def read_marker(folder):
    try:
        return json.loads((folder / MARKER).read_text())
    except (OSError, ValueError):
        return {}


def write_marker(folder, **data):
    (folder / MARKER).write_text(json.dumps(data))


def size_and_mtime(path):
    if path.is_file():
        stat = path.stat()
        return stat.st_size, stat.st_mtime
    size, mtime = 0, path.stat().st_mtime
    for root, _, files in os.walk(path):
        for name in files:
            try:
                size += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass  # temporary file moved while downloading
    return size, mtime


def explain(exc):
    if isinstance(exc, GatedRepoError):  # subclass of RepositoryNotFoundError
        return "Gated model: accept its terms on huggingface.co, then run `hf auth login`."
    if isinstance(exc, RepositoryNotFoundError):
        return "Model not found, or it is private and you are not logged in."
    return str(exc).strip() or type(exc).__name__


def run_download(repo_id, files):
    """Download the given files, or the whole repo when files is None."""
    folder = folder_for(repo_id)
    try:
        info = model_info(repo_id)
        sizes = {f.rfilename: f.size or 0 for f in info.siblings or []}
        wanted = set(sizes if files is None else files)
        if wanted - sizes.keys():
            raise ValueError("Not in this repo: " + ", ".join(sorted(wanted - sizes.keys())))

        # Files reach their final path only once complete, so these are finished.
        on_disk = {name for name in sizes if (folder / name).is_file()}
        partial = folder / ".cache"  # unfinished files wait here
        partial_size = size_and_mtime(partial)[0] if partial.is_dir() else 0
        needed = sum(sizes[name] for name in wanted - on_disk) - partial_size
        free = shutil.disk_usage(folder.parent).free
        if needed > free:
            raise OSError(f"Not enough disk space: needs {needed / 1e9:.2f} GB, {free / 1e9:.2f} GB free.")

        wanted |= on_disk  # keep earlier choices when adding files
        total = sum(sizes[name] for name in wanted)
        with jobs_lock:
            jobs[repo_id]["total"] = total
        folder.mkdir(exist_ok=True)
        details = {
            "repo_id": repo_id, "total": total, "tags": info.tags or [],
            "files": None if wanted == sizes.keys() else sorted(wanted),
        }
        write_marker(folder, complete=False, **details)
        snapshot_download(
            repo_id, revision=info.sha, local_dir=folder,
            # Escaped because these are patterns, and names may contain [ or *.
            allow_patterns=None if details["files"] is None else [glob.escape(n) for n in details["files"]],
        )
        write_marker(folder, complete=True, **details)
        with jobs_lock:
            jobs.pop(repo_id, None)
    except Exception as exc:
        app.logger.exception("Download of %s failed", repo_id)
        with jobs_lock:
            jobs[repo_id].update(status="error", error=explain(exc))


def is_mlx(path, marker):
    if not (path / "config.json").is_file():
        return False
    if marker:
        return "mlx" in marker.get("tags", [])
    try:  # a folder added by hand: MLX conversions store this setting
        config = json.loads((path / "config.json").read_text())
        return "quantization" in config and "quantization_config" in config
    except (OSError, ValueError, TypeError):
        return False


def looks_like_model(path):
    """Whether to list this, as the chosen folder may hold unrelated things too."""
    if path.is_file():
        return path.name.lower().endswith(MODEL_FILES)
    return (path / MARKER).is_file() or any(
        name == "config.json" or name.lower().endswith(MODEL_FILES) for name in os.listdir(path))


def local_models():
    with jobs_lock:
        active = {repo_id: dict(job) for repo_id, job in jobs.items()}

    rows = []
    for path in MODELS_DIR.iterdir():
        if path.name.startswith("."):
            continue
        try:
            if not looks_like_model(path):
                continue
            size, mtime = size_and_mtime(path)
        except OSError:
            continue
        marker = read_marker(path) if path.is_dir() else {}
        repo_id = marker.get("repo_id")
        job = active.pop(repo_id, None)
        if job:
            status = job["status"]
        elif marker and not marker.get("complete"):
            status = "incomplete"
        else:
            status = "ready"
        rows.append({
            "name": repo_id or path.name,
            "repo_id": repo_id,
            "folder": path.name,
            "size": size,
            "total": marker.get("total"),
            "tags": marker.get("tags", []),
            "base_models": base_models_of(marker.get("tags")),
            "modified": datetime.fromtimestamp(mtime, timezone.utc).isoformat(),
            "status": status,
            "error": job["error"] if job else None,
            "can_run": status == "ready" and path.is_dir() and is_mlx(path, marker),
            "files": job["files"] if job else marker.get("files"),
        })

    # Jobs that have no folder yet (just started, or failed before writing).
    for repo_id, job in active.items():
        rows.append({
            "name": repo_id, "repo_id": repo_id, "folder": None, "size": 0,
            "total": job["total"], "modified": None, "tags": [], "base_models": [], "can_run": False,
            "status": job["status"], "error": job["error"], "files": job["files"],
        })
    return sorted(rows, key=lambda r: r["name"].lower())


@app.get("/")
def index():
    return render_template("index.html")


@app.errorhandler(OSError)
def file_problem(exc):
    app.logger.error("File problem", exc_info=exc)
    if not MODELS_DIR.is_dir():
        return jsonify(error=f"The models folder {MODELS_DIR} is not available. Reconnect the disk or choose another folder."), 500
    return jsonify(error=f"File problem: {exc.strerror or exc} {exc.filename or ''}".strip()), 500


def folder_info():
    recent = [r for r in settings.get("recent", []) if r != str(MODELS_DIR) and Path(r).is_dir()]
    if DEFAULT_DIR != MODELS_DIR and str(DEFAULT_DIR) not in recent:
        recent.append(str(DEFAULT_DIR))
    return {"path": str(MODELS_DIR), "recent": recent, "notice": folder_notice}


@app.get("/api/folder")
def get_folder():
    return jsonify(folder_info())


@app.get("/api/folders")
def browse_folders():
    """Folders inside a folder, for choosing where to save models."""
    path = Path(request.args.get("path", "").strip() or MODELS_DIR).expanduser()
    if not path.is_absolute() or not path.is_dir():
        return jsonify(error=f"Folder not found: {path}"), 400
    path = path.resolve()
    try:
        names = [p.name for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")]
    except PermissionError:
        return jsonify(error=f"This app is not allowed to open {path}"), 400
    return jsonify(
        path=str(path), parent=str(path.parent) if path.parent != path else None,
        folders=[{"name": n, "path": str(path / n)} for n in sorted(names, key=str.lower)],
        free=shutil.disk_usage(path).free,
    )


@app.post("/api/folder")
def set_folder():
    global MODELS_DIR, settings, folder_notice
    body = request.get_json(silent=True)
    chosen = body.get("path") if isinstance(body, dict) else None
    if not isinstance(chosen, str) or not chosen.strip():
        return jsonify(error='Send JSON like {"path": "/Volumes/Disk/models"}'), 400
    path = Path(chosen.strip()).expanduser()
    if not path.is_absolute():
        return jsonify(error="Give the full path, starting with / or ~"), 400
    path = path.resolve()
    if path in (Path.home(), Path(path.anchor)):
        return jsonify(error="Choose or create a folder inside this one, to keep models separate from your other files"), 400

    with jobs_lock:
        if any(job["status"] == "downloading" for job in jobs.values()):
            return jsonify(error="Wait for the current download to finish before changing the folder"), 409
        if not path.exists() and body.get("create") is True:
            if not path.parent.is_dir():
                return jsonify(error=f"Folder not found: {path.parent}"), 400
            path.mkdir()
        if not path.is_dir():
            return jsonify(error=f"Folder not found: {path}"), 400
        if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            return jsonify(error=f"This app is not allowed to save files in {path}"), 400
        recent = [r for r in [str(MODELS_DIR), *settings.get("recent", [])] if r != str(path)]
        updated = {"models_dir": str(path), "recent": list(dict.fromkeys(recent))[:5]}
        tmp = SETTINGS_FILE.with_name(SETTINGS_FILE.name + ".tmp")
        tmp.write_text(json.dumps(updated, indent=2) + "\n")
        tmp.replace(SETTINGS_FILE)
        settings, MODELS_DIR, folder_notice = updated, path, None
        jobs.clear()  # only failed ones are left, and they belong to the old folder
    return jsonify(folder_info())


@app.get("/api/models")
def get_models():
    return jsonify(local_models())


def base_models_of(tags):
    """Repo ids this model was derived from. Tags look like base_model:org/name
    and base_model:quantized:org/name; the short form is always present."""
    return [t.split(":", 1)[1] for t in tags or []
            if t.startswith("base_model:") and t.count(":") == 1]


def describe(m):
    return {
        "repo_id": m.id, "task": m.pipeline_tag, "downloads": m.downloads,
        "likes": m.likes, "tags": m.tags or [], "base_models": base_models_of(m.tags),
        "trending": m.trending_score,
        "created": m.created_at.isoformat() if m.created_at else None,
        "updated": m.last_modified.isoformat() if m.last_modified else None,
    }


def sort_models(models, sort):
    field = SORTS[sort]
    empty = "" if field in ("created", "updated") else 0
    return sorted(models, key=lambda m: m.get(field) or empty, reverse=True)


def favorite_models():
    """Current Hugging Face details for each favourite."""
    def fetch(repo_id):
        try:
            # Keep the starred id, in case the repo has since been renamed.
            return {**describe(model_info(repo_id)), "repo_id": repo_id}
        except Exception as exc:  # deleted, private or offline: still list it
            app.logger.warning("No details for favourite %s: %s", repo_id, exc)
            return {"repo_id": repo_id, "task": None, "downloads": None,
                    "likes": None, "tags": [], "base_models": []}

    with favorites_lock:
        repo_ids = sorted(favorites)
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(fetch, repo_ids))


@app.get("/api/search")
def search():
    args = request.args
    query = args.get("q", "").strip()
    tags = [t.strip() for t in args.get("tags", "").split(",") if t.strip()]
    base = args.get("base_model", "").strip()
    base_only = args.get("base_only") == "1"
    # Any of these words may match, unlike q where every word must.
    words = list(dict.fromkeys(w.strip() for w in args.get("any", "").split(",") if w.strip()))
    if len(words) > 20:
        return jsonify(error="Use at most 20 words in the list"), 400
    sort = args.get("sort", "downloads")
    if sort not in SORTS:
        return jsonify(error=f"sort must be one of: {', '.join(SORTS)}"), 400
    limit = max(1, min(args.get("limit", 20, type=int), 100))

    if base:
        try:
            key = "id:" + base
            if not cached(key):
                remember(key, model_info(base).id)
            base = cached(key)  # the base model filter is case-sensitive
        except (RepositoryNotFoundError, HFValidationError):
            return jsonify(error=f"Base model '{base}' not found. Use the full name, like Qwen/Qwen3-0.6B."), 400
        except Exception as exc:
            return jsonify(error=f"Hugging Face search failed: {explain(exc)}"), 502

    if args.get("favorites") == "1":
        found = [
            m for m in sort_models(favorite_models(), sort)
            if query.lower() in m["repo_id"].lower()
            and set(tags) <= set(m["tags"])
            and (not base or base in m["base_models"])
            and not (base_only and m["base_models"])
        ]
        return jsonify(results=found[:limit], more=len(found) > limit)

    filters = tags + ([f"base_model:{base}"] if base else [])
    try:
        # Hugging Face has no "not derived" filter, so scan the top results for it.
        def find(word):
            return list_models(
                search=f"{word} {query}".strip(), filter=filters, sort=sort,
                limit=BASE_ONLY_SCAN if base_only else limit + 1,
            )
        with ThreadPoolExecutor(4) as pool:
            # Keyed by id because a model can match more than one word.
            models = {m.id: m for batch in pool.map(find, words or [""]) for m in batch}
        rows = sort_models(map(describe, models.values()), sort)
        if base_only:
            rows = (r for r in rows if not r["base_models"])
        found = list(islice(rows, limit + 1))  # one extra tells us if there are more
        return jsonify(results=found[:limit], more=len(found) > limit)
    except Exception as exc:
        app.logger.exception("Search failed")
        return jsonify(error=f"Hugging Face search failed: {explain(exc)}"), 502


def cached(key):
    with cache_lock:
        entry = cache.get(key)
    return entry[1] if entry and time.time() - entry[0] < CACHE_TTL else None


def remember(key, value):
    with cache_lock:
        cache[key] = [time.time(), value]


def save_cache():
    with cache_lock:
        fresh = {k: v for k, v in cache.items() if time.time() - v[0] < CACHE_TTL}
        tmp = CACHE_FILE.with_name(CACHE_FILE.name + ".tmp")
        tmp.write_text(json.dumps(fresh))
        tmp.replace(CACHE_FILE)


def attempt(fetch, key):
    """Return (value, error) for an optional lookup, using the cache if possible."""
    value = cached(key)
    if value is not None:
        return value, None
    try:
        if time.monotonic() < limits["extras_paused_until"]:
            raise RateLimited(limits["extras_paused_until"])
        value = fetch()
    except Exception as exc:
        app.logger.warning("Lookup %s failed: %s", key, exc)
        return None, explain(exc)
    remember(key, value)
    return value, None


def fetch_info(repo_id):
    info = model_info(repo_id)
    tags = info.tags or []
    # A quantized copy (such as GGUF) shares its MLX versions with the original.
    prefix = "base_model:quantized:"
    original = next((t[len(prefix):] for t in tags if t.startswith(prefix)), info.id)
    return {"size": sum(f.size or 0 for f in info.siblings or []),
            "is_mlx": "mlx" in tags, "original": original}


def fetch_mlx(original):
    found = list_models(filter=["mlx", f"base_model:{original}"], limit=1)
    return {"id": found[0].id if found else None}


def fetch_extras(repo_ids):
    """Download size, and the most downloaded MLX version, for each model."""
    with ThreadPoolExecutor(8) as pool:
        infos = dict(zip(repo_ids, pool.map(
            lambda r: attempt(lambda: fetch_info(r), "info:" + r), repo_ids)))
        # Copies of the same model share one MLX lookup.
        originals = list({i["original"] for i, _ in infos.values() if i and not i["is_mlx"]})
        mlx = dict(zip(originals, pool.map(
            lambda o: attempt(lambda: fetch_mlx(o), "mlx:" + o), originals)))
    save_cache()

    extras = {}
    for repo_id, (info, error) in infos.items():
        found, mlx_error = mlx.get(info["original"], (None, None)) if info else (None, None)
        extras[repo_id] = {
            "size": info["size"] if info else None,
            "is_mlx": bool(info and info["is_mlx"]),
            "mlx": found["id"] if found else None,
            "error": error or mlx_error,
        }
    return extras


@app.get("/api/extras")
def get_extras():
    repo_ids = list(dict.fromkeys(r.strip() for r in request.args.get("repo_ids", "").split(",") if r.strip()))
    if not 1 <= len(repo_ids) <= 50:
        return jsonify(error="Give 1 to 50 comma-separated repo_ids"), 400
    return jsonify(fetch_extras(repo_ids))


@app.get("/api/files")
def get_files():
    repo_id = request.args.get("repo_id", "").strip()
    try:
        validate_repo_id(repo_id)
        info = model_info(repo_id)
    except (HFValidationError, RepositoryNotFoundError) as exc:
        return jsonify(error=explain(exc)), 400
    except Exception as exc:
        return jsonify(error=f"Could not list files: {explain(exc)}"), 502
    folder = folder_for(repo_id)
    return jsonify(
        files=[{"name": f.rfilename, "size": f.size or 0, "on_disk": (folder / f.rfilename).is_file()}
               for f in info.siblings or []],
        free=shutil.disk_usage(MODELS_DIR).free,
    )


@app.get("/api/list")
def get_list():
    """The shortlist, read each time so that edits only need a page reload."""
    try:
        words = json.loads(LIST_FILE.read_text())
    except FileNotFoundError:
        return jsonify([])
    except (OSError, ValueError) as exc:
        return jsonify(error=f'{LIST_FILE.name} is not valid JSON ({exc}). It should look like ["qwen", "kimi"].'), 400
    if not isinstance(words, list) or not all(isinstance(w, str) and w.strip() and "," not in w for w in words):
        return jsonify(error=f'{LIST_FILE.name} should be a list of words, like ["qwen", "kimi"].'), 400
    return jsonify([w.strip() for w in words])


@app.get("/api/favorites")
def get_favorites():
    with favorites_lock:
        return jsonify(sorted(favorites))


@app.route("/api/favorites/<path:repo_id>", methods=["PUT", "DELETE"])
def set_favorite(repo_id):
    try:
        validate_repo_id(repo_id)
    except HFValidationError as exc:
        return jsonify(error=str(exc)), 400
    with favorites_lock:
        updated = favorites | {repo_id} if request.method == "PUT" else favorites - {repo_id}
        # Write to a second file first so a crash cannot leave a half-written list.
        tmp = FAVORITES_FILE.with_name(FAVORITES_FILE.name + ".tmp")
        tmp.write_text(json.dumps(sorted(updated), indent=2) + "\n")
        tmp.replace(FAVORITES_FILE)
        favorites.clear()
        favorites.update(updated)
        return jsonify(sorted(favorites))


@app.post("/api/download")
def download():
    # Requiring a JSON content type also stops other websites posting here.
    body = request.get_json(silent=True)
    repo_id = body.get("repo_id") if isinstance(body, dict) else None
    if not isinstance(repo_id, str) or not repo_id.strip():
        return jsonify(error='Send JSON like {"repo_id": "org/model"}'), 400
    repo_id = repo_id.strip()
    try:
        validate_repo_id(repo_id)
    except HFValidationError as exc:
        return jsonify(error=str(exc)), 400
    files = body.get("files")
    if files is not None and not (
        isinstance(files, list) and files and all(isinstance(f, str) and f for f in files)
    ):
        return jsonify(error="files must be a list of file names; leave it out for the whole repo"), 400

    with jobs_lock:
        if jobs.get(repo_id, {}).get("status") == "downloading":
            return jsonify(error=f"{repo_id} is already downloading"), 409
        jobs[repo_id] = {"status": "downloading", "error": None, "total": None, "files": files}
    threading.Thread(target=run_download, args=(repo_id, files), daemon=True).start()
    return jsonify(repo_id=repo_id, status="downloading"), 202


@app.get("/chat")
def chat_page():
    return render_template("chat.html")


@app.get("/api/run")
def get_run():
    state = runner.state()
    path = Path(state["path"]) if state["path"] else None
    # The page matches this against its list, which shows only the current folder.
    state["folder"] = path.name if path and path.parent == MODELS_DIR else None
    return jsonify(state)


@app.post("/api/run")
def start_run():
    body = request.get_json(silent=True)
    folder = body.get("folder") if isinstance(body, dict) else None
    # Only names from our own listing are accepted, so this cannot leave MODELS_DIR.
    model = next((m for m in local_models() if folder and m["folder"] == folder), None)
    if not model:
        return jsonify(error="No such local model"), 404
    if not model["can_run"]:
        return jsonify(error="Only fully downloaded MLX models can be run"), 400
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if model["size"] > memory * 0.75:
        return jsonify(error=f"This model is {model['size'] / 1e9:.1f} GB, too large for "
                             f"this computer's {memory / 1e9:.0f} GB of memory."), 400
    try:
        runner.start(MODELS_DIR / folder, model["name"])
    except RunError as exc:
        return jsonify(error=str(exc)), 409
    return jsonify(runner.state()), 202


@app.delete("/api/run")
def stop_run():
    runner.stop()
    return jsonify(runner.state())


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True)
    messages = body.get("messages") if isinstance(body, dict) else None
    if not (isinstance(messages, list) and messages and all(
        isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
        and isinstance(m.get("content"), str) for m in messages
    )):
        return jsonify(error='Send JSON like {"messages": [{"role": "user", "content": "Hi"}]}'), 400
    if runner.state()["status"] != "running":
        return jsonify(error="No model is running"), 409
    try:
        upstream = runner.chat({
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "temperature": 0.7, "stream": True,
        })
    except urllib.error.HTTPError as exc:
        return jsonify(error=f"The model server refused: {exc.read(500).decode(errors='replace')}"), 502
    except OSError as exc:
        return jsonify(error=f"The model server did not answer: {exc}"), 502

    def stream():
        with upstream:  # closing it also ends the reply when the browser stops
            yield from upstream
    return Response(stream(), mimetype="text/event-stream", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    # Exit normally when killed or when the terminal closes, so the model stops too.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(0))
    # 5001 because macOS AirPlay Receiver uses 5000.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)))
