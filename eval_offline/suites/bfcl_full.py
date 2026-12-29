"""BFCL v4 Avg@4 via bfcl-eval==2025.12.17 and a running SGLang server."""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import urlsplit

from eval_offline.server import _query_model_name

logger = logging.getLogger("eval_offline.suites.bfcl_full")

MULTI_TURN_SPLITS = ("base", "miss_func", "miss_param", "long_context")
_HANDLES = {
    "4b": "Qwen/Qwen3-4B-Instruct-2507-FC",
    "8b": "Qwen/Qwen3-8B-FC",
    "30b": "Qwen/Qwen3-30B-A3B-Instruct-2507-FC",
}
_DEFAULT_CATEGORIES = ["non_live", "live", "multi_turn"]


def _model_handle(cfg: dict, model: str) -> str:
    handle = os.getenv("BFCL_MODEL_HANDLE") or cfg.get("model_handle")
    if handle and handle != "auto":
        return handle
    # Exported checkpoint directories may only contain a step number.
    config = Path(model) / "config.json"
    if config.is_file():
        info = json.loads(config.read_text())
        sizes = {("qwen3", 2560): "4b", ("qwen3", 4096): "8b", ("qwen3_moe", 2048): "30b"}
        size = sizes[info["model_type"], info["hidden_size"]]
        return _HANDLES[size]
    match = re.search(r"qwen3[-_](4b|8b|30b)", model.lower())
    if not match:
        raise ValueError("Set BFCL_MODEL_HANDLE for an unnamed checkpoint")
    return _HANDLES[match[1]]


def _setup_bfcl_project_root(out_dir: Path) -> Path:
    """Point bfcl_eval at a writable project root (its default lives in
    site-packages and isn't writable). Must be absolute — BFCL runs with
    cwd=project_root and computes more paths relative to it."""
    project_root = (out_dir / "bfcl_workdir").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    return project_root


def _pct(v: Any) -> float | None:
    if v is None or v in ("N/A", ""):
        return None
    try:
        return float(str(v).rstrip("%")) / 100.0
    except ValueError:
        return None


def _read_row(score_dir: Path, fname: str) -> dict:
    fp = score_dir / fname
    if not fp.is_file():
        logger.warning("[bfcl_full] missing score csv: %s", fp)
        return {}
    with fp.open() as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else {}


def _parse_scores(proj: Path) -> dict[str, float]:
    """Parse the v4 aggregate CSVs into a flat metrics dict (fractions 0-1)."""
    score_dir = proj / "score"
    metrics: dict[str, Any] = {}
    overall = _read_row(score_dir, "data_overall.csv")
    non_live = _read_row(score_dir, "data_non_live.csv")
    live = _read_row(score_dir, "data_live.csv")
    multi_turn = _read_row(score_dir, "data_multi_turn.csv")

    # Group-level accuracies straight off the overall row.
    for key, col in (
        ("overall", "Overall Acc"),
        ("non_live", "Non-Live AST Acc"),
        ("live", "Live Acc"),
        ("multi_turn", "Multi Turn Acc"),
        ("web_search", "Web Search Acc"),
    ):
        v = _pct(overall.get(col))
        if v is not None:
            metrics[f"bfcl_{key}_acc"] = v

    # Section overalls as a fallback / cross-check.
    for key, row, col in (
        ("non_live_overall", non_live, "Non-Live Overall Acc"),
        ("live_overall", live, "Live Overall Acc"),
        ("multi_turn_overall", multi_turn, "Multi Turn Overall Acc"),
    ):
        v = _pct(row.get(col))
        if v is not None:
            metrics.setdefault(f"bfcl_{key}_acc", v)

    # Per-multi-turn-category (the informative slices).
    for key, col in (
        ("multi_turn_base", "Base"),
        ("multi_turn_miss_func", "Miss Func"),
        ("multi_turn_miss_param", "Miss Param"),
        ("multi_turn_long_context", "Long Context"),
    ):
        v = _pct(multi_turn.get(col))
        if v is not None:
            metrics[f"bfcl_{key}_acc"] = v

    if not metrics:
        logger.warning("[bfcl_full] no scores parsed from %s", score_dir)
    return metrics


def _run(cmd: list[str], proj: Path, log_path: Path, env: dict) -> int:
    logger.info("[bfcl_full] $ %s", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=proj, env=env, capture_output=True, text=True)
    log_path.write_text((proc.stdout or "") + "\n===STDERR===\n" + (proc.stderr or ""))
    return proc.returncode


def _run_once(base_url: str, model: str, cfg: dict, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    proj = _setup_bfcl_project_root(out_dir)

    model_handle = _model_handle(cfg, model)
    categories = cfg.get("categories") or _DEFAULT_CATEGORIES
    if isinstance(categories, str):
        categories = [c.strip() for c in categories.split(",") if c.strip()]
    cat_arg = ",".join(categories)
    num_threads = int(cfg.get("num_threads", 16))
    temperature = float(cfg.get("temperature", 0.0))

    # Point BFCL's OpenAI-compatible handler at our SGLang. OPENAI_BASE_URL is
    # read by OpenAICompletionsHandler; LOCAL_SERVER_* covers the OSS path too.
    url = urlsplit(base_url)
    env = os.environ.copy()
    env["BFCL_PROJECT_ROOT"] = str(proj)
    env["OPENAI_BASE_URL"] = f"{base_url}/v1"
    env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY") or "sglang-local"
    env["LOCAL_SERVER_ENDPOINT"] = url.hostname
    env["LOCAL_SERVER_PORT"] = str(url.port or 80)

    if "web_search" in categories and not env.get("SERPER_API_KEY"):
        logger.warning("[bfcl_full] SERPER_API_KEY not set — web_search will error")

    logger.info("[bfcl_full] model=%s base_url=%s categories=%s",
                model_handle, base_url, cat_arg)

    # 1) Native generation (multi-turn + agentic harness) against our SGLang.
    python = os.getenv("BFCL_PYTHON")
    cli = [python, "-I"] if python else [sys.executable]
    gen_cmd = [
        *cli, "-m", "bfcl_eval", "generate",
        "--model", model_handle,
        "--test-category", cat_arg,
        "--num-threads", str(num_threads),
        "--temperature", str(temperature),
        "--skip-server-setup",
        "--allow-overwrite",
    ]
    if Path(model).is_dir():
        gen_cmd += ["--local-model-path", str(Path(model).absolute())]
    rc = _run(gen_cmd, proj, out_dir / "bfcl_generate.log", env)
    if rc != 0:
        raise RuntimeError(
            f"bfcl generate exited {rc}; see {out_dir/'bfcl_generate.log'}"
        )

    # 2) Score.
    eval_cmd = [
        *cli, "-m", "bfcl_eval", "evaluate",
        "--model", model_handle,
        "--test-category", cat_arg,
    ]
    rc = _run(eval_cmd, proj, out_dir / "bfcl_evaluate.log", env)
    if rc != 0:
        raise RuntimeError(
            f"bfcl evaluate exited {rc}; see {out_dir/'bfcl_evaluate.log'}"
        )

    metrics = _parse_scores(proj)
    if "multi_turn" in categories:
        # Compute Multi-Turn independently of the other groups, before rounding.
        folder = proj / "score" / model_handle.replace("/", "_") / "multi_turn"
        for split in MULTI_TURN_SPLITS:
            with (folder / f"BFCL_v4_multi_turn_{split}_score.json").open() as f:
                counts = json.loads(next(f))
            metrics[f"bfcl_multi_turn_{split}_acc"] = counts["correct_count"] / counts["total_count"]
        metrics["bfcl_multi_turn_acc"] = mean(
            metrics[f"bfcl_multi_turn_{split}_acc"] for split in MULTI_TURN_SPLITS
        )
    metrics["bfcl_model_handle"] = model_handle
    metrics["bfcl_categories"] = cat_arg
    return metrics


def run_bfcl(base_url: str, model: str, cfg: dict, out_dir: Path) -> dict[str, Any]:
    base_url = base_url.rstrip("/").removesuffix("/v1")
    if model.rstrip("/") in (base_url, f"{base_url}/v1"):
        model = _query_model_name(base_url)

    runs = [
        _run_once(base_url, model, cfg, out_dir / f"run-{i}")
        for i in range(1, cfg.get("num_runs", 4) + 1)
    ]
    metrics = dict(runs[0], bfcl_num_runs=len(runs))
    for key in metrics:
        if key.endswith("_acc"):
            metrics[key] = mean(run[key] for run in runs)
    if "bfcl_multi_turn_acc" in metrics:
        metrics["bfcl_multi_turn_mean"] = metrics["bfcl_multi_turn_acc"]
    (out_dir / "summary.json").write_text(json.dumps({"metrics": metrics, "runs": runs}, indent=2))
    return metrics


def run(client, cfg: dict, out_dir: Path) -> dict[str, Any]:
    return run_bfcl(client.base_url, client.model, cfg, out_dir)
