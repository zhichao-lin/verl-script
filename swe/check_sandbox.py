#!/usr/bin/env python3
"""Create one OpenYuanrong sandbox with the SWE training config and probe it.

Loads connection settings from runtime_env.yaml, sandbox defaults from
task_config.yaml, and the task image from the first train.parquet sample.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
UNI_AGENT_ROOT = Path(os.environ.get("UNIAGENT_ROOT", "/home/lzc/pd1225/uni-agent"))
DEFAULT_DATASET = Path("/home/lzc/datasets/swe/train.parquet")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-env", type=Path, default=SCRIPT_DIR / "runtime_env.yaml")
    parser.add_argument("--task-config", type=Path, default=SCRIPT_DIR / "task_config.yaml")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--image", default=None, help="Override the sandbox image from the dataset sample.")
    parser.add_argument("--task-name", default=None, help="Task Config name; default is the sample task name.")
    return parser.parse_args()


def _load_runtime_env(path: Path) -> None:
    payload = yaml.safe_load(path.read_text()) or {}
    env_vars = payload.get("env_vars") or {}
    if not isinstance(env_vars, dict):
        raise ValueError(f"{path} env_vars must be a mapping")
    for key, value in env_vars.items():
        os.environ.setdefault(str(key), "" if value is None else str(value))
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(proxy_key, None)
    uni_agent = str(UNI_AGENT_ROOT)
    if uni_agent not in sys.path:
        sys.path.insert(0, uni_agent)
    current = [part for part in os.environ.get("PYTHONPATH", "").split(":") if part]
    if uni_agent not in current:
        os.environ["PYTHONPATH"] = ":".join([uni_agent, *current])


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        loaded = json.loads(value)
        if isinstance(loaded, dict):
            return loaded
    raise TypeError(f"expected mapping, got {type(value).__name__}")


def _load_sample_task(dataset: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    row = pq.read_table(dataset).slice(0, 1).to_pylist()[0]
    extra_info = _as_mapping(row["extra_info"])
    tools_kwargs = _as_mapping(extra_info["tools_kwargs"])
    return _as_mapping(tools_kwargs["task"])


def _require_ok(label: str, result) -> str:
    stdout = (result.stdout or "").strip()
    stderr = (result.stderr or "").strip()
    if result.exit_code != 0:
        raise RuntimeError(f"{label} failed: exit={result.exit_code} stdout={stdout!r} stderr={stderr!r}")
    print(f"[ok] {label}: {stdout or 'exit=0'}")
    return stdout


async def _run_check(sandbox) -> None:
    async with sandbox:
        if not await sandbox.is_alive():
            raise RuntimeError("sandbox started but is_alive() is False")
        print("[ok] sandbox is alive")
        _require_ok("echo", await sandbox.exec_shell("echo SANDBOX_OK", timeout=60))
        _require_ok("testbed", await sandbox.exec_shell("test -d /testbed && pwd && ls /testbed | head", timeout=60))
        _require_ok("claude", await sandbox.exec_shell("command -v claude && claude --version", timeout=60))
        _require_ok("python", await sandbox.exec_shell("python -V", timeout=60))


def main() -> int:
    args = _parse_args()
    _load_runtime_env(args.runtime_env)

    import yr_sandbox  # noqa: F401
    from uni_agent.sandbox import SandboxConfig, build_sandbox
    from uni_agent.tasks import TaskConfigResolver

    sample_task = _load_sample_task(args.dataset)
    if args.task_name:
        sample_task["name"] = args.task_name
    if args.image:
        sample_task.setdefault("sandbox", {})["image"] = args.image

    resolved = TaskConfigResolver.from_file(str(args.task_config)).resolve(sample_task)
    sandbox_cfg = dict(resolved["sandbox"])
    if not sandbox_cfg.get("image"):
        raise ValueError("sandbox image is empty; pass --image or use a dataset sample that sets sandbox.image")

    print(f"provider: {sandbox_cfg.get('provider')}")
    print(f"image:    {sandbox_cfg.get('image')}")
    print(f"server:   {os.environ.get('OPENYUANRONG_SERVER_ADDRESS')}")
    print(f"sdk:      {yr_sandbox.__file__}")

    sandbox = build_sandbox(SandboxConfig.model_validate(sandbox_cfg))
    asyncio.run(_run_check(sandbox))
    print("sandbox check passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"sandbox check failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
