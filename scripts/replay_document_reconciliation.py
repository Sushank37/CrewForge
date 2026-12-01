"""Replay one external records case through isolated, local Streamable HTTP MCP."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import json
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from crewforge.config import CrewForgeSettings
from crewforge.public_mcp_service import create_public_mcp_app
from crewforge.storage.database import Database


def report(trace: dict, answer: str) -> None:
    """Print trace evidence without using coverage flags as semantic scores."""
    all_counts = Counter(ref for c in trace["claims"] for ref in c["requirement_refs"])
    current = {}
    for claim in sorted(trace["claims"], key=lambda item: item["version"]):
        current[claim["claim_id"]] = claim
    counts = Counter(ref for c in current.values() for ref in c["requirement_refs"])
    plan = trace.get("plan") or {}
    print("Claims per deliverable (all versions / current):")
    for item in plan.get("deliverables", []):
        ref = item["deliverable_id"]
        print(f"  {ref}: {all_counts[ref]} / {counts[ref]} — {item['text']}")
    print("Review verdicts:")
    for verdict in trace["review_verdicts"]:
        print(f"  {verdict['claim_id']}@v{verdict['claim_version']} "
              f"[{verdict['reviewer_id']}] {verdict['decision']}: {verdict['rationale']}")
        if verdict.get("required_correction"):
            print(f"    Correction: {verdict['required_correction']}")
    attempts = [e for e in trace["events"] if e["payload"].get("operation") == "worker"]
    errors = [e for e in attempts if e["event_type"] == "model_call_failed"]
    retries = [e for e in attempts if e["event_type"] == "budget_reserved"
               and e["payload"].get("attempt", 1) > 1]
    truncations = [e for e in trace["events"] if e["event_type"] == "truncation_recovery_attempted"]
    print(f"Worker failures: {len(errors)}, provider retries: {len(retries)}, "
          f"scheduler truncation recoveries: {len(truncations)}")
    for event in [*errors, *retries, *truncations]:
        print(f"  {event['event_type']}: {event['message']}")
    print("\nReleased text:\n" + answer)


def loopback_only(event, args) -> None:
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event in {"socket.connect", "socket.sendto"} and args[0].family in {
        socket.AF_INET, socket.AF_INET6,
    }:
        host = args[1][0]
    else:
        return
    if host not in (None, "localhost") and not ipaddress.ip_address(host).is_loopback:
        raise PermissionError("Replay permits only loopback connections.")


async def replay(input_path: Path, output: Path, ollama_port: int) -> None:
    raw = await asyncio.to_thread(input_path.read_bytes)
    case = json.loads(raw)
    if isinstance(case, list):
        case, = case
    # Only these two fields are exposed to the model, even if input includes other data.
    prompt, documents = case["prompt"], case["documents"]
    await asyncio.to_thread(output.mkdir, parents=True, exist_ok=False)
    endpoint = f"http://127.0.0.1:{ollama_port}"
    settings = CrewForgeSettings(
        _env_file=None, provider="ollama", model="qwen3:4b", ollama_base_url=endpoint,
        ollama_think=False, ollama_num_ctx=8192, allow_paid_runs=False,
        enable_v7_collaboration=True, enable_compact_construction=True, max_concurrency=1,
        max_model_calls_per_run=12, max_retries=0, max_output_tokens=2048,
        max_cost_per_run_usd=0, max_cumulative_cost_usd=0,
        request_timeout_seconds=90, run_deadline_seconds=300,
    )
    sys.addaudithook(loopback_only)
    async with httpx.AsyncClient(trust_env=False, timeout=90) as client:
        response = await client.get(f"{endpoint}/api/tags")
        response.raise_for_status()
        installed = next(m for m in response.json()["models"] if m["name"] == settings.model)
        response = await client.post(f"{endpoint}/api/generate", json={
            "model": settings.model, "stream": False, "keep_alive": "10m",
            "options": {"num_ctx": settings.ollama_num_ctx},
        })
        response.raise_for_status()

    def save(name: str, data: dict) -> None:
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    save("configuration.json", {
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "settings": settings.to_run_config().model_dump(mode="json"),
        "digest": installed["digest"],
    })
    db_path = output / "jobs.sqlite"
    app = create_public_mcp_app(settings=settings, db_path=db_path,
                                budget_db_path=output / "budget.sqlite")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(330):
                while not server.started:
                    if serving.done():
                        await serving
                        raise RuntimeError("Local MCP server failed to start.")
                    await asyncio.sleep(0.05)
                async with (
                    streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (rd, wr, _),
                    ClientSession(rd, wr) as session,
                ):
                    await session.initialize()

                    async def call(name: str, arguments: dict) -> dict:
                        result = await session.call_tool(name, arguments)
                        if result.isError:
                            raise RuntimeError(str(result.content))
                        return json.loads(result.content[0].text)

                    started = time.perf_counter()
                    job = await call("run_task", {
                        "prompt": prompt, "reference_documents": documents,
                        "idempotency_key": "document_diagnostic",
                    })
                    job_elapsed = time.perf_counter() - started
                    key = {"task_id": job["task_id"]}
                    save("job.json", job | {"job_id_seconds": job_elapsed})
                    print(f"Task {job['task_id']} returned in {job_elapsed:.3f} s.", flush=True)
                    while True:
                        status = await call("get_task_status", key)
                        if status["status"] not in {"queued", "running"}:
                            break
                        await asyncio.sleep(2)
                    result = await call("get_task_result", key)
                    save("result.json", result)
                    save("public-trace.json", await call("get_task_trace", key))
        finally:
            server.should_exit = True
            await serving

    db = Database(db_path)
    try:
        record = await db.get_run_trace(job["task_id"])
        if record is None:
            raise RuntimeError("The terminal job has no internal trace.")
        trace = record.model_dump(mode="json")
    finally:
        await db.close()
    save("internal-trace.json", trace)
    assert trace["prompt"] == prompt and result["usage"]["actual_cost_usd"] == 0
    print(f"Status: {result['status']}, wall time: {record.result.latency_ms / 1000:.3f} s")
    report(trace, result["answer"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="External case JSON with prompt and documents")
    parser.add_argument("output", type=Path, help="New directory for this run")
    parser.add_argument("--ollama-port", type=int, default=11518)
    args = parser.parse_args()
    asyncio.run(replay(args.input, args.output, args.ollama_port))


if __name__ == "__main__":
    main()
