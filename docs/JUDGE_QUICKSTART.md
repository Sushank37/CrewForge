# Judge quickstart

**Public Streamable HTTP endpoint**

[https://crewforge-production-1e4fcb21.up.railway.app/mcp](https://crewforge-production-1e4fcb21.up.railway.app/mcp)

CrewForge requires no login, password, API key or token. Leave authentication and headers blank. Your AI assistant may require its own account.

1. In a remote-MCP assistant such as GitHub Copilot Chat, choose **MCP: Add Server → HTTP** and enter the public URL above.
2. Ask the assistant to call `run_task` once with your task and any reference documents. Save the returned task ID.
3. Poll `get_task_status` until it finishes. Use `get_task_result` for the answer and sources and `get_task_trace` to see who did what.
4. Call `run_single_agent` with the identical prompt and documents. Compare its result with the team’s answer. Use `cancel_task` if you need to stop a queued or running job.

You can also use the [guest website](https://crewforge-production-1e4fcb21.up.railway.app/). Choose **Continue as Guest** and open **Agent activity** to see the team. **More → Compare with single agent** reuses the finished turn’s inputs. Use public-safe tasks for anonymous judging.
