import { useEffect, useRef, useState } from "react";
import { Brand } from "./Brand";
import { InterfaceIcon } from "./InterfaceIcon";
import type { ThemeMode } from "../types";
import "./connectPage.css";

const tools = [
  ["run_task", "Submit a question to the agent team and receive a task ID immediately."],
  ["get_task_status", "Check the current state, progress, and execution stage."],
  ["get_task_result", "Retrieve the final answer, sources, verification, and unresolved requirements."],
  ["get_task_trace", "Inspect agent roles, assignments, messages, calculations, and review decisions."],
  ["run_single_agent", "Submit the same prompt and documents to one agent for comparison. Returns its own task ID."],
  ["cancel_task", "Request cancellation of a queued or running task."],
] as const;

const examples = [
  ["Verify tool discovery", "List CrewForge’s available MCP tools without calling any of them."],
  ["Run the agent team", "Call CrewForge’s run_task with prompt: \"Compare two ways to shorten a weekly project meeting. Recommend one and explain the trade-offs.\" Save the task_id. Poll get_task_status until the task finishes, then use get_task_result to show the answer, sources, and verification. Use get_task_trace to summarize each agent’s contribution."],
  ["Compare with a single agent", "Call CrewForge’s run_single_agent with the identical prompt and reference_documents. Save the new task_id, poll it separately, then compare both answers and their reported usage."],
] as const;

function CopyButton({ value, label }: { value: string; label: string }) {
  const [status, setStatus] = useState<"copied" | "failed" | null>(null);

  return <div className="connect-copy">
    <button type="button" className="public-secondary" onClick={async () => {
      try {
        await navigator.clipboard.writeText(value);
        setStatus("copied");
      } catch {
        setStatus("failed");
      }
    }}><InterfaceIcon name="copy" /> {status === "copied" ? "Copied" : label}</button>
    <span role="status" className={status === "failed" ? "connect-copy-error" : "connect-copy-status"}>
      {status === "copied" ? "Copied to clipboard." : status === "failed" ? "Select and copy the text manually." : ""}
    </span>
  </div>;
}

export function ConnectPage({ onBack, theme, onToggleTheme }: {
  onBack: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus({ preventScroll: true }), []);

  const endpoint = new URL("/mcp", window.location.origin).href;
  const config = JSON.stringify({ mcpServers: { CrewForge: { type: "http", url: endpoint, tools: ["*"] } } }, null, 2);

  return <div className="public-shell connect-shell">
    <header className="public-header">
      <Brand />
      <nav aria-label="Connection page">
        <button type="button" className="public-secondary" onClick={onBack}>Back to Chat</button>
        <button type="button" className="public-secondary" onClick={onToggleTheme}>
          {theme === "dark" ? "Light mode" : "Dark mode"}
        </button>
      </nav>
    </header>
    <main className="connect-main">
      <div className="connect-intro">
        <h1 tabIndex={-1} ref={heading}>Connect CrewForge to your AI assistant</h1>
        <p>Give your AI assistant access to a coordinated team of AI specialists through the Model Context Protocol.</p>
      </div>

      <section id="judge-connect" className="public-card connect-section" aria-labelledby="connection-heading">
        <h2 id="connection-heading">Connection details</h2>
        <dl className="connect-facts">
          <div><dt>MCP server name</dt><dd>CrewForge</dd></div>
          <div><dt>Transport</dt><dd>Streamable HTTP</dd></div>
        </dl>
        <div className="connect-endpoint">
          <div><span>Server URL</span><code>{endpoint}</code></div>
          <CopyButton value={endpoint} label="Copy URL" />
        </div>
        <p><InterfaceIcon name="lock" /> No CrewForge login, API key or token required. Your AI assistant may require its own account.</p>
      </section>

      <section className="connect-section" aria-labelledby="copilot-heading">
        <h2 id="copilot-heading">GitHub Copilot setup</h2>
        <ol>
          <li>Update VS Code and open the Command Palette. Choose <strong>MCP: Add Server</strong>.</li>
          <li>Choose <strong>HTTP</strong>, paste the server URL above, and name the server <strong>CrewForge</strong>.</li>
          <li>Choose <strong>Global → Copilot Global</strong> for personal use, or workspace-root <code>.mcp.json</code> when sharing with your team if VS Code offers it.</li>
          <li>Open Copilot Chat, select Copilot, and enable the CrewForge tools in the tools picker.</li>
          <li>Open <strong>MCP: List Servers</strong> or check the tool picker to verify discovery. Discovery does not submit a CrewForge task.</li>
        </ol>
        <details>
          <summary>Copilot configuration example</summary>
          <p>Use this JSON in your Copilot Global <code>mcp-config.json</code> or workspace-root <code>.mcp.json</code>.</p>
          <pre className="code-pre"><code>{config}</code></pre>
          <CopyButton value={config} label="Copy configuration" />
        </details>
        <a href="https://code.visualstudio.com/docs/agent-customization/mcp-servers">VS Code MCP documentation</a>
      </section>

      <section className="connect-section" aria-labelledby="tools-heading">
        <h2 id="tools-heading">Available tools</h2>
        <p>Both submission tools require <code>prompt</code> and accept optional <code>reference_documents</code> (strings or objects with <code>title</code> and <code>content</code>) and <code>idempotency_key</code>. The other four tools take <code>task_id</code>.</p>
        <dl className="connect-tools">
          {tools.map(([name, description]) => <div key={name}>
            <dt><code>{name}</code></dt><dd>{description}</dd>
          </div>)}
        </dl>
      </section>

      <section className="connect-section" aria-labelledby="walkthrough-heading">
        <h2 id="walkthrough-heading">Execution walkthrough</h2>
        <p>Use the examples in your assistant when ready. The team and single-agent submissions can consume inference budget.</p>
        {examples.map(([label, instruction]) => <details key={label}>
          <summary>{label}</summary>
          <p>{instruction}</p>
          <CopyButton value={instruction} label="Copy instructions" />
        </details>)}
      </section>

      <section className="connect-section" aria-labelledby="troubleshooting-heading">
        <h2 id="troubleshooting-heading">Troubleshooting</h2>
        <dl className="connect-tools">
          <div><dt>Server or tools missing</dt><dd>Update VS Code, check the configuration scope and server enablement, then check MCP server output for startup or discovery errors.</dd></div>
          <div><dt>Connection fails</dt><dd>Use the exact server URL above with Streamable HTTP. Leave CrewForge authentication fields blank.</dd></div>
          <div><dt>Task still queued or running</dt><dd>Keep the returned task ID and poll its status. Use that same ID to retrieve results or traces after execution.</dd></div>
          <div><dt>Service unavailable or budget exceeded</dt><dd>Check the reported error. If public execution is paused or the budget is exhausted, wait for availability before submitting again.</dd></div>
        </dl>
      </section>
    </main>
  </div>;
}
