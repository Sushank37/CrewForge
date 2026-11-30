import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { InterfaceIcon } from "./InterfaceIcon";
import { FullBodyCharacter } from "../characters/FullBodyCharacter";
import {
  OFFICE_DOOR,
  OfficePacket,
  OfficeSimState,
  applyTraceToOffice,
  classifyReleaseOutcome,
  computeOfficeLayout,
  createInitialOfficeState,
  stepOfficeSimulation,
} from "../office/officeEngine";
import type { OperationalState, ReleaseOutcome } from "../office/officeEngine";
import type { TracePayload } from "../types";

interface AiOfficeProps {
  trace: TracePayload | null;
  isRunning: boolean;
  mode: "network" | "baseline";
}

export function isVerificationBlocked(trace: TracePayload | null): boolean {
  return classifyReleaseOutcome(trace) === "blocked";
}

export function deriveStage(trace: TracePayload | null, isRunning: boolean): {
  step: number;
  blocked: boolean;
  releaseOutcome: ReleaseOutcome;
  headline: string;
  subline: string;
  leadBubble: string;
} {
  if (!trace) {
    if (isRunning) {
      return {
        step: 1,
        blocked: false,
        releaseOutcome: "none",
        headline: "Your AI Team is assembling...",
        subline: "Lead is analyzing the prompt and forming the team.",
        leadBubble: "Analyzing prompt & planning...",
      };
    }
    return {
      step: 0,
      blocked: false,
      releaseOutcome: "none",
      headline: "CrewForge AI Office",
      subline: "Ask a question below to watch your dynamic team collaborate in real time.",
      leadBubble: "Ready when you are.",
    };
  }

  const events = trace.execution_events || [];
  const types = new Set(events.map((e) => e.event_type));
  const status = String(trace.status || "").toLowerCase();
  const releaseOutcome = classifyReleaseOutcome(trace);
  const blocked = releaseOutcome === "blocked";

  if (status === "cancelled") {
    return {
      step: 4,
      blocked: false,
      releaseOutcome: "none",
      headline: "Run cancelled",
      subline: "Execution was stopped.",
      leadBubble: "Cancelled.",
    };
  }
  if (status === "failed" || types.has("run_failed")) {
    return {
      step: 4,
      blocked: true,
      releaseOutcome: "blocked",
      headline: "Execution Failed",
      subline: "Run failed — inspect the error or Mission Control trace for details.",
      leadBubble: "Execution failed.",
    };
  }
  if ((status === "completed" || status === "partial" || types.has("run_completed")) && blocked) {
    const isIncomplete = status === "partial" && trace.honesty_gate?.release_mode !== "blocked";
    return {
      step: 4,
      blocked: true,
      releaseOutcome: "blocked",
      headline: isIncomplete
        ? "Incomplete Execution (No Verified Release)"
        : "Verification Blocked Release",
      subline: isIncomplete
        ? "Execution ended early and no verified claims were released."
        : "Honesty Gate blocked release; no verified claims could be delivered.",
      leadBubble: isIncomplete
        ? "Incomplete execution — no verified release."
        : "Release blocked by Honesty Gate.",
    };
  }
  if (status === "completed" || status === "partial" || types.has("run_completed")) {
    if (String(trace.mode || "").toLowerCase() === "baseline") {
      return {
        step: 4,
        blocked: false,
        releaseOutcome: "none",
        headline: "Baseline Complete (Unverified)",
        subline: "Single-agent baseline finished without independent claim verification.",
        leadBubble: "Baseline output ready (unverified).",
      };
    }
    const isPartial = releaseOutcome === "partial";
    return {
      step: 4,
      blocked: false,
      releaseOutcome,
      headline: isPartial ? "Partial Verified Release" : "Mission Accomplished",
      subline: isPartial
        ? `${trace.roster?.length || 1} agents collaborated · verified subset released, unverified claims withheld`
        : `${trace.roster?.length || 1} agents collaborated · ${events.length} persisted events`,
      leadBubble: isPartial ? "Released verified subset." : "Verified & delivered final answer!",
    };
  }
  if (types.has("honesty_gate_evaluated") || types.has("synthesis_completed")) {
    return {
      step: 4,
      blocked,
      releaseOutcome,
      headline: "Finalizing Verified Answer...",
      subline: "Honesty Gate is checking claim provenance and release rules.",
      leadBubble: "Running Honesty Gate...",
    };
  }
  if (types.has("review_completed") || types.has("claim_revised")) {
    return {
      step: 3,
      blocked: false,
      releaseOutcome: "none",
      headline: "Reviewing Claims & Evidence...",
      subline: "Independent reviewers are verifying arithmetic and provenance.",
      leadBubble: "Checking reviewer verdicts...",
    };
  }
  if (types.has("plan_created") || types.has("task_started")) {
    return {
      step: 2,
      blocked: false,
      releaseOutcome: "none",
      headline: "Your AI Team is on it!",
      subline: "Lead has assembled the team and specialists are executing tasks.",
      leadBubble: "Coordinating specialist tasks...",
    };
  }
  return {
    step: 1,
    blocked: false,
    releaseOutcome: "none",
    headline: "Your AI Team is assembling...",
    subline: "Lead is decomposing the problem into specialist tasks.",
    leadBubble: "Planning DAG & specialists...",
  };
}

function renderDesk(
  x: number,
  y: number,
  accent: string,
  active: boolean,
  label: string,
  key: string
) {
  const desktopColor = `color-mix(in srgb, ${accent} 20%, var(--office-desk))`;
  return (
    <g key={key} transform={`translate(${x}, ${y})`}>
      <ellipse cx="2" cy="23" rx="68" ry="27" fill="var(--office-shadow)" fillOpacity=".33" />
      {/* Desk highlight when active */}
      {active && (
        <ellipse cx="0" cy="6" rx="58" ry="20" fill={accent} fillOpacity="0.08" />
      )}
      {/* Chair back behind desk */}
      <rect x="-14" y="-8" width="28" height="14" rx="5" fill="var(--office-wall)" stroke="var(--office-line)" strokeWidth="1" />
      {/* Desk surface */}
      <rect x="-58" y="6" width="116" height="29" rx="7" fill="var(--bg)" />
      <rect x="-58" y="0" width="116" height="28" rx="7" fill={desktopColor} stroke={accent} strokeOpacity={active ? ".8" : ".5"} />
      <path d="M-50 2H50" stroke="var(--text)" strokeOpacity=".22" />
      <path d="M-41 32H41" stroke={accent} strokeOpacity={active ? "1" : ".7"} strokeWidth="2.5" />
      <rect x="-52" y="22" width="104" height="7" rx="2" fill="var(--office-wall)" />
      {/* Desk legs */}
      <rect x="-46" y="28" width="6" height="12" fill="var(--outline)" />
      <rect x="40" y="28" width="6" height="12" fill="var(--outline)" />
      {/* Monitor / Laptop */}
      <rect
        x="-16"
        y="-7"
        width="32"
        height="18"
        rx="2.5"
        fill="var(--bg)"
        stroke={accent}
        strokeWidth="1.5"
      />
      <rect
        x="-13"
        y="-4"
        width="26"
        height="12"
        rx="1.5"
        fill={accent}
        fillOpacity={active ? 0.72 : 0.4}
      />
      {/* Coffee mug */}
      <rect x="26" y="4" width="7" height="7" rx="1.5" fill="var(--text)" />
      <rect x="-38" y="6" width="14" height="5" rx="1" fill="var(--outline)" />
      {/* Desk placard */}
      <text x="0" y="20" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--text)" fillOpacity="0.92">
        {label}
      </text>
    </g>
  );
}

function renderPacket(pkt: OfficePacket, nowMs: number) {
  const rawT = (nowMs - pkt.startTime) / pkt.durationMs;
  if (rawT < 0 || rawT > 1) return null;
  const t = rawT < 0.5 ? 2 * rawT * rawT : 1 - Math.pow(-2 * rawT + 2, 2) / 2;
  const ctrlX = (pkt.fromX + pkt.toX) / 2;
  const ctrlY = Math.min(pkt.fromY, pkt.toY) - 42;
  const inv = 1 - t;
  const x = inv * inv * pkt.fromX + 2 * inv * t * ctrlX + t * t * pkt.toX;
  const y = inv * inv * pkt.fromY + 2 * inv * t * ctrlY + t * t * pkt.toY;

  return (
    <g key={pkt.id} transform={`translate(${x}, ${y})`}>
      <path
        d={`M ${pkt.fromX - x} ${pkt.fromY - y} Q ${ctrlX - x} ${ctrlY - y} 0 0`}
        stroke={pkt.color}
        strokeWidth="1.6"
        strokeDasharray="4 4"
        strokeOpacity="0.55"
        fill="none"
      />
      <rect
        x="-18"
        y="-10"
        width="36"
        height="20"
        rx="5"
        fill="#0f172a"
        stroke={pkt.color}
        strokeWidth="1.6"
      />
      {pkt.kind === "message" ? (
        <path d="M-12 -5 L0 2 L12 -5" stroke={pkt.color} strokeWidth="1.4" fill="none" />
      ) : (
        <text x="0" y="3.5" textAnchor="middle" fontSize="8.5" fontWeight="700" fill="#f8fafc">
          {pkt.label}
        </text>
      )}
    </g>
  );
}

export const AiOfficeWorkspace: React.FC<AiOfficeProps> = ({ trace, isRunning, mode }) => {
  const [collapsed, setCollapsed] = useState(false);
  const [sim, setSim] = useState<OfficeSimState>(() => createInitialOfficeState());
  const [nowMs, setNowMs] = useState<number>(() => performance.now());
  const [wallNowMs, setWallNowMs] = useState<number>(() => Date.now());
  const [selectedActorId, setSelectedActorId] = useState<string | null>(null);
  const [showTimeline, setShowTimeline] = useState<boolean>(true);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const simRef = useRef<OfficeSimState>(sim);
  const rafRef = useRef<number | null>(null);

  const stage = deriveStage(trace, isRunning);
  const events = trace?.execution_events || [];
  const specialists = useMemo(
    () => (trace?.roster || []).filter((a) => a.role.toLowerCase() !== "lead"),
    [trace?.roster]
  );
  const layout = useMemo(() => computeOfficeLayout(specialists.length), [specialists.length]);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [trace?.run_id, specialists.length]);

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => {
      setWallNowMs(Date.now());
    }, 1000);
    return () => window.clearInterval(id);
  }, [isRunning]);

  const elapsed = (() => {
    if (trace?.latency_ms !== null && trace?.latency_ms !== undefined) {
      return `${(trace.latency_ms / 1000).toFixed(1)}s`;
    }
    if (isRunning && trace?.created_at) {
      const start = Date.parse(trace.created_at);
      if (!Number.isNaN(start)) {
        return `${Math.max(0, (wallNowMs - start) / 1000).toFixed(0)}s`;
      }
    }
    return isRunning ? "Live" : "—";
  })();

  const stateBadgeLabel = (st?: OperationalState): string => {
    switch (st) {
      case "active_inference":
        return "Active Inference";
      case "dependency_waiting":
        return "Dependency Wait";
      case "quota_waiting":
        return "Quota Wait";
      case "reviewing":
        return "Reviewing";
      case "revising":
        return "Revising";
      case "failed":
        return "Failed";
      case "completed":
        return "Completed";
      default:
        return "Idle";
    }
  };

  const vbWidth = layout.width / zoom;
  const vbHeight = layout.height / zoom;
  const vbX = (layout.width - vbWidth) / 2 - pan.x;
  const vbY = (layout.height - vbHeight) / 2 - pan.y;
  const selectedActor = selectedActorId ? sim.actors[selectedActorId] || null : null;

  // Ingest new trace updates (handling batched events cleanly)
  useEffect(() => {
    const t = performance.now();
    const updated = applyTraceToOffice(simRef.current, trace, isRunning, t);
    simRef.current = updated;
    setSim(updated);
    setNowMs(t);
  }, [trace, isRunning, stage.releaseOutcome]);

  // Lightweight requestAnimationFrame loop (auto-pauses when motion settles)
  useEffect(() => {
    let lastTs = performance.now();
    let active = true;

    const tick = (ts: number) => {
      if (!active) return;
      const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
      lastTs = ts;
      const { next, hasMotion } = stepOfficeSimulation(simRef.current, dt, ts);
      simRef.current = next;
      setSim(next);
      setNowMs(ts);
      if (hasMotion || isRunning) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      active = false;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [trace, isRunning]);

  const floorId = useId();
  const artifactRun = trace?.execution_events?.some((event) => event.event_type === "workspace_initialized");
  const hasAssignedVerifier = trace?.roster?.some((agent) =>
    agent.agent_ref === "verification" || (artifactRun && agent.role === "Independent model verifier"));
  const sortedActors = Object.values(sim.actors)
    .filter((actor) => !hasAssignedVerifier || actor.id !== "reviewer")
    .sort((a, b) => a.y - b.y);

  return (
    <section
      className={`office-shell ${collapsed ? "office-collapsed" : ""}`}
      aria-label="AI Office Workspace"
    >
      <div className="office-header">
        <div className="office-title-block">
          <div className="office-headline">
            {isRunning && trace?.waiting_for_provider
              ? "Waiting for Provider Quota..."
              : stage.headline}
          </div>
          <div className="office-subline">
            {isRunning && trace?.waiting_for_provider
              ? trace.waiting_reason || "Waiting for provider rate-limit reset..."
              : stage.subline}
          </div>
        </div>
        <div className="office-header-actions">
          <span
            className={`office-pill ${
              isRunning
                ? trace?.waiting_for_provider
                  ? "pill-warn"
                  : "pill-live"
                : stage.releaseOutcome === "blocked"
                ? "pill-error"
                : stage.releaseOutcome === "partial"
                ? "pill-warn"
                : stage.releaseOutcome === "full"
                ? "pill-success"
                : "pill-idle"
            }`}
          >
            <span className="pulse-dot" />
            {isRunning
              ? trace?.waiting_for_provider
                ? "Waiting for Provider"
                : "Live Execution"
              : stage.releaseOutcome === "blocked"
              ? "Release Blocked"
              : stage.releaseOutcome === "partial"
              ? "Partial Verified Release"
              : stage.releaseOutcome === "full"
              ? "Full Verified Release"
              : mode === "baseline"
              ? "Baseline"
              : "Standby"}
            {elapsed !== "—" ? ` · ${elapsed}` : ""}
          </span>
          <button
            type="button"
            className="btn-ghost btn-sm"
            onClick={() => setCollapsed((c) => !c)}
          >
            {collapsed ? "Expand Office" : "Collapse"}
          </button>
        </div>
      </div>

      {!collapsed && (
        <>
          <div className="office-controls">
            <div className="office-controls-left">
              <span className="muted" style={{ fontSize: 11.5 }}>
                {specialists.length} specialist(s) · {layout.rows} row(s)
                {trace?.usage?.model_calls != null && ` · ${trace.usage.model_calls} model call(s)`}
              </span>
              {selectedActor && (
                <button
                  type="button"
                  className="btn-ghost btn-xs"
                  onClick={() => setSelectedActorId(null)}
                >
                  Clear selection
                </button>
              )}
            </div>
            <div className="office-controls-right">
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => setShowTimeline((v) => !v)}
              >
                {showTimeline ? "Hide Timeline" : "Show Timeline"}
              </button>
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.15).toFixed(2))))}
                title="Zoom out"
              >
                −
              </button>
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                title="Fit to view"
              >
                Fit ({Math.round(zoom * 100)}%)
              </button>
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => setZoom((z) => Math.min(2.2, Number((z + 0.15).toFixed(2))))}
                title="Zoom in"
              >
                +
              </button>
            </div>
          </div>

          <div className="office-progress" aria-label="Workflow">
            {["Plan", "Assign", "Work", "Review", "Finalize"].map((label, index) => (
              <span key={label} data-reached={stage.step >= [1, 2, 2, 3, 4][index]}>
                <i aria-hidden="true" />{label}
              </span>
            ))}
          </div>
          <div
            className="office-2d-viewport"
            onWheel={(e) => {
              if (e.ctrlKey || e.metaKey || Math.abs(e.deltaY) > 0) {
                const factor = e.deltaY > 0 ? -0.08 : 0.08;
                setZoom((z) => Math.min(2.2, Math.max(0.5, Number((z + factor).toFixed(2)))));
              }
            }}
            onPointerDown={(e) => {
              if ((e.target as HTMLElement).closest("[data-actor-id]")) return;
              dragRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
            }}
            onPointerMove={(e) => {
              if (!dragRef.current) return;
              const dx = (e.clientX - dragRef.current.x) / zoom;
              const dy = (e.clientY - dragRef.current.y) / zoom;
              setPan({ x: dragRef.current.panX + dx, y: dragRef.current.panY + dy });
            }}
            onPointerUp={() => {
              dragRef.current = null;
            }}
            onPointerLeave={() => {
              dragRef.current = null;
            }}
          >
            <svg
              viewBox={`${vbX} ${vbY} ${vbWidth} ${vbHeight}`}
              className="office-2d-svg"
              role="group"
              aria-label="CrewForge 2D Miniature AI Office"
            >
              <defs>
                <linearGradient id={floorId} x2="0" y2="1">
                  <stop stopColor="var(--office-wall)" />
                  <stop offset="1" stopColor="var(--office-floor)" />
                </linearGradient>
                <pattern id={`${floorId}-tiles`} width="36" height="36" patternUnits="userSpaceOnUse">
                  <path d="M36 0H0V36" fill="none" stroke="var(--office-line)" strokeOpacity=".2" />
                </pattern>
              </defs>
              <rect width={layout.width} height={layout.height} fill={`url(#${floorId})`} />
              <rect y="82" width={layout.width} height={layout.height - 82} fill={`url(#${floorId}-tiles)`} />
              <path d={`M0 82H${layout.width}`} stroke="var(--office-line)" strokeWidth="2" />
              <path d={`M78 211H${layout.width - 43}`} stroke="var(--office-specialist)" strokeOpacity=".3" strokeDasharray="4 7" />
              <text x="32" y="49" fill="var(--text)" fontSize="14" fontWeight="650" letterSpacing="3">CREWFORGE</text>
              <text x={layout.width - 32} y="49" textAnchor="end" fill="var(--text)" fontSize="12" fontWeight="600" letterSpacing="2">AI OFFICE</text>

              {[
                { key: "lead", x: layout.leadDesk.x - 104, y: 110, width: 208, height: 94, label: "Lead workspace", palette: "lead" },
                ...Array.from({ length: layout.rows }, (_, row) => ({
                  key: `row-${row}`, x: 91, y: 258 + row * 132, width: layout.reviewBay.x - 200,
                  height: 112, label: row === 0 ? "Specialist workspace" : `Specialist workspace · ${row + 1}`, palette: "specialist",
                })),
                { key: "review", x: layout.reviewBay.x - 97, y: layout.reviewBay.y - 55, width: 194, height: 112, label: "Independent review", palette: "review" },
              ].map((area) => (
                <g key={area.key}>
                  <rect x={area.x} y={area.y} width={area.width} height={area.height} rx="15"
                    fill={`var(--office-${area.palette}-zone)`} stroke={`var(--office-${area.palette})`} strokeOpacity=".58" />
                  <rect x={area.x + 10} y={area.y + 11} width="4" height="9" rx="2" fill={`var(--office-${area.palette})`} />
                  <text x={area.x + 19} y={area.y + 19} fill={`var(--office-${area.palette})`} fontSize="10" fontWeight="700"
                    letterSpacing=".5">{area.label.toUpperCase()}</text>
                </g>
              ))}
              <g transform={`translate(${OFFICE_DOOR.x}, ${OFFICE_DOOR.y})`}>
                <rect x="-20" y="-43" width="40" height="55" rx="6" fill="var(--office-wall)" stroke="var(--office-line)" />
                <path d="M-13-35H13V6H-13Z" stroke="var(--office-line)" fill="none" />
                <circle cx="8" cy="-11" r="2" fill="var(--office-specialist)" />
                <text y="27" textAnchor="middle" fill="var(--muted)" fontSize="9">Entrance</text>
              </g>

              {/* Desks & Dynamic Workstations */}
              {renderDesk(
                layout.leadDesk.x,
                layout.leadDesk.y + 16,
                sim.actors.lead?.profile.accent ?? "var(--office-lead)",
                sim.actors.lead?.pose === "working",
                "Lead Command",
                "desk_lead"
              )}
              {layout.desks.map((d, idx) => {
                const sp = specialists[idx];
                const actor = sp ? sim.actors[sp.agent_id] : undefined;
                const isActive = actor?.operationalState === "active_inference";
                return renderDesk(
                  d.x,
                  d.y + 18,
                  actor?.profile.accent ?? "var(--office-specialist)",
                  Boolean(isActive),
                  sp ? sp.role : `Workstation ${idx + 1}`,
                  `desk_sp_${idx}`
                );
              })}
              {renderDesk(
                layout.reviewBay.x,
                layout.reviewBay.y + 18,
                sim.actors.reviewer?.profile.accent ?? "var(--office-review)",
                sim.actors.reviewer?.pose === "reviewing",
                "Review & Gate",
                "desk_review"
              )}

              {/* Clickable Depth-sorted Full-Body Characters */}
              {sortedActors.map((actor) => {
                const isSel = selectedActorId === actor.id;
                return (
                  <g
                    key={actor.id}
                    data-actor-id={actor.id}
                    className="office-actor"
                    style={{
                      "--motion-x": `${actor.targetX - actor.x}px`,
                      "--motion-y": `${actor.targetY - actor.y}px`,
                    } as React.CSSProperties}
                    role="button"
                    aria-label={`Inspect ${actor.role}`}
                    aria-pressed={isSel}
                    tabIndex={0}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        setSelectedActorId((prev) => (prev === actor.id ? null : actor.id));
                      }
                    }}
                    onClick={() => setSelectedActorId((prev) => (prev === actor.id ? null : actor.id))}
                  >
                    {isSel && (
                      <ellipse
                        cx={actor.x}
                        cy={actor.y + 22}
                        rx="28"
                        ry="9"
                        fill="none"
                        stroke="var(--accent-text)"
                        strokeWidth="2.2"
                      />
                    )}
                    <FullBodyCharacter
                      profile={actor.profile}
                      pose={actor.pose}
                      x={actor.x}
                      y={actor.y}
                      facing={actor.facing}
                      roleLabel={actor.role}
                      bubble={actor.bubble}
                    />
                  </g>
                );
              })}

              {/* Animated Document Handovers, Envelopes, and Revisions */}
              <g className="office-packets">{sim.packets.map((pkt) => renderPacket(pkt, nowMs))}</g>
            </svg>
          </div>

          {trace && sortedActors.length > 0 && (
            <div className="office-roster" aria-label="Agents in the office">
              {sortedActors.map((actor) => (
                <button type="button" key={actor.id} aria-pressed={selectedActorId === actor.id}
                  style={{ "--agent-color": actor.profile.accent } as React.CSSProperties}
                  onClick={() => setSelectedActorId((prev) => prev === actor.id ? null : actor.id)}>
                  <i aria-hidden="true" />
                  <span>{actor.role}</span>
                </button>
              ))}
            </div>
          )}

          <div className="office-ticker" aria-live="polite">
            <span className="ticker-badge"><InterfaceIcon name="activity" /> Office feed</span>
            <span className="ticker-text">{sim.lastInteractionNote}</span>
            <span className="ticker-meta">
              {sortedActors.length} in room · {events.length} events · select an agent to inspect
            </span>
          </div>

          {selectedActor && (
            <div className="office-inspector">
              <div className="office-inspector-head">
                <div>
                  <strong>{selectedActor.role}</strong>{" "}
                  <code style={{ fontSize: 11 }}>{selectedActor.id}</code>
                </div>
                <span className={`state-badge state-${selectedActor.operationalState || "idle"}`}>
                  {stateBadgeLabel(selectedActor.operationalState)}
                </span>
              </div>
              <div className="muted" style={{ fontSize: 12 }}>
                Current operation: {selectedActor.currentOperation || "Idle"}
              </div>
              {(() => {
                const tasks = (trace?.tasks || []).filter(
                  (t) => t.assigned_agent_id === selectedActor.id
                );
                const claims = (trace?.claims || []).filter(
                  (c) => c.author_agent_id === selectedActor.id
                );
                const verdicts = (trace?.review_verdicts || []).filter(
                  (v) => selectedActor.id === "reviewer" || v.reviewer_id === selectedActor.id
                );
                const workEvents = events.filter((event) =>
                  (event.actor === selectedActor.id
                    || event.payload?.recipient_id === selectedActor.id)
                  && /^(artifact_|artifacts_consumed|tool_executed|task_reassigned)/.test(event.event_type)
                ).slice(-6);
                return (
                  <div className="office-inspector-grid">
                    {tasks.length > 0 && (
                      <div>
                        <strong>Tasks ({tasks.length}):</strong>{" "}
                        {tasks.map((t) => `${t.title || t.task_id} [${t.status}]`).join(" · ")}
                      </div>
                    )}
                    {claims.length > 0 && (
                      <div>
                        <strong>Claims ({claims.length}):</strong>{" "}
                        {claims.map((c) => `${c.claim_id}@v${c.version} (${c.status})`).join(" · ")}
                      </div>
                    )}
                    {workEvents.length > 0 && (
                      <div>
                        <strong>Artifact and tool activity</strong>
                        <ul>
                          {workEvents.map((event, index) => (
                            <li key={event.event_id || event.seq || index}>
                              {event.message || event.event_type}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {verdicts.length > 0 && (
                      <div>
                        <strong>Verdicts ({verdicts.length}):</strong>{" "}
                        {verdicts
                          .slice(-4)
                          .map((v) => `${v.claim_id}: ${v.decision || v.verdict}`)
                          .join(" · ")}
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>
          )}

          {showTimeline && events.length > 0 && (
            <div className="office-timeline" aria-label="Live Activity Timeline">
              <h3 className="office-timeline-title"><InterfaceIcon name="clock" /> Execution timeline</h3>
              {events
                .slice(-12)
                .reverse()
                .map((ev, idx) => (
                  <div key={ev.event_id || `${ev.seq}_${idx}`} className="office-timeline-row">
                    <span className="timeline-seq">#{ev.seq}</span>
                    <span className="timeline-type" title={ev.event_type}>{ev.event_type.replaceAll("_", " ")}</span>
                    <span className="timeline-actor">{ev.actor || "system"}</span>
                    <span className="timeline-msg">{ev.message || ""}</span>
                  </div>
                ))}
            </div>
          )}
        </>
      )}
    </section>
  );
};
