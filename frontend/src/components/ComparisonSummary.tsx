import { Fragment, useEffect, useState } from "react";
import { api } from "../api";
import { guestRequest } from "../guest";
import { ComparisonPanels, TieContext } from "./ComparisonPanels";
import { sameConclusion, wordingOnly, type PairTrace } from "./comparisonEvidence";
import "./comparisonSummary.css";

interface Finding { text: string; kind: string; reason: string; why: string }
interface Checks { findings: Finding[]; verified: number; unknown: number; spans: number }
export interface Summary {
  team?: {ms: number | null; cost?: number | null}; single?: {ms: number | null; cost?: number | null};
  verdict: "team" | "tie" | "single" | "unknown"; reason: string;
  team_checks?: Checks; single_checks?: Checks; objections?: Finding[];
  changes?: { before?: string; after?: string; change: string; reason?: string }[];
  caveats?: {statement?: string; reason?: string}[]; released_objections?: Finding[];
  team_marks?: string[]; shared_snapshot?: boolean; fx?: boolean; removed?: number; flagged_release?: boolean;
  checked?: number | null; reviewed?: number | null; repairs?: number | null;
  team_answer?: string; single_answer?: string;
}
export function useSummary(teamId: string, singleId: string, ready: boolean, guest: boolean) {
  const key = JSON.stringify([teamId, singleId, guest]);
  const [data, setData] = useState<{key: string; value: Summary} | null>(null);
  useEffect(() => {
    if (!ready) return;
    let active = true;
    const request = guest ? guestRequest<Summary>(`/jobs/${encodeURIComponent(teamId)}/comparison/${encodeURIComponent(singleId)}`)
      : api.comparisonSummary(singleId);
    request.then(value => { if (active) setData({key,value}); }).catch(() => {
      if (active) setData({key, value:{verdict:"unknown", reason:"The comparison trace is unavailable."}});
    });
    return () => { active = false; };
  }, [key, teamId, singleId, ready, guest]);
  return ready && data?.key === key ? data.value : null;
}

export function PlainAnswer({text, marks = []}: {text: string; marks?: string[]}) {
  const ranges: {start:number; end:number}[] = [];
  for (const mark of new Set(marks.filter(Boolean))) {
    let start = text.indexOf(mark);
    while (start >= 0) {
      ranges.push({start, end:start+mark.length});
      start = text.indexOf(mark,start+mark.length);
    }
  }
  ranges.sort((a,b) => a.start-b.start || b.end-a.end);
  let cursor = 0;
  const parts = [];
  const lines = (s: string) => s.split("\n").map((line,i) => <Fragment key={i}>{i>0 && <br/>}{line}</Fragment>);
  for (const {start,end} of ranges) {
    if (start < cursor) continue;
    parts.push(<Fragment key={start}>{lines(text.slice(cursor,start))}<u>{lines(text.slice(start,end))}</u></Fragment>);
    cursor=end;
  }
  return <div className="md-root compare-answer">{parts}{lines(text.slice(cursor))}</div>;
}

const grades = [
  ["Grant 1","Behind","The team omitted citations."],
  ["Grant 2","Ahead","The single agent inferred a pronoun absent from the records."],
  ["Grant 3","Tie","Same scored content. The team kept a visible caveat."],
  ["Grant 4","Tie","Both answers earned the same grade."],
  ["Calibration 1","Ahead","The single agent asked for two extra signatures. The team counted the existing one."],
  ["Calibration 2","Behind","The team lost the sentence naming the counted signer."],
  ["Calibration 3","Ahead","The single agent inferred pronouns absent from the records."],
];
const checkNames: Record<string,string> = {arithmetic:"Exact arithmetic",date:"Date order",citation:"Citation lookup",quotation:"Quotation lookup",live:"Live-data check",attribute:"Record attribution",review:"Independent review",deterministic:"Deterministic check"};

function Findings({items,label}: {items:Finding[]; label:string}) {
  return <>{items.map((f,i) => <article className="compare-finding" key={i}>
    <small>{label} · {checkNames[f.kind] ?? "Recorded check"}</small>
    <blockquote>{f.text}</blockquote><p>{f.reason}</p><small>{f.why}</small>
  </article>)}</>;
}
export function ComparisonSummary({data, pending, failed, metrics, team, single, prompt}: {
  team?: PairTrace; single?: PairTrace; prompt?: string;
  data: Summary | null; pending:boolean; failed:boolean; metrics:React.ReactNode;
}) {
  const [expanded,setExpanded]=useState(false);
  const d=data;
  const issues=(d?.objections?.length??0)+(d?.team_checks?.findings.length??0)+(d?.single_checks?.findings.length??0);
  const countsAvailable = d?.checked != null && d.checked > 0 && d.reviewed != null && d.reviewed > 0
    && d.team_checks && d.single_checks && d.objections && d.changes;
  const clean = countsAvailable && !d.fx && !d.flagged_release && !d.removed
    && !d.team_checks?.findings.length && !d.single_checks?.findings.length;
  const repairs = d?.changes?.filter(edit => edit.change === "repaired" || edit.change === "rewritten").length ?? 0;
  const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;
  const noProblems = "No problems found by the automatic checks in either answer.";
  const same = d?.team_checks && d.single_checks && d.team_checks.spans > 0 && d.single_checks.spans > 0
    && !d.flagged_release && !d.removed && !d.fx && d.verdict !== "team"
    && !d.team_checks.findings.length && !d.single_checks.findings.length
    && (d.team_answer === d.single_answer || !team?.evidence?.some(e=>e.source_type==="user_supplied_document"))
    && d.team_answer && d.single_answer && sameConclusion(d.team_answer,d.single_answer,prompt);
  const contentEdit = d?.changes?.some(e=>(e.change==="rewritten" || e.change==="repaired") && !wordingOnly(e.before,e.after));
  const hasAdditions = d?.team_marks?.some(text=>!d.changes?.some(e=>e.after===text));
  const tie = !!same && !contentEdit && !hasAdditions;
  const fxTie = d?.fx && d.verdict==="tie" && !!d.shared_snapshot;
  const unknown = d?.team_checks && d.single_checks ? d.team_checks.unknown + d.single_checks.unknown : 0;
  const findings = d?.single_checks && <>
      <h3>Problems found</h3>
      <p>{d.objections && `${d.objections.length} recorded team objections ·`} {d.single_checks.findings.length} findings in the single-agent answer</p>
      {!issues && <p>No objection or failed check was recorded in the available data.</p>}
      <Findings label="Team draft" items={d.objections??[]}/><Findings label="Team release" items={d.team_checks?.findings??[]}/>
      {!!d.released_objections?.length && <details><summary>Objections also present in the release ({d.released_objections.length})</summary><Findings label="Team release" items={d.released_objections}/></details>}
      <Findings label="Single-agent release" items={d.single_checks.findings}/>
    </>;
  return <section className="compare-summary" aria-label="Why this comparison matters">
    <h2>Why this comparison matters</h2>
    <div className="compare-verdict" data-tone={d?.verdict ?? "unknown"}>
      <h3>{failed ? "The single-agent answer is unavailable" : pending ? "Waiting for the single agent" :
        tie ? "Same answer from both. The difference is the evidence behind it." :
        fxTie ? "Both runs returned the same typed result" :
        clean && (contentEdit || hasAdditions) ? "The team revised its draft before release" : clean ? noProblems : !d ? "Loading comparison" :
        d.verdict==="unknown" ? (countsAvailable ? "The checks found issues to inspect" : "Not enough data") : d.verdict==="tie" ? "No difference on this question" :
        d.verdict==="single" ? (d.flagged_release ? "The team release carries a qualification" : d.removed ? "The team removed draft content" : "The single agent did as well or better here") : "The team caught a problem the single agent shipped"}</h3>
      <p>{failed ? "There are no two released answers to compare." : pending ? "The comparison will update when both answers are available." :
        clean ? `The team released ${count(d.team_checks!.spans, "claim")}, raised ${count(d.objections!.length, "objection")} and made ${count(repairs, "repair")}.` :
        d?.reason ?? "Waiting for the stored traces."}</p>
      {tie && <p>Both released answers state the same result. The automatic checks flagged neither answer.</p>}
      {clean && d.verdict !== "unknown" && <p>{d.reason}</p>}
    </div>
    {d?.single_checks && <>
      {!tie && findings}
      {!!d.caveats?.length && <details><summary>Statements carrying a caveat ({d.caveats.length})</summary>{d.caveats.map((c,i)=><p key={i}>{c.statement} {c.reason}</p>)}</details>}
      <ComparisonPanels d={d} team={team} single={single} prompt={prompt}/>
      {tie && issues>0 && <details><summary>Inspect the recorded objections ({issues})</summary>{findings}</details>}
      <TieContext d={d} tie={!!tie || d.verdict==="tie"}/>
    </>}
    <h3>Run measurements</h3>{metrics}
    {!pending && !failed && d && !d.fx && <footer className="compare-count-notes">
      {unknown > 0 && <p>Automatic checks could not parse {unknown} {unknown === 1 ? "passage" : "passages"} for a conclusive result ({d.team_checks?.unknown} team, {d.single_checks?.unknown} single agent). That is not a finding of an error. Team passages with a matched verdict received independent review. Single-agent passages received no reviewer check.</p>}
      {/* The trace records date-order findings, but no count of date comparisons attempted. */}
      <p>Some counts are not recorded in this run's trace.</p>
    </footer>}
    <h3>What this means and what it doesn’t</h3>
    <p>One run is one example. These checks can identify specific errors. They cannot grade the entire answer.</p>
    <details onToggle={e=>setExpanded(e.currentTarget.open)}><summary>Blind evaluation of seven pairs · 3 ahead, 2 tied, 2 behind</summary>
      {expanded && <table><caption>Blind grading, AI-assisted, against answer keys written before the runs</caption><thead><tr><th>Pair</th><th>Team result</th><th>Grading evidence</th></tr></thead>
        <tbody>{grades.map(([name,outcome,note])=><tr key={name}><th scope="row">{name}</th><td>{outcome}</td><td>{note}</td></tr>)}</tbody></table>}
    </details>
  </section>;
}
