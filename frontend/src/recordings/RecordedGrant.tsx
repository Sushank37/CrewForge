import { useEffect } from "react";
import { Brand } from "../components/Brand";
import { PlainAnswer } from "../components/ComparisonSummary";
import run from "./grant-2.json";
import "./recording.css";

export default function RecordedGrant() {
  useEffect(() => { document.title = "Grant 2 · Recorded comparison · CrewForge"; }, []);
  const sides = [run.team, run.single];
  const metrics = [
    ["Elapsed time", ...sides.map(s => (s.milliseconds / 1000).toFixed(2) + " s")],
    ["Model calls", ...sides.map(s => s.calls)],
    ["Total tokens", ...sides.map(s => s.tokens.toLocaleString("en-US"))],
    ["Actual cost", ...sides.map(s => "$" + s.cost.toFixed(7))],
  ];
  return <main className="recorded-grant">
    <header><a href="/" aria-label="CrewForge home"><Brand /></a><span>Recorded run</span></header>
    <h1>Grant 2: can the payment be released?</h1>
    <p>Original team and single-agent answers from 2 December 2026, using the same prompt, records and {run.team.model} model. This read-only replay uses the saved results.</p>
    <section className="compare-verdict" data-tone="team">
      <h2>The team caught a problem the single agent shipped</h2><p>{run.reason}</p>
      {run.edits.map(edit => <div key={edit.before}><strong>Team draft</strong><blockquote>{edit.before}</blockquote>
        <strong>Team release</strong><blockquote>{edit.after}</blockquote></div>)}
    </section>
    <details><summary>Original question and three supplied records</summary><p>{run.prompt}</p>
      {run.documents.map((doc,i) => <section key={doc.title}><h3>Record {i+1} · {doc.title}</h3><p>{doc.content}</p></section>)}
    </details>
    <h2>Released answers</h2>
    <div className="recorded-answers">
      <section><h3>Agent team</h3><PlainAnswer text={run.team.answer} marks={run.edits.map(e=>e.after)}/></section>
      <section><h3>Single agent</h3><PlainAnswer text={run.single.answer} marks={run.singleFindings.map(f=>f.text)}/></section>
    </div>
    <details><summary>Findings in the single-agent answer ({run.singleFindings.length})</summary>
      {run.singleFindings.map(f=><section key={f.text}><blockquote>{f.text}</blockquote><p>{f.reason}</p></section>)}
    </details>
    <details><summary>Independent team review decisions ({run.reviews.length})</summary>
      {run.reviews.map((v,i)=><section key={i}><blockquote>{v.claim}</blockquote><p><strong>{v.decision}</strong> · {v.reason}</p></section>)}
    </details>
    <h2>Recorded run measurements</h2>
    <table><thead><tr><th scope="col">Metric</th><th scope="col">Agent team</th><th scope="col">Single agent</th></tr></thead>
      <tbody>{metrics.map(([label,a,b])=><tr key={label}><th scope="row">{label}</th><td>{a}</td><td>{b}</td></tr>)}</tbody>
    </table>
  </main>;
}
