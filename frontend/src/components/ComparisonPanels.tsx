import type { Summary } from "./ComparisonSummary";
import { backing, categories, multiplier, wordingOnly, type PairTrace } from "./comparisonEvidence";

function stats(label:string, rows:[string, string | number][]) {
  return <section><h4>{label}</h4><dl className="compare-backing">{rows.map(([name,value])=>
    <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl></section>;
}
const missing = "Not tracked";
const fraction = (n:number|null, total:number) => n == null ? missing : `${n} of ${total}`;
const plural = (n:number, noun:string) => `${n} ${noun}${n === 1 ? "" : "s"}`;

export function ComparisonPanels({d,team,single}: {d:Summary; team?:PairTrace; single?:PairTrace}) {
  if (d.fx) return <p>Both runs used the same typed currency lookup. Code renders its numbers without a model call.
    {d.shared_snapshot && " Both used the same evidence snapshot."}</p>;
  if (!d.team_checks || !d.single_checks) return null;
  const tn=d.team_checks.spans, sn=d.single_checks.spans;
  const a=backing(d.team_answer ?? "",tn,team);
  const b=backing(d.single_answer ?? "",sn,single);
  const arithmetic=team?.tools?.filter(t=>t.tool_name==="arithmetic");
  const compared=arithmetic?.filter(t=>typeof t.matches_proposed==="boolean");
  const sourceCount = team?.sources ?? (team?.evidence && new Set(team.evidence
    .filter(e => e.source_ref && ["user_supplied_document","user_prompt"].includes(e.source_type))
    .map(e=>e.source_ref)).size);
  const dateErrors=d.team_checks.findings.filter(f=>f.kind==="date").length;
  const edits=d.changes?.filter(c=>c.change==="rewritten" || c.change==="repaired");
  const additions=d.team_marks?.filter(text=>!edits?.some(e=>e.after===text));
  const wording=edits?.filter(e=>wordingOnly(e.before,e.after)).length;
  const wordingConfirmed=edits && edits.length>0 && wording===edits.length && d.removed===0 &&
    additions?.length===0 && !d.flagged_release && d.checked!=null && !!d.reviewed;
  return <>
    <h3>What backs each answer</h3>
    <div className="compare-methods">
      {stats("Single agent", [
        ["Claims in the released answer",sn],["With an independent reviewer verdict",fraction(0,sn)],
        ["With a matching evidence quote",fraction(b.backed,sn)],["Review marks unverified material","No"],
      ])}
      {stats("Agent team", [
        ["Claims in the released answer",tn],["With a matched independent verdict",fraction(a.reviewed,tn)],
        ["With a reviewer-checked evidence quote",fraction(a.reviewedQuotes,tn)],["Review marks unverified material",
          !d.caveats ? missing : d.caveats.length ? `Yes (${d.caveats.length} listed)` : "None listed"],
      ])}
    </div>
    <p className="compare-note">Single-agent counts use free checks on its released answer. It has no independent review step. Quote counts require a literal match in a cited record excerpt. Verdict counts require matching claim text and version.</p>
    <h3>How the team’s process went on this question</h3>
    <ol className="compare-timeline">
      <li><strong>Draft</strong><span>{a.draft == null ? "Draft claim count not tracked." : `${plural(a.draft,"claim")} extracted from the draft.`}</span></li>
      <li><strong>Code checks</strong><span>{d.checked==null ? "Claim checks not tracked." : `${plural(d.checked,"claim")} checked.`}{" "}
        {a.quotes ? `${a.quotes.matches} of ${a.quotes.total} cited quotes in the released text matched available record excerpts. ` : "Quote matches not tracked. "}
        {a.linkedQuotes!=null && `The trace links ${plural(a.linkedQuotes,"verified reviewer quote")} to reviewed claims. `}
        {arithmetic ? `${plural(arithmetic.filter(t=>t.success).length,"successful arithmetic tool execution")} of ${arithmetic.length}. ` : "Arithmetic tools not tracked. "}
        {compared?.length ? `${compared.filter(t=>t.matches_proposed).length} of ${compared.length} recorded comparisons matched the proposed value. ` : ""}
        {d.team_checks.verified} standalone equalities recomputed correctly in the released answer; {d.team_checks.findings.filter(f=>f.kind==="arithmetic").length} mismatched. Date checks: {dateErrors} flagged; total checked not tracked.</span></li>
      <li><strong>Independent review</strong><span>{a.approved==null ? "Approval count not tracked." : `${plural(a.approved,"claim version")} approved.`}{" "}
        {d.objections ? `${plural(d.objections.length,"recorded objection")} across checks and review${d.objections.length ? " ("+categories(d)+")" : ""}.` : "Objections not tracked."}</span></li>
      <li><strong>Repair</strong><span>{edits ? `${plural(edits.length,"claim")} rewritten.` : "Rewrites not tracked."}
        {additions?.length ? ` ${plural(additions.length,"addition")} in the release.` : ""}</span></li>
      <li><strong>Release</strong><span>{d.removed==null ? "Withheld count not tracked." : `${plural(d.removed,"claim")} removed from the draft.`}{" "}
        {sourceCount==null ? "Source count not tracked." : team?.sources!=null ? `${plural(sourceCount,"source")} listed.` : `${plural(sourceCount,"distinct input source")} in trace evidence.`}</span></li>
    </ol>
    {wordingConfirmed ? <p><strong>It confirmed the answer:</strong> 0 changes to the conclusion, {`${wording} wording ${wording === 1 ? "fix" : "fixes"}`}.</p> :
      edits && edits.length===0 && additions?.length===0 && !d.removed && !d.caveats?.length ? <p>The trace records no edits to the draft.</p> : !!(edits?.length || additions?.length || d.removed || d.caveats?.length) && <div><strong>What changed</strong>
      {d.changes?.map((e,i)=><details key={i}><summary>{e.change}</summary>{e.before && <blockquote>{e.before}</blockquote>}{e.after && <p>{e.after}</p>}</details>)}
      {additions?.map((s,i)=><blockquote key={i}>{s}</blockquote>)}</div>}
  </>;
}

export function TieContext({d,tie}: {d:Summary; tie:boolean}) {
  const cost=multiplier(d.team?.cost,d.single?.cost), time=multiplier(d.team?.ms,d.single?.ms);
  return <><h3>{tie ? "Why this matters when answers tie" : "How to read this comparison"}</h3><div className="compare-context">
    <p><strong>You can check it.</strong> Inspect recorded verdicts, source excerpts and edits for the claims they cover.</p>
    <p><strong>What review caught and missed.</strong> In seven blind pairs the team was ahead 3 times, tied 2 times and behind 2 times. The table includes both losses.</p>
    <p><strong>What it couldn’t verify.</strong> Look for explicit caveats and checks without a recorded result.</p>
    <p><strong>The price.</strong> {cost ? `The team cost ${cost} times as much here.` : "Cost ratio unavailable."}{" "}
      {time ? `It took ${time} times as long.` : "Time ratio unavailable."}</p>
    <p>One run is one example, not proof.</p>
  </div></>;
}
