import type { Summary } from "./ComparisonSummary";
import { backing, categories, multiplier, suppliedRecords, wordingOnly, type PairTrace } from "./comparisonEvidence";

function stats(label:string, rows:[string, string | number | null][]) {
  return <section><h4>{label}</h4><dl className="compare-backing">{rows.filter(([,value])=>value != null).map(([name,value])=>
    <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl></section>;
}
const fraction = (n:number|null, total:number) => n == null ? null : `${n} of ${total}`;
const plural = (n:number, noun:string) => `${n} ${noun}${n === 1 ? "" : "s"}`;

export function ComparisonPanels({d,team,single,prompt=""}: {d:Summary; prompt?:string; team?:PairTrace; single?:PairTrace}) {
  if (d.fx) return <p>Both runs used the same typed currency lookup. Code renders its numbers without a model call.
    {d.shared_snapshot && " Both used the same evidence snapshot."}</p>;
  if (!d.team_checks || !d.single_checks) return null;
  const tn=d.team_checks.spans, sn=d.single_checks.spans;
  const records=suppliedRecords(prompt,[...(team?.evidence ?? []), ...(single?.evidence ?? [])]);
  const a=backing(d.team_answer ?? "",tn,team,records);
  const b=backing(d.single_answer ?? "",sn,single,records);
  const arithmetic=team?.tools?.filter(t=>t.tool_name==="arithmetic");
  const compared=arithmetic?.filter(t=>typeof t.matches_proposed==="boolean");
  const sourceCount = team?.sources ?? (team?.evidence && new Set(team.evidence
    .filter(e => e.source_ref && ["user_supplied_document","user_prompt"].includes(e.source_type))
    .map(e=>e.source_ref)).size);
  const discarded=team?.events?.filter(e=>e.event_type==="draft_repair_discarded").length;
  const dateErrors=d.team_checks.findings.filter(f=>f.kind==="date").length;
  const edits=d.changes?.filter(c=>c.change==="rewritten" || c.change==="repaired");
  const additions=d.team_marks?.filter(text=>!edits?.some(e=>e.after===text));
  const wording=edits?.filter(e=>wordingOnly(e.before,e.after)).length;
  const wordingConfirmed=edits && edits.length>0 && wording===edits.length && d.removed===0 &&
    additions?.length===0 && !d.flagged_release && d.checked!=null && !!d.reviewed;
  const arithmeticErrors=d.team_checks.findings.filter(f=>f.kind==="arithmetic").length;
  const hasCitations=!!(a.cited || b.cited);
  const steps: [string, (string | undefined)[]][] = [
    ["Draft", [a.draft == null ? undefined : `${plural(a.draft,"claim")} in the original team draft.`]],
    ["Code checks", [
      `Automatic checks inspected ${plural(tn,"claim")} in the released team answer.`,
      a.quotes?.total ? `${a.quotes.matches} of ${a.quotes.total} cited quotes matched a record excerpt.` : undefined,
      arithmetic?.length ? `${arithmetic.filter(t=>t.success).length} of ${arithmetic.length} arithmetic tool executions succeeded.` : undefined,
      compared?.length ? `${compared.filter(t=>t.matches_proposed).length} of ${compared.length} recorded comparisons matched the proposed value.` : undefined,
      d.team_checks.verified || arithmeticErrors ? `Released standalone equalities: ${d.team_checks.verified} correct, ${arithmeticErrors} incorrect.` : undefined,
      dateErrors ? `${plural(dateErrors,"date-order finding")} in the team answer.` : undefined,
    ]],
    ["Independent review", [
      a.reviewed == null ? undefined : `${a.reviewed} of ${tn} released team claims have a matched reviewer verdict.`,
      d.objections ? `${plural(d.objections.length,"team objection")} across checks and review${d.objections.length ? " ("+categories(d)+")" : ""}.` : undefined,
    ]],
    ["Repair", [edits && `${plural(edits.length,"team claim")} rewritten in the release.`,
      discarded ? `${plural(discarded,"proposed team repair")} discarded before release.` : undefined,
      additions?.length ? `${plural(additions.length,"addition")} in the team release.` : undefined]],
    ["Release", [d.removed == null ? undefined : `${plural(d.removed,"claim")} removed from the team draft.`,
      sourceCount == null ? undefined : team?.sources!=null ? `${plural(sourceCount,"source")} listed in the team result.` : `${plural(sourceCount,"distinct input source")} in team trace evidence.`]],
  ];
  return <>
    <h3>What backs each answer</h3>
    <div className="compare-methods">
      {stats("Single agent", [
        ["Independent reviewer verdict",fraction(0,sn)],["Claims in the released answer",sn],
        ["Independent review step","none"],["Claims that cite a supplied record",hasCitations ? fraction(b.cited,sn) : null],
        ["Claims with a matching evidence quote",fraction(b.backed,sn)],["Marks unverified material","no review step"],
      ])}
      {stats("Agent team", [
        ["Independent reviewer verdict",fraction(a.reviewed,tn)],["Claims in the released answer",tn],
        ["Independent review step",a.reviewed ? "recorded" : null],
        ["Claims that cite a supplied record",hasCitations ? fraction(a.cited,tn) : null],
        ["Claims with a reviewer-checked evidence quote",fraction(a.reviewedQuotes,tn)],
        ["Marks unverified material",d.caveats ? d.caveats.length ? `${d.caveats.length} flagged` : "nothing flagged" : null],
      ])}
    </div>
    <p className="compare-note">Counts use each side’s released answer. A team verdict must match the claim text and version. Single-agent counts use automatic checks only.</p>
    <h3>How the team’s process went on this question</h3>
    <ol className="compare-timeline">{steps.map(([label,details])=>{
      const text=details.filter(Boolean).join(" ");
      return text && <li key={label}><strong>{label}</strong><span>{text}</span></li>;
    })}</ol>
    {wordingConfirmed ? <p><strong>It confirmed the answer:</strong> 0 changes to the conclusion, {`${wording} wording ${wording === 1 ? "fix" : "fixes"}`}.</p> :
      edits && edits.length===0 && additions?.length===0 && d.removed===0 && d.caveats?.length===0 ? <p>The trace records no edits to the draft.</p> : !!(edits?.length || additions?.length || d.removed || d.caveats?.length) && <div><strong>What changed</strong>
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
