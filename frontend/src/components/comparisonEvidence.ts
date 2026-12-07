import type { TraceClaim, TraceEvent, TraceEvidence, TraceTool, TraceVerdict } from "../types";
import type { Summary } from "./ComparisonSummary";

export interface PairTrace {
  events?: (TraceEvent & {details?: Record<string, unknown>})[];
  claims?: (TraceClaim & {evidence?: TraceEvidence[]})[];
  verdicts?: TraceVerdict[];
  evidence?: TraceEvidence[];
  tools?: TraceTool[];
  sources?: number;
}

const citation = /(?<=\s)[\[(]((?:\s*(?:doc|up)_\d+\s*[,;–—-]?)+)[\])]/gi;
const normalize = (s: string) => s.trim().replace(/\s+/g, " ");

// Match the released prose spans used by draft_spans. Refuse counts if the
// server's span count differs. Do not assign one verdict to a paraphrase.
function passages(answer: string) {
  return answer.split(/\n[ \t]*\n|\n(?=[ \t]*(?:[-*•]|\d+[.)])\s)/).flatMap(block => {
    const refs = [...block.matchAll(citation)].flatMap(m => m[1].toLowerCase().match(/(?:doc|up)_\d+/g) ?? []);
    return block.trim().replace(/^(?:[-*•]|\d+[.)])\s+/, "")
      .split(/(?<=[.!?])\s+(?=[A-Z0-9*“\[])/)
      .map(s => ({text: s.replace(citation, "").trim().replace(/\s+([.,;:!?])/g,"$1"), refs}))
      .filter(p => p.text && !/^(?:[\[\]()*,;\s]|(?:doc|up)_\d+)+$/i.test(p.text)
        && !/^(?:#+\s+.+|\*\*[^*]+\*\*)$/.test(p.text));
  });
}

export function backing(answer: string, total: number, trace?: PairTrace) {
  const spans = passages(answer);
  const verdicts = trace?.verdicts?.filter(v =>
    ["draft_verification","draft_semantic_only","draft_reviewed_illustration"].includes(v.review_dimension ?? "") &&
    ["approve","reject","needs_revision"].includes(v.decision ?? v.verdict ?? ""));
  const key = (id:string, version:number) => JSON.stringify([id,version]);
  const reviewedIds = new Set(verdicts?.map(v => key(v.claim_id,v.claim_version)));
  const approved = new Set(verdicts?.filter(v => (v.decision ?? v.verdict) === "approve")
    .map(v => key(v.claim_id,v.claim_version))).size;
  const current = new Map<string,NonNullable<PairTrace["claims"]>[number]>();
  for (const claim of trace?.claims ?? []) {
    if ((current.get(claim.claim_id)?.version ?? -1) < claim.version) current.set(claim.claim_id,claim);
  }
  const reviewedText: string[] = [], linked: string[] = [];
  const released = new Map<string,number>();
  for (const p of spans) {
    const t=normalize(p.text);
    released.set(t,(released.get(t) ?? 0)+1);
  }
  function matched(statements:string[]) {
    const remaining = new Map(released);
    return statements.filter(s=>{
      const n=remaining.get(s) ?? 0;
      if (!n) return false;
      remaining.set(s,n-1);
      return true;
    }).length;
  }
  const docs = trace?.evidence?.filter(e => e.source_type === "user_supplied_document" && e.source_ref && e.excerpt);
  // The independent reviewer persists passage citations only after verbatim
  // verification. Recover those linked excerpts from the guest or private trace.
  const byId = new Map(trace?.evidence?.map(e => [e.evidence_id,e]));
  const linkedQuotes = new Set<string>();
  for (const c of current.values()) {
    if (!reviewedIds.has(key(c.claim_id,c.version))) continue;
    reviewedText.push(normalize(c.statement));
    let hasQuote=false;
    const entries = c.evidence ?? (c.evidence_ids ?? []).flatMap(id => byId.get(id) ?? []);
    for (const e of entries) {
      if (e.source_type !== "external_retrieved" || !e.excerpt) continue;
      if (!docs?.some(d => (d.evidence_id===e.source_ref || d.source_ref===e.source_ref) && d.excerpt.includes(e.excerpt))) continue;
      hasQuote=true;
      linkedQuotes.add(JSON.stringify([c.claim_id,c.version,e.evidence_id]));
    }
    if (hasQuote) linked.push(normalize(c.statement));
  }
  let quotes = 0, matches = 0, backed = 0;
  for (const {text,refs} of spans) {
    const literals = [...text.matchAll(/["“]([^"”\n]+)["”]/g)].map(m => m[1]);
    if (!refs.length || !literals.length) continue;
    quotes += literals.length;
    const found = literals.filter(q => docs?.some(d => refs.includes(d.source_ref!.toLowerCase()) && d.excerpt.includes(q))).length;
    matches += found;
    if (found === literals.length) backed++;
  }
  const aligned = spans.length === total;
  const draft = trace?.events?.find(e => e.event_type === "draft_extracted_deterministically");
  const count = (draft?.details ?? draft?.payload)?.claims;
  return {
    reviewed: aligned && trace?.claims && verdicts ? matched(reviewedText) : null,
    approved: verdicts ? approved : null,
    backed: aligned && docs?.length ? backed : null,
    reviewedQuotes: aligned && docs?.length && trace?.claims && verdicts
      ? matched(linked) : null,
    linkedQuotes: docs?.length && trace?.claims && verdicts ? linkedQuotes.size : null,
    quotes: aligned && docs?.length ? {matches,total:quotes} : null,
    draft: typeof count === "number" ? count : null,
  };
}

// Compare explicit numeric conclusions only when the subject and unit agree.
// Optional numeric operands may be omitted on one side only with the question
// supplying that exact list. A shared intermediate number is insufficient.
export function sameConclusion(a: string, b: string, prompt = "") {
  if (!a.trim() || !b.trim()) return false;
  if (a.trim() === b.trim()) return true;
  // A single matching scalar cannot settle a request for multiple outcomes.
  if (prompt.split("?").length > 2 || /\b(?:also|whereas|versus|respectively)\b/i.test(prompt)) return false;
  function conclusion(answer: string) {
    const clauses = answer.replace(/\*\*/g,"").split(/[.!?](?=\s|$)|\n|,\s+(?=so\b|therefore\b)/i);
    const candidates = clauses.map(s => s.trim().match(/^(?:(?:so|therefore|thus)[,:]?\s+)?the ([a-z][a-z -]*?)(?: of (\d+(?:\s*(?:,|and)\s*\d+)+))? is ([-+]?\d+(?:\.\d+)?)(?: ([a-z%]+))?$/i))
      .filter(m => m !== null);
    const result = candidates.at(-1);
    if (!result) return null;
    // Later numerical assertions or qualifications can retract this result.
    const tail = clauses.slice(clauses.map(s=>s.trim()).lastIndexOf(result[0])+1).join(" ");
    if (/\d|\b(?:but|however|unless|except|instead|incorrect|wrong|actually|not|only if)\b/i.test(tail)) return null;
    if (candidates.some(m=>m[1].toLowerCase()===result[1].toLowerCase() && (m[3]!==result[3] || m[4]!==result[4]))) return null;
    return result;
  }
  const x = conclusion(a), y = conclusion(b);
  if (!x || !y || x[1].toLowerCase() !== y[1].toLowerCase() || x[3] !== y[3] || x[4] !== y[4]) return false;
  // Require the named result to be the one requested.
  if (!prompt.toLowerCase().includes(x[1].toLowerCase())) return false;
  const operands = (s:string) => JSON.stringify(s.match(/\d+/g) ?? []);
  return x[2] === y[2] || (!x[2] || !y[2]) && operands(x[2] ?? y[2]) === operands(prompt);
}

export function wordingOnly(before?: string, after?: string) {
  if (!before || !after) return false;
  const words = (s:string) => normalize(s.replace(/^(?:[-•] |#{1,6} )/,"").replace(/[.:]$/,""));
  return words(before) === words(after);
}

export function multiplier(a?: number | null, b?: number | null) {
  return typeof a === "number" && typeof b === "number" && a >= 0 && b > 0 && Number.isFinite(a/b)
    ? (a/b).toLocaleString("en-US",{maximumSignificantDigits:3}) : null;
}

export function categories(d: Summary) {
  const result = new Map<string,number>();
  for (const f of d.objections ?? []) {
    const category = /fragment|incomplete (?:claim|sentence|statement)/i.test(f.reason) ? "sentence completeness" :
      /pronoun|gendered|attribut/i.test(f.reason) ? "attribution" :
      f.kind === "review" ? "independent review" : f.kind;
    result.set(category,(result.get(category) ?? 0)+1);
  }
  return [...result].map(([kind,n])=>`${n} ${kind}`).join(", ");
}
