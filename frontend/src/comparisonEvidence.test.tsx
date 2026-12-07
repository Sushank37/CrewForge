import {describe,expect,it} from "vitest";
import {renderToStaticMarkup} from "react-dom/server";
import {ComparisonSummary,type Summary} from "./components/ComparisonSummary";
import {backing,multiplier,sameConclusion,type PairTrace} from "./components/comparisonEvidence";

const statement='The record states “blue” [doc_1].';
const checks={spans:1,unknown:1,verified:0,findings:[]};
const base:Summary={verdict:"unknown",reason:"No quality ranking.",checked:1,reviewed:1,repairs:0,
  objections:[],changes:[],removed:0,team_marks:[],caveats:[],team_checks:checks,single_checks:checks,
  team_answer:statement,single_answer:statement, team:{ms:2500,cost:0.0015},single:{ms:1000,cost:0.002}};
const claim={claim_id:"c",version:2,statement:'The record states “blue”.',category:"given_fact",
  status:"supported",author_agent_id:"author",evidence_ids:["quote"]};
const reviewed={verdict_id:"v",reviewer_id:"peer",claim_id:"c",claim_version:2,review_dimension:"draft_verification",decision:"approve"};
const record={evidence_id:"record",source_type:"user_supplied_document",source_ref:"doc_1",excerpt:"The label is blue."};
const quote={evidence_id:"quote",source_type:"external_retrieved",source_ref:"record",excerpt:"blue"};
const trace:PairTrace={claims:[claim],verdicts:[reviewed],evidence:[record,quote],sources:1,
  tools:[{tool_execution_id:"a",tool_name:"arithmetic",success:true,matches_proposed:false}]};
const render=(d: Summary, pair?:PairTrace)=>renderToStaticMarkup(<ComparisonSummary data={d}
  pending={false} failed={false} metrics={null} team={pair} single={pair}/>);
describe("trace-backed tie presentation",()=>{
  it("renders equal answers with recorded evidence and actual resource ratios",()=>{
    const html=render(base,trace);
    expect(html).toContain("Same answer from both. The difference is the evidence behind it.");
    for(const text of ["What backs each answer","Independent review","0 of 1","1 of 1","0 of 1 recorded comparisons matched","0.75 times as much","2.5 times as long","One run is one example, not proof."]) expect(html).toContain(text);
    expect(html).not.toMatch(/>completed<|>partial</i);
  });
  it("does not treat an absence of flags as proof of agreement",()=>{
    expect(render({...base,single_answer:"Permission is denied."})).not.toContain("Same answer from both.");
    expect(sameConclusion("The total is 2. Actually 3.","The total is 2.","Find the total.")).toBe(false);
  });
  it("handles a named result when only one conclusion repeats the numeric operands",()=>{
    expect(sameConclusion("So the total is 17.","Therefore the total of 8 and 9 is 17.","Find the total of 8 and 9.")).toBe(true);
    expect(sameConclusion("The total is 17.","The total of 7 and 10 is 17.","Find the total of 8 and 9.")).toBe(false);
  });
  it("shows the tie and discloses missing trace fields on a partially archived pair",()=>{
    const html=render({...base,reviewed:undefined,changes:undefined,reason:"Full trace unavailable."});
    expect(html).toContain("Same answer from both.");
    expect(html).toContain("Full trace unavailable.");
    expect(html).toContain("Rewrites not tracked.");
  });
  it("distinguishes a revised conclusion from a presentation-only edit",()=>{
    const change={change:"repaired",before:"The result is 3.",after:"The result is 4."};
    const content=render({...base,changes:[change]});
    expect(content).not.toContain("0 changes to the conclusion");
    expect(content).toContain(change.before);expect(content).toContain(change.after);
    const wording=render({...base,changes:[{...change,before:"Result:",after:"Result."}]});
    expect(wording).toContain("1 wording fix");
  });
  it("preserves objections and does not credit stale or deterministic verdicts",()=>{
    const data=backing(statement,1,{...trace,verdicts:[{...reviewed,claim_version:1},
      {...reviewed,review_dimension:"draft_deterministic"}]});
    expect(data.reviewed).toBe(0);expect(data.reviewedQuotes).toBe(0);
    expect(backing(statement,1,trace).reviewedQuotes).toBe(1);
    const finding={text:"An unsafe <tag>.",kind:"date",reason:"Reversed dates",why:"Cutoff"};
    const html=render({...base,verdict:"team",single_checks:{...checks,findings:[finding]}});
    expect(html.indexOf("Reversed dates")).toBeLessThan(html.indexOf("What backs each answer"));
    expect(html).toContain("&lt;tag&gt;");expect(html).not.toContain("Same answer from both.");
  });
  it("does not reuse a verdict on a duplicate span or on a superseded version",()=>{
    expect(backing(statement+" "+statement,2,trace).reviewed).toBe(1);
    expect(backing(statement,1,{...trace,claims:[claim,{...claim,version:3}]}).reviewed).toBe(0);
  });
  it("keeps absent records, unavailable counts and zero denominators explicit",()=>{
    const data=backing(statement,1);
    expect(data.backed).toBeNull();expect(data.reviewed).toBeNull();
    expect(backing('The record states “blue” [doc_2].',1,trace).backed).toBe(0);
    expect(multiplier(1,0)).toBeNull();expect(multiplier(undefined,1)).toBeNull();expect(multiplier(0,1)).toBe("0");
    const html=render({...base,team:undefined,single:undefined});
    expect(html).toContain("Cost ratio unavailable");expect(html).toContain("Not tracked");
  });
});
