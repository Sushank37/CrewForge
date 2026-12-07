import {act} from "react";
import {createRoot} from "react-dom/client";
import {renderToStaticMarkup} from "react-dom/server";
import {afterAll, beforeAll, describe, expect, it, vi} from "vitest";
import {ComparisonSummary, PlainAnswer, type Summary} from "./components/ComparisonSummary";

beforeAll(() => vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true));
afterAll(() => vi.unstubAllGlobals());

const checked={verified:1,unknown:0,spans:1,findings:[]};
function render(summary: Partial<Summary>, pending=false, failed=false) {
  return renderToStaticMarkup(<ComparisonSummary data={{verdict:"unknown",reason:"Trace missing.", ...summary}}
    pending={pending} failed={failed} metrics={<table><caption>Time, calls and cost</caption></table>}/>);
}
describe("comparison summary",()=>{
  it.each([
    ["team","The team caught a problem"],
    ["tie","No difference on this question"],
    ["single","The single agent did as well or better"],
    ["unknown","Not enough data"],
  ] as const)("renders the %s outcome with metrics",(verdict,title)=>{
    const html=render({verdict});expect(html).toContain(title);expect(html).toContain("Time, calls and cost");
    expect(html).not.toMatch(/>completed<|>partial</i);
  });
  it("leads with the released-answer checks and counts applied repairs only",()=>{
    const html=render({team_checks:checked,single_checks:checked,checked:5,reviewed:5,repairs:2,
      objections:[{text:"Original draft claim",kind:"review",reason:"Incorrect",why:"Objection"}],
      changes:[{change:"repaired"}]});
    expect(html).toContain("No problems found by the automatic checks in either answer.");
    expect(html).toContain("The team checked 5 claims, raised 1 objection and made 1 repair.");
    expect(html).not.toContain("Not enough data");
  });
  it("distinguishes inconclusive findings from missing traces",()=>{
    const html=render({team_checks:checked,single_checks:{...checked,findings:[
      {text:"2+2=5",kind:"arithmetic",reason:"Wrong sum",why:"Incorrect amount"}]},
      checked:1,reviewed:1,objections:[],changes:[]});
    expect(html).toContain("The checks found issues to inspect");
    expect(html).not.toContain("Not enough data");
  });
  it("separates a removal from a quality judgment",()=>{
    expect(render({verdict:"single", removed:1})).toContain("The team removed draft content");
  });
  it("distinguishes unavailable, waiting and failed answers",()=>{
    expect(render({},true)).toContain("Waiting for the single agent");
    expect(render({},false,true)).toContain("single-agent answer is unavailable");
    expect(render({})).toContain("Not enough data");
  });
  it("reports the recorded shared FX snapshot",()=>{
    const html=render({verdict:"tie",fx:true,shared_snapshot:true,single_checks:checked});
    expect(html).toContain("same evidence snapshot");expect(html).toContain("typed currency lookup");
  });
  it("renders exact quotes and underlining as escaped text",()=>{
    const text='<script>alert(1)</script> <img src=x onerror=boom>';
    const html=renderToStaticMarkup(<PlainAnswer text={text} marks={[text]}/>);
    expect(html).toContain("<u>");expect(html).not.toMatch(/<script|<img/);expect(html).toContain("&lt;script&gt;");
    const findings=[{text,kind:"date",reason:text,why:"Dates determine eligibility."}];
    const view=render({single_checks:{...checked,findings},objections:findings});
    expect(view).not.toMatch(/<script|<img/);expect(view).toContain("Date order");
  });
  it("expands the seven historical grades separately",async()=>{
    const el=document.createElement("div"),root=createRoot(el);
    await act(async()=>root.render(<ComparisonSummary data={null} pending={false} failed={false} metrics={null}/>));
    const details=el.querySelector("details")!;
    await act(async()=>{details.open=true; details.dispatchEvent(new Event("toggle"));});
    expect(el.querySelectorAll("tbody tr")).toHaveLength(7);
    expect(el.textContent).toContain("against answer keys written before the runs");
    await act(async()=>root.unmount());
  });
});
