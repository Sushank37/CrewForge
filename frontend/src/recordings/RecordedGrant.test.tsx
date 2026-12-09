import { afterEach, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot } from "react-dom/client";
import RecordedGrant from "./RecordedGrant";
import recording from "./grant-2.json";

afterEach(() => vi.unstubAllGlobals());

it("opens both saved answers and their evidence without requesting a session or a run", async () => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  const request = vi.fn(() => { throw Error("unexpected network request"); });
  vi.stubGlobal("fetch", request);
  const el = document.createElement("div");
  const root = createRoot(el);
  try {
    await act(async () => root.render(<RecordedGrant />));
    expect(el.querySelector("header")?.textContent).toContain("Recorded run");
    const answers = [...el.querySelectorAll(".compare-answer")].map(node => {
      const copy = node.cloneNode(true) as HTMLElement;
      copy.querySelectorAll("br").forEach(br => br.replaceWith("\n"));
      return copy.textContent;
    });
    expect(answers).toEqual([recording.team.answer, recording.single.answer]);
    el.querySelectorAll("summary").forEach(summary => summary.click());
    expect(el.querySelectorAll("details[open]")).toHaveLength(3);
    expect(el.textContent).toContain(recording.prompt);
    expect(el.textContent).toContain(recording.reviews[0].reason);
    expect(request).not.toHaveBeenCalled();
  } finally {
    await act(async () => root.unmount());
  }
});
