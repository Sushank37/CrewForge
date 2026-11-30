import { memo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

export default memo(function MathFormula({ expression, display }: { expression: string; display: boolean }) {
  try {
    const html = katex.renderToString(expression, {
      displayMode: display, output: "htmlAndMathml", trust: false, maxExpand: 100, maxSize: 12,
    });
    return <span className={display ? "md-math-display" : "md-math-inline"}
      dangerouslySetInnerHTML={{ __html: html }} />;
  } catch {
    return <code className={display ? "md-math-display" : "md-math-inline"}>{expression}</code>;
  }
});
