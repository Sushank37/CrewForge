import React, { lazy, Suspense } from "react";

const MathFormula = lazy(() => import("./MathFormula"));

function formula(expression: string, display = false) {
  return <Suspense fallback={<code className={display ? "md-math-display" : "md-math-inline"}>{expression}</code>}>
    <MathFormula expression={expression} display={display} />
  </Suspense>;
}

function renderInline(text: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  const regex = /(\*\*[^*]+\*\*|`[^`]+`|\\\((.+?)\\\)|(?<![\\$\w])\$(\S(?:[^$]*?\S)?)\$(?![\w$]))/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let idx = 0;
  while ((match = regex.exec(text)) !== null) {
    if (match.index > last) {
      parts.push(text.slice(last, match.index));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parts.push(<strong key={idx++}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push(
        <code key={idx++} className="md-inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (match[2] || match[3]) {
      parts.push(<React.Fragment key={idx++}>{formula(match[2] || match[3])}</React.Fragment>);
    }
    last = regex.lastIndex;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

function tableCells(line: string): string[] {
  return line.trim().replace(/^\||(?<!\\)\|$/g, "").split(/(?<!\\)\|/)
    .map((cell) => cell.trim().replace(/\\\|/g, "|"));
}

export const MarkdownRenderer: React.FC<{ content: string }> = ({ content }) => {
  const lines = content.split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    const trimmed = line.trim();
    const blockEnd = trimmed.startsWith("$$") ? "$$" : trimmed.startsWith("\\[") ? "\\]" : null;
    if (blockEnd) {
      const end = trimmed.length > 2 && trimmed.endsWith(blockEnd)
        ? i : lines.findIndex((candidate, index) => index > i && candidate.trim().endsWith(blockEnd));
      if (end >= i) {
        const expression = lines.slice(i, end + 1).join("\n").trim().slice(2, -2).trim();
        if (expression) {
          blocks.push(<div key={`math-${i}`}>{formula(expression, true)}</div>);
          i = end + 1;
          continue;
        }
      }
    }

    if (line.includes("|") && lines[i + 1]?.includes("|")) {
      const headers = tableCells(line);
      const divider = tableCells(lines[i + 1]);
      if (headers.length === divider.length && divider.every((cell) => /^:?-{3,}:?$/.test(cell))) {
        const start = i;
        const rows: string[][] = [];
        i += 2;
        while (i < lines.length && lines[i].includes("|")) {
          const cells = tableCells(lines[i]);
          if (cells.length !== headers.length) break;
          rows.push(cells);
          i += 1;
        }
        blocks.push(
          <div key={`table-${start}`} className="md-table-scroll" role="region" aria-label="Answer table" tabIndex={0}>
            <table className="md-table">
              <thead><tr>{headers.map((cell, index) =>
                <th key={index} scope="col">{renderInline(cell)}</th>
              )}</tr></thead>
              <tbody>{rows.map((row, index) => <tr key={index}>
                {row.map((cell, column) => <td key={column}>{renderInline(cell)}</td>)}
              </tr>)}</tbody>
            </table>
          </div>
        );
        continue;
      }
    }

    if (line.trim().startsWith("```")) {
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      blocks.push(
        <pre key={`code-${i}`} className="md-code-block" tabIndex={0}>
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      i += 1;
      continue;
    }

    if (/^#{1,3}\s+/.test(line)) {
      const level = line.match(/^(#{1,3})/)?.[1].length || 2;
      const text = line.replace(/^#{1,3}\s+/, "");
      const Tag = level === 1 ? "h2" : level === 2 ? "h3" : "h4";
      blocks.push(
        <Tag key={`h-${i}`} className="md-heading">
          {renderInline(text)}
        </Tag>
      );
      i += 1;
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ul key={`ul-${i}`} className="md-list">
          {items.map((it, k) => (
            <li key={k}>{renderInline(it)}</li>
          ))}
        </ul>
      );
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i += 1;
      }
      blocks.push(
        <ol key={`ol-${i}`} className="md-list">
          {items.map((it, k) => (
            <li key={k}>{renderInline(it)}</li>
          ))}
        </ol>
      );
      continue;
    }

    if (line.trim() === "") {
      i += 1;
      continue;
    }

    blocks.push(
      <p key={`p-${i}`} className="md-para">
        {renderInline(line)}
      </p>
    );
    i += 1;
  }

  return <div className="md-root">{blocks}</div>;
};
