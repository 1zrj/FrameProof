"use client";

import { AlertTriangle, Play } from "lucide-react";

import { parseSafeMarkdown, type InlineToken } from "@/lib/markdown";

interface SafeMarkdownProps {
  markdown: string;
  onSeek: (seconds: number) => void;
}

function renderInline(tokens: InlineToken[], onSeek: (seconds: number) => void) {
  return tokens.map((tok, idx) => {
    switch (tok.type) {
      case "text":
        return <span key={idx}>{tok.value}</span>;
      case "bold":
        return (
          <strong key={idx} className="font-semibold text-text">
            {tok.value}
          </strong>
        );
      case "code":
        return (
          <code
            key={idx}
            className="rounded bg-surface-2 px-1.5 py-0.5 font-mono text-xs text-accent"
          >
            {tok.value}
          </code>
        );
      case "link":
        return (
          <a
            key={idx}
            href={tok.href}
            target="_blank"
            rel="noopener noreferrer"
            className="text-accent-secondary underline underline-offset-2 hover:brightness-110"
          >
            {tok.label}
          </a>
        );
      case "timestamp":
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onSeek(tok.seconds)}
            title={`跳转到视频 ${tok.label}`}
            className="mx-0.5 inline-flex items-center gap-1 rounded-md border border-accent-secondary/40 bg-accent-secondary/10 px-1.5 py-0.5 font-mono text-xs font-medium text-accent-secondary transition hover:bg-accent-secondary hover:text-on-accent"
          >
            <Play className="h-2.5 w-2.5 fill-current" />
            {tok.label}
          </button>
        );
    }
  });
}

export function SafeMarkdown({ markdown, onSeek }: SafeMarkdownProps) {
  const blocks = parseSafeMarkdown(markdown);
  if (blocks.length === 0) {
    return <p className="text-sm text-text-muted">未生成可显示的正文内容。</p>;
  }

  return (
    <div className="space-y-4 text-sm leading-relaxed text-text">
      {blocks.map((block, idx) => {
        switch (block.type) {
          case "heading":
            if (block.level === 1) {
              return (
                <h1 key={idx} className="text-xl font-bold tracking-tight text-text">
                  {renderInline(block.tokens, onSeek)}
                </h1>
              );
            }
            if (block.level === 2) {
              return (
                <h2
                  key={idx}
                  className="border-b border-border pb-1.5 pt-2 text-base font-semibold text-text"
                >
                  {renderInline(block.tokens, onSeek)}
                </h2>
              );
            }
            return (
              <h3 key={idx} className="text-sm font-semibold text-text">
                {renderInline(block.tokens, onSeek)}
              </h3>
            );

          case "callout":
            return (
              <div
                key={idx}
                role="note"
                className="flex items-start gap-2.5 rounded-xl border border-warning/40 bg-warning/10 p-3.5 text-xs leading-relaxed text-warning"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <div>{renderInline(block.tokens, onSeek)}</div>
              </div>
            );

          case "paragraph":
            return (
              <p key={idx} className="text-sm leading-7 text-text/90">
                {renderInline(block.tokens, onSeek)}
              </p>
            );

          case "list":
            return (
              <ul key={idx} className="space-y-2 pl-1">
                {block.items.map((itemTokens, itemIdx) => (
                  <li key={itemIdx} className="flex items-start gap-2.5 text-sm leading-6">
                    <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-accent" />
                    <span className="min-w-0 flex-1">{renderInline(itemTokens, onSeek)}</span>
                  </li>
                ))}
              </ul>
            );

          case "codeblock":
            return (
              <pre
                key={idx}
                className="overflow-x-auto rounded-xl border border-border bg-bg p-3.5 font-mono text-xs leading-5 text-text"
              >
                <code>{block.content}</code>
              </pre>
            );
        }
      })}
    </div>
  );
}
