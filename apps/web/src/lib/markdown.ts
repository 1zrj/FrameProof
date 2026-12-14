export type InlineToken =
  | { type: "text"; value: string }
  | { type: "bold"; value: string }
  | { type: "code"; value: string }
  | { type: "link"; label: string; href: string }
  | { type: "timestamp"; label: string; seconds: number };

export type MarkdownBlock =
  | { type: "heading"; level: 1 | 2 | 3; tokens: InlineToken[] }
  | { type: "callout"; tokens: InlineToken[] }
  | { type: "paragraph"; tokens: InlineToken[] }
  | { type: "list"; items: InlineToken[][] }
  | { type: "codeblock"; lang: string; content: string };

const THINK_BLOCK_RE = /<think>[\s\S]*?<\/think>/gi;
const UNCLOSED_THINK_RE = /<think>[\s\S]*$/i;

// Matches inline code, markdown links, bold, or [mm:ss] / [h:mm:ss] / [123:45] timestamps
const INLINE_TOKEN_RE =
  /(`[^`]+`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\*\*([^*]+)\*\*|\[(\d{1,3}:\d{2}(?::\d{2})?)\])/g;

export function stripThinkingTags(raw: string): string {
  return raw.replace(THINK_BLOCK_RE, "").replace(UNCLOSED_THINK_RE, "").trim();
}

export function parseTimestampToSeconds(label: string): number | null {
  const parts = label.split(":").map((p) => Number(p));
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (parts.length === 2) {
    const [mm, ss] = parts;
    if (ss >= 60) return null;
    return mm * 60 + ss;
  }
  if (parts.length === 3) {
    const [hh, mm, ss] = parts;
    if (mm >= 60 || ss >= 60) return null;
    return hh * 3600 + mm * 60 + ss;
  }
  return null;
}

export function tokenizeInline(text: string): InlineToken[] {
  const tokens: InlineToken[] = [];
  let cursor = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > cursor) {
      tokens.push({ type: "text", value: text.slice(cursor, idx) });
    }

    const full = match[0];
    if (full.startsWith("`")) {
      tokens.push({ type: "code", value: full.slice(1, -1) });
    } else if (match[2] !== undefined && match[3] !== undefined) {
      tokens.push({ type: "link", label: match[2], href: match[3] });
    } else if (match[4] !== undefined) {
      tokens.push({ type: "bold", value: match[4] });
    } else if (match[5] !== undefined) {
      const seconds = parseTimestampToSeconds(match[5]);
      if (seconds !== null) {
        tokens.push({ type: "timestamp", label: match[5], seconds });
      } else {
        tokens.push({ type: "text", value: full });
      }
    }

    cursor = idx + full.length;
  }

  if (cursor < text.length) {
    tokens.push({ type: "text", value: text.slice(cursor) });
  }
  return tokens;
}

/**
 * Pure XSS-proof Markdown parser returning structured blocks for direct React rendering.
 * Never outputs raw HTML, so `<script>` / event handlers are rendered strictly as text.
 */
export function parseSafeMarkdown(raw: string): MarkdownBlock[] {
  const cleaned = stripThinkingTags(raw);
  if (!cleaned) return [];

  const lines = cleaned.replace(/\r\n?/g, "\n").split("\n");
  const blocks: MarkdownBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Fenced code block (timestamps inside code are never linked)
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push({ type: "codeblock", lang, content: codeLines.join("\n") });
      continue;
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length as 1 | 2 | 3;
      blocks.push({ type: "heading", level, tokens: tokenizeInline(headingMatch[2]) });
      i++;
      continue;
    }

    // Blockquote / Critic warning callout
    if (trimmed.startsWith(">")) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      blocks.push({ type: "callout", tokens: tokenizeInline(quoteLines.join(" ")) });
      continue;
    }

    // Unordered or ordered list
    if (/^([-*]|\d+\.)\s+/.test(trimmed)) {
      const items: InlineToken[][] = [];
      while (i < lines.length && /^([-*]|\d+\.)\s+/.test(lines[i].trim())) {
        const content = lines[i].trim().replace(/^([-*]|\d+\.)\s+/, "");
        items.push(tokenizeInline(content));
        i++;
      }
      blocks.push({ type: "list", items });
      continue;
    }

    // Paragraph
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trim().startsWith("```") &&
      !/^(#{1,3})\s+/.test(lines[i].trim()) &&
      !lines[i].trim().startsWith(">") &&
      !/^([-*]|\d+\.)\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    blocks.push({ type: "paragraph", tokens: tokenizeInline(paraLines.join(" ")) });
  }

  return blocks;
}
