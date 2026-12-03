// Markdown for the Chat page, as a tree the page builds with createElement and text nodes (never HTML): a node is
// [tag, attributes or null, ...children], a child a node or a string. Fenced code, headings, rules, quotes, lists,
// tables and paragraphs (a single newline breaks the line); inline code, bold, italic, strikethrough, http(s) and
// mailto links and bare URLs (an image is a link to it: nothing is fetched). An unclosed fence runs to the end, as
// while a reply streams in.
const ITEM = /^( *)([-*+]|\d{1,9}[.)])(?: +|$)(.*)$/;
const FENCE = /^ {0,3}(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/;
const HEADING = /^ {0,3}(#{1,6})(?:\s+(.*?))?(?:\s+#+)?\s*$/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const QUOTE = /^ {0,3}>/;
const DELIMITER = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;
const indent = (line) => line.length - line.trimStart().length;
const table = (lines, i) => lines[i].includes("|") && i + 1 < lines.length && DELIMITER.test(lines[i + 1]) && lines[i + 1].includes("|");
// what ends a paragraph: any other block, but of list items only one with text, and of ordered ones only 1.
const interrupts = (m) => !!m && !!m[3].trim() && (!/\d/.test(m[2]) || parseInt(m[2], 10) === 1);
const starts = (lines, i) => FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || QUOTE.test(lines[i]) ||
  interrupts(ITEM.exec(lines[i])) || table(lines, i);

export function markdown(text) {
  return blocks(text.replace(/\r\n?/g, "\n").split("\n"));
}

function blocks(lines) {
  const out = [];
  let i = 0, m;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) i++;
    else if ((m = FENCE.exec(line))) {
      const close = new RegExp(`^ {0,3}${m[1][0] === "`" ? "`" : "~"}{${m[1].length},}\\s*$`), body = [], lead = new RegExp(`^ {0,${indent(line)}}`);
      for (i++; i < lines.length && !close.test(lines[i]); i++) body.push(lines[i].replace(lead, ""));
      i++;
      out.push(["pre", null, ["code", m[2] ? { "data-lang": m[2] } : null, body.join("\n")]]);
    } else if ((m = HEADING.exec(line))) {
      out.push([`h${m[1].length}`, null, ...inline(m[2] || "")]);
      i++;
    } else if (RULE.test(line)) {
      out.push(["hr", null]);
      i++;
    } else if (QUOTE.test(line)) {
      const body = [];
      while (i < lines.length && QUOTE.test(lines[i])) body.push(lines[i++].replace(/^ {0,3}> ?/, ""));
      out.push(["blockquote", null, ...blocks(body)]);
    } else if (table(lines, i)) i = grid(lines, i, out);
    else if (ITEM.test(line)) i = list(lines, i, out);
    else {
      const para = [line];
      for (i++; i < lines.length && lines[i].trim() && !starts(lines, i); i++) para.push(lines[i]);
      out.push(["p", null, ...para.flatMap((l, k) => (k ? [["br", null], ...inline(l.trim())] : inline(l.trim())))]);
    }
  }
  return out;
}

// items at the first item's indent; deeper lines, and lines after blank ones that are indented or the next item,
// belong to the item before (its blocks: nested lists, code); a tight item's first paragraph is unwrapped
function list(lines, i, out) {
  const first = ITEM.exec(lines[i]), base = first[1].length, ordered = /\d/.test(first[2]), items = [];
  let item = null, deep = 0;
  while (i < lines.length) {
    const line = lines[i], m = ITEM.exec(line);
    if (m && m[1].length <= base) {
      if (/\d/.test(m[2]) !== ordered) break;
      item = [m[3]];
      items.push(item);
      deep = line.length - m[3].length;
      if (!m[3]) deep = m[1].length + m[2].length + 1;
    } else if (!line.trim()) {
      let j = i + 1;
      while (j < lines.length && !lines[j].trim()) j++;
      if (j === lines.length || (indent(lines[j]) <= base && !ITEM.test(lines[j]))) break;
      item.push("");
    } else if (indent(line) > base) item.push(line.slice(Math.min(indent(line), deep)));
    else if (!starts(lines, i) && item.at(-1) !== "") item.push(line);   // a lazy continuation line
    else break;
    i++;
  }
  const start = ordered ? parseInt(first[2], 10) : 1;
  out.push([ordered ? "ol" : "ul", start !== 1 ? { start: String(start) } : null, ...items.map((body) => {
    const parts = blocks(body);
    return ["li", null, ...(parts[0]?.[0] === "p" ? [...parts[0].slice(2), ...parts.slice(1)] : parts)];
  })]);
  return i;
}

function grid(lines, i, out) {
  const cells = (line) => line.trim().replace(/^\|/, "").replace(/(?<!\\)\|$/, "").split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, "|"));
  const align = cells(lines[i + 1]).map((c) => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : ""));
  const row = (tag, line) => ["tr", null, ...align.map((a, k) => [tag, a ? { class: `md-${a}` } : null, ...inline(cells(line)[k] || "")])];
  const head = row("th", lines[i]), body = [];
  for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes("|"); i++) body.push(row("td", lines[i]));
  out.push(["div", { class: "md-table" }, ["table", null, ["thead", null, head], ...(body.length ? [["tbody", null, ...body]] : [])]]);
  return i;
}

// code first, so nothing inside it is markup; italics take no asterisks inside, and _ only at word edges
const INLINE = new RegExp([
  /(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/.source,                       // 1, 2: code
  /\*\*(?=\S)([\s\S]*?\S)\*\*/.source,                                // 3: bold
  /(?<![\w])__(?=\S)([\s\S]*?\S)__(?![\w])/.source,                    // 4: bold
  /~~(?=\S)([\s\S]*?\S)~~/.source,                                     // 5: strikethrough
  /\*(?=[^\s*])([^*]*?[^\s*])\*/.source,                               // 6: italic
  /(?<![\w])_(?=[^\s_])([^_]*?[^\s_])_(?![\w])/.source,                // 7: italic
  /!?\[([^\]\n]+)\]\(\s*<?([^\s<>()]+(?:\([^\s<>()]*\))?)>?(?:\s+"[^"]*")?\s*\)/.source,   // 8, 9: link (an image's too)
  /(https?:\/\/[^\s<>()]*(?:\([^\s<>()]*\)[^\s<>()]*)*[^\s<>().,;:!?'"*_~\]])/.source,   // 10: a bare URL
  /\\([\\`*_{}[\]()#+\-.!|~>])/.source,                                // 11: an escaped character
].join("|"), "g");

const safe = (url) => /^(https?:\/\/|mailto:)/i.test(url);
const link = (url, kids) => ["a", { href: url, target: "_blank", rel: "noopener noreferrer" }, ...kids];

export function inline(text) {
  const out = [];
  let at = 0, m;
  const put = (s) => {
    if (!s) return;
    if (typeof out.at(-1) === "string") out[out.length - 1] += s;
    else out.push(s);
  };
  INLINE.lastIndex = 0;
  while ((m = INLINE.exec(text))) {
    put(text.slice(at, m.index));
    at = INLINE.lastIndex;
    const resume = INLINE.lastIndex;   // the recursion below reuses the regex
    if (m[2] !== undefined) out.push(["code", null, m[2].length > 2 && /^ .* $/.test(m[2]) ? m[2].slice(1, -1) : m[2]]);
    else if (m[3] !== undefined || m[4] !== undefined) out.push(["strong", null, ...inline(m[3] ?? m[4])]);
    else if (m[5] !== undefined) out.push(["del", null, ...inline(m[5])]);
    else if (m[6] !== undefined || m[7] !== undefined) out.push(["em", null, ...inline(m[6] ?? m[7])]);
    else if (m[8] !== undefined) {
      if (safe(m[9])) out.push(link(m[9], inline(m[8])));
      else put(m[0]);   // another scheme: the source, as text
    } else if (m[10] !== undefined) out.push(link(m[10], [m[10]]));
    else put(m[11]);
    INLINE.lastIndex = resume;
  }
  put(text.slice(at));
  return out;
}

// the tree as DOM: tags and attributes are the parser's own, text only ever text nodes
export function build(node) {
  if (typeof node === "string") return document.createTextNode(node);
  const [tag, attrs, ...kids] = node, e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  for (const k of kids) e.append(build(k));
  return e;
}
