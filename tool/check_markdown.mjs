import assert from "node:assert/strict";
import { markdown, inline } from "../ui/markdown.js";

const md = (s) => markdown(s);
assert.deepEqual(md("Hello **bold** and *it* and `co*de*`"), [["p", null, "Hello ", ["strong", null, "bold"], " and ", ["em", null, "it"], " and ", ["code", null, "co*de*"]]]);
assert.deepEqual(md("one\ntwo\n\nthree"), [["p", null, "one", ["br", null], "two"], ["p", null, "three"]]);
assert.deepEqual(md("# Title #\n## Sub"), [["h1", null, "Title"], ["h2", null, "Sub"]]);
assert.deepEqual(md("#hashtag"), [["p", null, "#hashtag"]]);
assert.deepEqual(md("a\n---\nb"), [["p", null, "a"], ["hr", null], ["p", null, "b"]]);

// fences: the language, nothing inside parsed, an unclosed one runs to the end (a reply streaming in)
assert.deepEqual(md("```rust\nlet a = **b**;\n\n<x>\n```\nafter"), [["pre", null, ["code", { "data-lang": "rust" }, "let a = **b**;\n\n<x>"]], ["p", null, "after"]]);
assert.deepEqual(md("````\n```\n````"), [["pre", null, ["code", null, "```"]]]);
assert.deepEqual(md("x\n```py\nprint(1)"), [["p", null, "x"], ["pre", null, ["code", { "data-lang": "py" }, "print(1)"]]]);

// lists: tight items unwrapped, nesting, a code block in an item, ordered starts, lazy lines
assert.deepEqual(md("- a\n- b\n  - c\n- d"), [["ul", null, ["li", null, "a"], ["li", null, "b", ["ul", null, ["li", null, "c"]]], ["li", null, "d"]]]);
assert.deepEqual(md("3. x\n4. y"), [["ol", { start: "3" }, ["li", null, "x"], ["li", null, "y"]]]);
assert.deepEqual(md("1. x\n\n   more\n2. y"), [["ol", null, ["li", null, "x", ["p", null, "more"]], ["li", null, "y"]]]);
assert.deepEqual(md("- a\nlazy\n\nafter"), [["ul", null, ["li", null, "a", ["br", null], "lazy"]], ["p", null, "after"]]);
assert.deepEqual(md("1. a\n    ```\n    code\n    ```"), [["ol", null, ["li", null, "a", ["pre", null, ["code", null, "code"]]]]]);
assert.deepEqual(md("- a\n1. b"), [["ul", null, ["li", null, "a"]], ["ol", null, ["li", null, "b"]]]);
assert.deepEqual(md("Steps:\n1. a\n2. b"), [["p", null, "Steps:"], ["ol", null, ["li", null, "a"], ["li", null, "b"]]]);
assert.deepEqual(md("In\n2023. it rained"), [["p", null, "In", ["br", null], "2023. it rained"]]);

// quotes and tables
assert.deepEqual(md("> q **b**\n> r"), [["blockquote", null, ["p", null, "q ", ["strong", null, "b"], ["br", null], "r"]]]);
assert.deepEqual(md("| a | b | c |\n|:--|--:|:-:|\n| 1 | `x\\|y` |\n\nz"), [["div", { class: "md-table" }, ["table", null,
  ["thead", null, ["tr", null, ["th", null, "a"], ["th", { class: "md-right" }, "b"], ["th", { class: "md-center" }, "c"]]],
  ["tbody", null, ["tr", null, ["td", null, "1"], ["td", { class: "md-right" }, ["code", null, "x|y"]], ["td", { class: "md-center" }]]]]],
  ["p", null, "z"]]);
assert.deepEqual(md("a | b\n---"), [["p", null, "a | b"], ["hr", null]]);

// links: only http(s) and mailto become links, other schemes stay their source; bare URLs without trailing
// punctuation; an image is a link to it
const a = (href, ...kids) => ["a", { href, target: "_blank", rel: "noopener noreferrer" }, ...kids];
assert.deepEqual(inline("[docs](https://x.org/a_(b)) and [bad](javascript:alert(1)) [*m*](mailto:a@b.c)"),
  [a("https://x.org/a_(b)", "docs"), " and [bad](javascript:alert(1)) ", a("mailto:a@b.c", ["em", null, "m"])]);
assert.deepEqual(inline("[x](data:text/html,hi) see https://a.b/c_d_e. ok"), ["[x](data:text/html,hi) see ", a("https://a.b/c_d_e", "https://a.b/c_d_e"), ". ok"]);
assert.deepEqual(inline("![img](https://t.co/p.png) ![s](file:///c:/x.png)"), [a("https://t.co/p.png", "img"), " ![s](file:///c:/x.png)"]);

// what stays text: snake_case, arithmetic, escapes, unclosed markers, HTML
assert.deepEqual(inline("snake_case_name and 2 * 3 * 4"), ["snake_case_name and 2 * 3 * 4"]);
assert.deepEqual(inline("\\*not\\* and **open"), ["*not* and **open"]);
assert.deepEqual(inline("*a **b** c*"), ["*a ", ["strong", null, "b"], " c*"]);
assert.deepEqual(inline("__b__ _i_ ~~s~~ `` a`b ``"), [["strong", null, "b"], " ", ["em", null, "i"], " ", ["del", null, "s"], " ", ["code", null, "a`b"]]);
assert.deepEqual(md("<script>alert(1)</script> <img src=x onerror=y>"), [["p", null, "<script>alert(1)</script> <img src=x onerror=y>"]]);

// every tag and attribute is the parser's own, whatever the input
const tags = new Set(["p", "br", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "pre", "code", "blockquote", "ul", "ol", "li", "div", "table",
  "thead", "tbody", "tr", "th", "td", "strong", "em", "del", "a"]);
const walk = (n) => {
  if (typeof n === "string") return;
  assert.ok(tags.has(n[0]), n[0]);
  for (const [k, v] of Object.entries(n[1] || {})) {
    assert.ok(["href", "target", "rel", "class", "start", "data-lang"].includes(k), k);
    if (k === "href") assert.match(v, /^(https?:\/\/|mailto:)/i);
  }
  n.slice(2).forEach(walk);
};
let seed = 7;
const pieces = ["*", "**", "_", "`", "```", "~~", "[", "]", "(", ")", "|", "-", "1.", "#", ">", "\n", "\n\n", " ", "  ", "x", "javascript:",
  "https://a.b", "<", "\\", ":--", "\t"];
for (let i = 0; i < 3000; i++) {
  let s = "";
  for (let k = 0; k < 40; k++) { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; s += pieces[seed % pieces.length]; }
  md(s).forEach(walk);
}
console.log("markdown checks passed");
