# Coding requests for load tests and benchmarks: request i pairs a 4000-character excerpt of one of this repository's
# files (at a fixed commit, so the prompts stay the same) with a task; about 1.2K prompt tokens each, long answers.
import subprocess
from pathlib import Path

REV = "05fe74e"
FILES = ["rt/zip.h", "rt/tcache.h", "fe/src/snapshot.rs", "tool/model_publish.py", "ui/state.js", "rt/heap.h",
         "tool/trace.py", "rt/shared.h", "fe/src/tokenizer.rs", "rt/graphs.h", "ui/terminal.js", "fe/src/speed.rs",
         "rt/glue.cpp", "tool/check_session.py", "ui/strip.js", "ui/kvmap.js", "fe/src/vision.rs", "rt/vision.h",
         "ui/memory.js", "ui/streams.js", "rt/model.h", "tool/model_zip.py", "ui/models.js", "fe/src/main.rs",
         "ui/timeline.js", "fe/src/engine.rs", "fe/src/catalog.rs", "fe/src/ipc.rs", "rt/fileio.h", "fe/src/api.rs",
         "rt/lanes.h", "fe/src/text.rs"]
TASKS = ["Write thorough unit tests for the code above, in the usual test framework for its language.",
         "Review the code above as a senior engineer: list concrete problems (bugs, edge cases, races, leaks) with the "
         "lines they concern, then show corrected code.",
         "Port the code above to idiomatic Rust, keeping its behavior. Show the complete port.",
         "Refactor the code above for readability without changing its behavior, and show the full result.",
         "Explain step by step what the code above does, then write a usage example for each function in it.",
         "Port the code above to TypeScript, keeping its behavior. Show the complete port.",
         "Add input validation, error handling and comments to the code above, and show the full result.",
         "Write developer documentation in Markdown for the code above: its purpose, its API, and examples."]
ROOT = Path(__file__).resolve().parent.parent


def excerpt(path, chars=4000):
    text = subprocess.run(["git", "show", f"{REV}:{path}"], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    start = text.find("\n", max(0, min(2000, len(text) - chars))) + 1   # from a line start, past the includes
    end = text.rfind("\n", start, start + chars)
    return text[start:end if end > start else start + chars]


def coding_prompt(i, tag=""):   # tag leads, so different runs share no prefix a cache could reuse
    path = FILES[i % len(FILES)]
    head = f"[{tag}] " if tag else ""
    return f"{head}Here is part of `{path}`:\n\n```\n{excerpt(path)}\n```\n\n{TASKS[i % len(TASKS)]}"
