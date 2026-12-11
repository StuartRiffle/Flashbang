# Coding requests for load tests and benchmarks: request i pairs a 4000-character excerpt of one of this repository's
# files (at a fixed commit, so the prompts stay the same) with a task (edit: an edit, whose answer is the excerpt
# again, changed); about 1.2K prompt tokens each, long answers. long_prompt: about n tokens of the files, whole.
# story_prompt: prose, a story each, about 60 tokens.
import subprocess
from pathlib import Path

REV = "05fe74e"
FILES = ["rt/zip.h", "rt/tcache.h", "fe/src/snapshot.rs", "tool/model_publish.py", "ui/state.js", "rt/heap.h",
         "tool/trace.py", "rt/shared.h", "fe/src/tokenizer.rs", "rt/graphs.h", "ui/terminal.js", "fe/src/speed.rs",
         "rt/glue.cpp", "tool/check_session.py", "ui/strip.js", "ui/kvmap.js", "fe/src/vision.rs", "rt/vision.h",
         "ui/memory.js", "ui/streams.js", "rt/model.h", "tool/model_zip.py", "ui/models.js", "fe/src/main.rs",
         "ui/timeline.js", "fe/src/engine.rs", "fe/src/catalog.rs", "fe/src/ipc.rs", "rt/fileio.h", "fe/src/api.rs",
         "rt/lanes.h", "fe/src/text.rs"]
# none asks for the excerpt back: a reply that copies it drafts almost for free and skews the decode rates
TASKS = ["Write thorough unit tests for the code above, in the usual test framework for its language.",
         "Port the code above to idiomatic Rust, keeping its behavior. Show the complete port.",
         "Explain step by step what the code above does, then write a usage example for each function in it.",
         "Port the code above to TypeScript, keeping its behavior. Show the complete port.",
         "Write developer documentation in Markdown for the code above: its purpose, its API, and examples."]
# edits, as a coding agent makes them: the excerpt back with changes (what copied drafts are for)
EDITS = ["Add a one-line comment above each function in the code above. Reply with the complete updated code.",
         "Rename the short local variables in the code above to descriptive names. Reply with the complete updated code.",
         "Find a bug or a weakness in the code above and fix it. Reply with the complete updated code, then one sentence on the fix.",
         "Add error handling where the code above lacks it. Reply with the complete updated code.",
         "Reformat the code above so that no line is longer than 100 characters. Reply with the complete updated code."]
ROOT = Path(__file__).resolve().parent.parent


def excerpt(path, chars=4000):
    text = subprocess.run(["git", "show", f"{REV}:{path}"], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    start = text.find("\n", max(0, min(2000, len(text) - chars))) + 1   # from a line start, past the includes
    end = text.rfind("\n", start, start + chars)
    return text[start:end if end > start else start + chars]


def coding_prompt(i, tag="", edit=False):   # tag leads, so different runs share no prefix a cache could reuse
    path = FILES[i % len(FILES)]
    head = f"[{tag}] " if tag else ""
    tasks = EDITS if edit else TASKS
    task = tasks[i % len(tasks)]
    return f"{head}Here is part of `{path}`:\n\n```\n{excerpt(path)}\n```\n\n{task}"


def long_prompt(n, tag=""):   # 3.2 characters a token, about what code takes
    text = "\n".join(f"// {p}\n" + subprocess.run(["git", "show", f"{REV}:{p}"], cwd=ROOT, capture_output=True, text=True,
                                                   encoding="utf-8", check=True).stdout for p in FILES)
    return (f"[{tag}] " if tag else "") + f"Here is part of a program:\n\n```\n{text[:int(3.2 * n)]}\n```\n\nSummarize what it does."


WHO = ["a lighthouse keeper", "a clockmaker", "a wandering musician", "a baker", "a librarian", "a sailor", "a gardener", "a cartographer"]


def story_prompt(i, tag=""):
    return (f"[{tag}] " if tag else "") + (f"Tell a long, detailed story in plain paragraphs about {WHO[i % len(WHO)]} in village number {i}. "
                                           "Begin at dawn, describe the whole day, and keep introducing new events and characters.")
