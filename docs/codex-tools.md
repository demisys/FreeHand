# Codex tools and FreeHand’s Python helpers

In FreeHand’s [Python-only modes](config.md#shell-and-file-helpers), the model calls **one** tool: `python`.
`apply_patch`, `read_file` and `bash` are functions in that interpreter. A familiar patch can be pasted into a
Python string, but that is not the same interaction as emitting a patch directly to a native tool.

## What the evidence supports

- OpenAI’s [Codex prompting guide][guide] says GPT-5.3-Codex was trained on the patch format and primarily used a
  terminal tool. It recommends familiar arguments and output for terminal wrappers and examples for custom tools.
  That is a reason to match the patch syntax, not evidence that copying every tool name helps every model.
- [Codex issue #2235][issue] reports shell calls to `apply_patch` when the command was unavailable. This illustrates
  an interface mismatch, not how the model was trained. The [article that prompted the comparison][article] was
  inaccessible during this investigation; the comparisons below use the guide and versioned CLI source.

## Where the interfaces overlap

**Patches.** Compare the Codex CLI [parser][parser] and [matcher][matcher] at `rust-v0.179.0` with FreeHand’s
[file tools](config.md#file-tools). Both use `*** Begin Patch` / `*** End Patch`, Add, Delete and Update sections,
`@@` hunks, context anchors and `*** End of File`. Support `*** Move to:` immediately after an Update header and
allow the first `@@` to be omitted. Show a complete triple-quoted Python call in the tool description so the
model sees both the Python syntax and the line prefixes.

Keep FreeHand’s stricter matching: require exact, unique matches in order rather than taking the first match or
retrying with relaxed whitespace or punctuation. Validate all paths and edits before publishing any file. A move
must not replace an existing destination. Publication is atomic per path, not a transaction across the patch.

**Reads.** The guide’s sample takes `path`. The [former CLI reader][reader] instead took an absolute `file_path`,
a one-based `offset` and a `limit` (default 2,000 lines), with optional indentation-aware selection. It numbered
lines as `L40: ...` and capped individual lines at 500 bytes. That experimental tool was [removed][remove-read].
Keep FreeHand’s inclusive ranges, negative indices and optional numbering:

```python
# Equivalent range to offset=40, limit=41 in the old CLI slice mode.
read_file("app.py", 40, 80, numbered=True)
```

FreeHand displays `40: ...` but keeps `.text` and `.lines()` unnumbered. With no range, the result holds the
whole file even if the displayed output is truncated. Use the whole file’s `.text` for `edit_file(expected=...)`.

## What to investigate next

1. **Interactive processes.** The [CLI shell tools][shell] let `exec_command` return a running session and
   `write_stdin` send input or poll with an empty string. FreeHand’s `bash()` waits for completion. Compare a
   helper pair with `subprocess.Popen` for a dev server and a long test run. Check buffered output, interrupts,
   timeouts, cleanup on reset and what to do in stateless mode before committing to session IDs.
2. **Structured search.** Try returning `(path, line, text)` matches that can feed `read_file` directly. Compare
   with `bash()` plus `rg` or Python search. Specify ignore rules, binary files, result limits and behavior when
   `rg` is not installed. The CLI [removed `grep_files`][remove-grep]; there is no reason to copy its API blindly.
3. **Aliases and listings.** `context.view("before.png", "after.png")` already handles multiple images. Consider a
   `view_image` alias only if calls to the [CLI name][image] actually fail often. `Path.iterdir()` and `bash("ls")`
   already cover basic listings; the CLI also [removed `list_dir`][remove-list].

Keep planning and delegation out of the helper set. For each proposal, compare the same tasks, model and budget
against the [existing Python modes](benchmarks.md#python-tool). Track task success, tool errors and retries,
model round trips, tokens (including descriptions) and elapsed time. Test the effect of examples separately
from the effect of an additional helper. No model-performance gain has been measured here.

[guide]: https://developers.openai.com/cookbook/examples/gpt-5/codex_prompting_guide
[issue]: https://github.com/openai/codex/issues/2235
[article]: https://dev.to/alexchen31337/the-harness-problem-is-real-and-the-edit-tool-is-where-it-starts-nff
[parser]: https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/apply-patch/src/parser.rs
[matcher]: https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/apply-patch/src/seek_sequence.rs
[reader]: https://github.com/openai/codex/blob/c6ffe9abab04/codex-rs/core/src/tools/handlers/read_file.rs
[remove-read]: https://github.com/openai/codex/pull/15773
[remove-grep]: https://github.com/openai/codex/pull/15775
[remove-list]: https://github.com/openai/codex/pull/21170
[shell]: https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/core/src/tools/handlers/shell_spec.rs
[image]: https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/core/src/tools/handlers/view_image_spec.rs
