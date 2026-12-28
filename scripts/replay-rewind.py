"""List reminders in a saved Freehand benchmark, or buy one new response without executing its tools."""
import argparse
import ast
import json
from pathlib import Path
import runpy
import tempfile
import time
from types import SimpleNamespace

from freehand.runtime import compaction, context_edit


bench = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name("benchmark-rewind.py"))))


def decisions(session):
    """A snapshot includes the cut itself; stop just before the answer, including the question."""
    files = sorted((session / "log/outputs").glob("rewind-*.json"))
    seen = set()
    for path in [*files, session / "transcript.json"]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw["items"] if isinstance(raw, dict) else raw
        for i, item in enumerate(items):
            if item.get("role") not in ("system", "user"):
                continue
            text = compaction.text(item.get("content"))
            if not text.startswith("[harness]") or not text.endswith("rewinding cost less over the work ahead?"):
                continue
            if text not in seen:
                seen.add(text)
                yield items[:i + 1]


def score(calls, items, variant):
    """Classify literal calls, never run generated code. Computed arguments need manual inspection."""
    for tool in calls:
        code = json.loads(tool["arguments"]).get("code", "")
        if "context.rewind" not in code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return {"choice": "invalid"}
        for expr in tree.body:
            call = expr.value if isinstance(expr, ast.Expr) else None
            if not isinstance(call, ast.Call) or ast.unparse(call.func) != "context.rewind":
                continue
            try:
                args = [ast.literal_eval(arg) for arg in call.args]
                keywords = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            except (ValueError, TypeError):
                return {"choice": "computed"}
            # Use the real reader and writer: the optional-target API marks the request when saving.
            cls = context_edit.Context
            if variant == "incremental":
                cls = runpy.run_path(str(Path(__file__).with_name("rewind_incremental.py")))["Context"]
            with tempfile.TemporaryDirectory() as folder:
                context = cls.__new__(cls)
                context._path = Path(folder) / "transcript.json"
                context._path.write_text(json.dumps(items), encoding="utf-8")
                context.cancel()
                context._start_cell("replay")
                try:
                    context.rewind(*args, **keywords)
                except (ValueError, TypeError):
                    return {"choice": "invalid"}
                request = context._read()["_context_rewind"]
            to = "previous" if request.get("after_notes") else request["to"]
            return dict(choice="rewind", target=to, notes_chars=len(request["notes"]), kept_chars=len(request["kept"]))
    return {"choice": "continue"}


def sample(talk, items, variant):
    # A changed prompt needs a fresh Claude session. Freehand retells its history as labelled text.
    agent = talk._agent
    agent.items = items
    start = time.monotonic()
    resp = agent.call_model()
    seconds = time.monotonic() - start
    agent.account(resp)
    _, calls, _ = agent.provider.digest(resp)
    return dict(variant=variant, elapsed_s=round(seconds, 2), input_tokens=agent.meta["input_tokens"],
                output_tokens=agent.meta["output_tokens"], usd=talk.shown_cost, **score(calls, items, variant))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="trusted freehand-rewind benchmark directory, not a personal session")
    parser.add_argument("--point", type=int, help="one-based reminder index")
    parser.add_argument("--run", choices=["current", "short", "incremental"], help="spend plan quota on one response")
    parser.add_argument("--out", type=Path, help="new directory for this one sample")
    args = parser.parse_args()
    metrics = json.loads((args.trial / "metrics.json").read_text(encoding="utf-8"))
    if metrics["mode"] != "freehand-rewind" or metrics.get("variant", "current") != "current":
        parser.error("select a current-guide Freehand rewind benchmark")
    points = decisions(args.trial / "session")
    if not args.run:
        sizes = [len(items) for items in points]
        print(f"Preview only. {len(sizes)} reminders.")
        for i, size in enumerate(sizes, 1):
            print(i, size, "items")
        return
    items = next((items for i, items in enumerate(points, 1) if i == args.point), None)
    if not args.out or not items:
        parser.error("--run requires --out and an available --point")
    model = metrics["model"]
    bench.use_prices(model)
    with bench.trial_slot(parser), tempfile.TemporaryDirectory(prefix="replay-") as work, \
            tempfile.TemporaryDirectory() as cells:
        args.out.mkdir(mode=0o700, parents=True)
        talk = bench.FreehandConversation(model, metrics["effort"], Path(work), args.out, Path(cells) / "harness",
                                          1, variant=args.run, context_rewind=True)
        try:
            result = sample(talk, items, args.run)
        finally:
            try:
                talk.close()
            finally:
                talk.purge()
    output = json.dumps(dict(point=args.point, **result))
    (args.out / "sample.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
