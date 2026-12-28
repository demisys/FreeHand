"""Optional-target API in benchmark cells only. Like the regular context, loaded by path in the workspace."""
import runpy
from pathlib import Path


edit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/freehand/runtime/context_edit.py"))


class Context(edit["Context"]):
    def rewind(self, *args, **kwargs):
        # The two-argument call and keyword forms still work.
        if len(args) == 1 and "notes" not in kwargs:
            kwargs["notes"], args = args[0], ()
        if args or "to" in kwargs:
            return super().rewind(*args, **kwargs)
        self.after_notes = True
        try:
            super().rewind(to=0, **kwargs)
        finally:
            self.after_notes = False

    def _write(self, data):
        if getattr(self, "after_notes", False):
            data["_context_rewind"]["after_notes"] = True
        super()._write(data)
