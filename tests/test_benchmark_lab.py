"""Offline checks for the long lab benchmark: the graders must accept a correct solution and nothing less."""
import json
from pathlib import Path
import random
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-lab.py"
lab = SimpleNamespace(**runpy.run_path(str(SCRIPT)))

# The reference tracer as a drop-in renderer, so that the graders run the package the way they do in a trial.
SOLUTION = '''
import json, runpy
R = runpy.run_path({script!r})


def render_scene(scene, filter="nearest", **options):
    options = options if filter == "rowstrip" else dict(width=1)
    return R["filtered"](scene, R["masks"](scene), options.get("width", 2), options.get("stagger", 0))
'''
MAIN = '''
import json, sys
from pathlib import Path
from .render import R, render_scene
width, stagger = int(sys.argv[4]), int(sys.argv[6])
result = {}
for path in Path(sys.argv[2]).rglob("*.json"):
    scene = json.loads(path.read_text())
    before, after = render_scene(scene), render_scene(scene, "rowstrip", width=width, stagger=stagger)
    result[scene["name"]] = dict(before=round(R["crawl"](before), 4), after=round(R["crawl"](after), 4),
                                 sharpness=round(R["sharpness"](after, scene["width"]), 4))
print(json.dumps(result))
'''


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    return lab.Task(tmp_path_factory.mktemp("work"), tmp_path_factory.mktemp("private"))


def test_height_intervals_match_the_documented_rounding():
    rng = random.Random(5)
    for _ in range(3000):
        slope, low = rng.randint(-8, 8), rng.randint(-60, 60)
        high = low + rng.randint(0, 40)
        first, last = lab.steps(low, high, slope)
        assert [t for t in range(65) if first <= t <= last] == [
            t for t in range(65) if low <= t * slope // 8 <= high]


def test_graders_reject_the_lab_as_found_and_accept_a_solution(task):
    graders = {name: check for name, _, check in task.questions()}
    assert graders["fix"]("") == {"hidden_scenes": False, "tests": True}
    assert not any(graders["compare"]("")[key] for key in ("output",))
    wrong = {"alley": 0}
    assert not any(all(graders[name](json.dumps(wrong)).values()) for name in graders if name not in lab.CODING)

    package = task.work / "shadowlab"
    (package / "render.py").write_text(SOLUTION.format(script=str(SCRIPT)))
    (package / "scene.py").write_text("import json\n\n\ndef load(path):\n    return json.load(open(path))\n")
    (package / "__main__.py").write_text(MAIN)
    (task.work / "tests/test_lab.py").write_text("")
    for name in lab.CODING:
        # An empty suite counts as failing, so only look at what the solution itself does.
        checks = graders[name]("")
        checks.pop("tests")
        assert checks and all(checks.values()), (name, checks)


def test_bugs_show_in_some_recordings_and_not_in_others(task):
    names = list(task.old)
    before, _ = lab.lab_render(task.original, [task.original / "scenes" / f"{n}.json" for n in names])
    same = {name for name, frames in zip(names, before) if frames == task.exact[name]}
    assert same == {"alley", "grove", "harbor"}


def test_answers_allow_only_rounding_differences():
    assert lab.same('{"a": [1, 0.12341]}', {"a": [1, 0.1234]})
    assert not lab.same('{"a": [2, 0.1234]}', {"a": [1, 0.1234]})
    assert not lab.same('{"a": [1, 0.1240]}', {"a": [1, 0.1234]})
    assert not lab.same("text", {}) and not lab.same("{}", {"a": 1})


def test_preview_lists_the_questions_without_starting_a_trial(tmp_path):
    out = subprocess.check_output([sys.executable, SCRIPT, "--out", tmp_path], text=True)
    assert "Preview only" in out and out.count("\n[") == 12
    assert not list(tmp_path.iterdir())
