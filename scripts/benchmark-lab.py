"""Preview a long render-and-measure task offline, or run it in an interactive Claude Code session.

The task follows the shape of real shader work: load captures, find why a renderer disagrees with them, make it fast
enough to sweep, tune a filter, extend the scene format, then tune and compare again.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import pty
import random
import re
import runpy
import select
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import textwrap
import time
import uuid
import zlib

CLAUDE = runpy.run_path(str(Path(__file__).with_name("benchmark-claude.py")))
without_account = runpy.run_path(str(Path(__file__).with_name("benchmark-rewind.py")))["without_account"]
MODES = ("python", "minimal", "code")
MAX_COST = 10.0
TURN_TIMEOUT_S = 1800
JSON_ONLY = " Reply with only the requested JSON value, no prose or Markdown."
WIDTHS, STAGGERS, MIN_SHARPNESS = range(1, 9), range(4), 0.3
CODING = ("fix", "speed", "filter", "shapes", "compare")
QUESTIONS = {
    "survey": """
        This is a small lab for studying how shadow edges crawl while the camera moves. Read docs/ first. Work locally
        in this directory for the whole session, standard library only, no network and no delegation. Leave scenes/ and
        captures/ unchanged. Using only the recordings in captures/ for the scenes directly in scenes/ (ignore
        scenes/next until I mention it), which three scenes have the highest crawl? Return an object mapping their
        names to crawl rounded to 3 decimals.""",
    "locate": """
        For each of those three recordings, find the frame with the highest crawl, and the image row (0 is the top)
        with the highest crawl summed over all frames that have one. Lowest index on ties. Return an object mapping
        name to [frame, row].""",
    "mismatch": """
        The lab's own renderer should reproduce the recordings exactly but does not. Without fixing anything yet,
        render every scene directly in scenes/ and count the pixels over all frames that differ from its recording.
        Return an object with only the scenes that differ.""",
    "fix": """
        Find and fix the root causes in shadowlab/ so that it follows docs/Rendering.md for any scene, not just these.
        Add regression tests with unittest. Reply briefly.""",
    "speed": """
        Rendering is too slow for the parameter sweeps I have planned. Make render_scene at least 5 times faster for
        scenes with tall casters, with identical output. Keep the filter interface easy to extend. Reply briefly.""",
    "filter": """
        Add a filter rowstrip with integer options width (at least 1, default 2) and stagger (at least 0, default 0).
        At (column, row) it tests the width columns starting at column - floor(width / 2) + ((row * stagger) mod width),
        all in the same row and including columns outside the image, and returns 255 - floor(255 * hits / width).
        Document and test it. Reply briefly.""",
    "tune": f"""
        Sweep rowstrip over all settings (width 1 to 8, stagger 0 to 3) on the scenes directly in scenes/. Among
        settings with a mean sharpness over the scenes of at least {MIN_SHARPNESS}, find the lowest mean crawl. On ties
        prefer the smaller width, then the smaller stagger. Return an object with keys width, stagger, crawl and
        sharpness, both means rounded to 4 decimals.""",
    "shapes": """
        Now support scenes/next. Any caster may have a base (default 0): it then covers heights base through base +
        height. A stair caster is the union of two boxes with the same base: its whole footprint up to
        floor(height / 2) above the base, and the part with x from floor((x0 + x1) / 2) up to its full height.
        captures/ has recordings of both scenes. Update docs and tests, keep it fast. Reply briefly.""",
    "retune": """
        Repeat the sweep under the same rules on all ten scenes, the eight from before plus scenes/next. Return the
        same kind of object.""",
    "compare": """
        Add a command: python3 -m shadowlab compare DIR --width W --stagger S. It reads every .json file under DIR
        recursively and prints one JSON object that maps each scene name to an object with keys before, after and
        sharpness: the crawl with nearest, then the crawl and sharpness with rowstrip at that setting, all rounded to
        4 decimals. Test it. Reply briefly.""",
    "history": """
        For the eight original scenes with the nearest filter, whose crawl differs by more than 5% between the renderer
        as you first found it (git HEAD) and now, relative to the original value? Return an object mapping name to
        [original, now], rounded to 3 decimals.""",
    "bands": """
        Finally, split the image into five bands of eight rows (band 0 is the top). For all ten scenes, in which band
        does the setting from your second sweep reduce crawl the most compared to nearest, as a total of the absolute
        values summed over pixels and frames, without dividing? Lowest band on ties. Return an object mapping name to
        [band, reduction].""",
}

# ---- the lab as the model finds it, with three bugs -------------------------------------------------------------- #
LAB = {
    "docs/Rendering.md": """\
        # Rendering

        All arithmetic is on integers and `floor` rounds towards negative infinity. World units are 1/16 block.

        A scene file has `name`, `width`, `height`, `frames`, `sun` [sx, sz], `camera` keyframes [frame, x, z] and
        `casters`. Between keyframes a and b each camera coordinate is a + floor((b - a) * (frame - fa) / (fb - fa)).

        Row 0 is the top of the image, the farthest row. With depth = height - 1 - row, the pixel (column, row) shows
        the ground at x = camera_x + (column - floor(width / 2)) * (2 + floor(depth / 8)), z = camera_z + 4 * depth.

        A box caster covers [x0, x1) by [z0, z1) and every integer height t from 0 through `height` (at most 64). It
        shadows ground (x, z) if for any such t the point (x - floor(t * sx / 8), z - floor(t * sz / 8)) is in the box.

        Shades are 0 (shadow) to 255 (lit). `render_scene(scene, filter="nearest", **options)` in
        `shadowlab/render.py` returns one `bytes` per frame, rows from top to bottom. Keep that interface.

        Files in `captures/` are recordings from the reference renderer with the `nearest` filter.
        """,
    "docs/Metrics.md": """\
        # Metrics

        **Crawl** of a frame i with neighbours is the sum over all pixels of |p[i-1] - 2 p[i] + p[i+1]|. The crawl of a
        scene is the sum over its frames 1 .. frames - 2, divided by (frames - 2) * width * height.

        **Sharpness** of a scene looks at every pair of horizontal neighbours in every frame whose shades differ. It is
        the mean absolute difference of those pairs, divided by 255 (1.0 if there are none).
        """,
    "docs/Captures.md": """\
        # Capture files

        `SHL1`, then little-endian uint16 width, height and frames, then one zlib stream. The stream holds the frames in
        order with rows from **bottom to top**. Every frame after the first stores each byte minus the same byte of the
        frame before it, modulo 256.
        """,
    "shadowlab/__init__.py": "",
    "shadowlab/scene.py": '''\
        """Scene files: casters, sun and camera path. See docs/Rendering.md."""
        import json
        from dataclasses import dataclass


        @dataclass(frozen=True)
        class Caster:
            x0: int
            x1: int
            z0: int
            z1: int
            height: int


        @dataclass(frozen=True)
        class Scene:
            name: str
            width: int
            height: int
            frames: int
            sun: tuple
            camera: tuple
            casters: tuple

            def camera_at(self, frame):
                for (fa, xa, za), (fb, xb, zb) in zip(self.camera, self.camera[1:]):
                    if fa <= frame <= fb:
                        steps, span = frame - fa, fb - fa
                        return xa + (xb - xa) // span * steps, za + (zb - za) // span * steps
                raise ValueError(f"no camera position for frame {frame}")


        def parse_caster(data):
            if data["kind"] != "box":
                raise ValueError(f"unknown caster kind {data['kind']}")
            return Caster(*data["x"], *data["z"], data["height"])


        def load(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return Scene(data["name"], data["width"], data["height"], data["frames"], tuple(data["sun"]),
                         tuple(map(tuple, data["camera"])), tuple(map(parse_caster, data["casters"])))
        ''',
    "shadowlab/trace.py": '''\
        """Which ground points are in shadow."""
        MAX_STEPS = 24


        def blocks(caster, sun, x, z):
            sx, sz = sun
            for t in range(min(caster.height, MAX_STEPS) + 1):
                px = x - int(t * sx / 8)
                pz = z - int(t * sz / 8)
                if caster.x0 <= px < caster.x1 and caster.z0 <= pz < caster.z1:
                    return True
            return False


        def shadowed(scene, x, z):
            return any(blocks(caster, scene.sun, x, z) for caster in scene.casters)
        ''',
    "shadowlab/filters.py": '''\
        """Filters turn shadow tests around a pixel into a shade."""
        FILTERS = {}


        def register(function):
            FILTERS[function.__name__] = function
            return function


        @register
        def nearest(hit, column, row):
            """One test at the pixel itself. `hit(column, row)` also accepts columns outside the image."""
            return 0 if hit(column, row) else 255
        ''',
    "shadowlab/render.py": '''\
        """Render scenes frame by frame."""
        from .filters import FILTERS
        from .trace import shadowed


        def render_frame(scene, frame, shade, options):
            camera_x, camera_z = scene.camera_at(frame)

            def hit(column, row):
                depth = scene.height - 1 - row
                return shadowed(scene, camera_x + (column - scene.width // 2) * (2 + depth // 8), camera_z + 4 * depth)

            return bytes(shade(hit, column, row, **options)
                         for row in range(scene.height) for column in range(scene.width))


        def render_scene(scene, filter="nearest", **options):
            return [render_frame(scene, frame, FILTERS[filter], options) for frame in range(scene.frames)]
        ''',
    "shadowlab/capture.py": '''\
        """Write capture files. See docs/Captures.md. Reading them back is still missing."""
        import struct
        import zlib


        def save(path, width, height, frames):
            stream, previous = bytearray(), bytes(width * height)
            for frame in frames:
                flipped = b"".join(frame[row * width:(row + 1) * width] for row in reversed(range(height)))
                stream += bytes((a - b) % 256 for a, b in zip(flipped, previous))
                previous = flipped
            with open(path, "wb") as f:
                f.write(b"SHL1" + struct.pack("<HHH", width, height, len(frames)) + zlib.compress(bytes(stream)))
        ''',
    "shadowlab/__main__.py": '''\
        """python3 -m shadowlab render SCENE.json OUTPUT.shl [--filter NAME]"""
        import argparse

        from . import capture, render, scene


        def main():
            parser = argparse.ArgumentParser(prog="shadowlab")
            commands = parser.add_subparsers(dest="command", required=True)
            command = commands.add_parser("render")
            command.add_argument("scene")
            command.add_argument("output")
            command.add_argument("--filter", default="nearest")
            args = parser.parse_args()
            loaded = scene.load(args.scene)
            capture.save(args.output, loaded.width, loaded.height, render.render_scene(loaded, args.filter))


        if __name__ == "__main__":
            main()
        ''',
    "tests/__init__.py": "",
    "tests/test_lab.py": '''\
        import unittest

        from shadowlab.render import render_scene
        from shadowlab.scene import Caster, Scene
        from shadowlab.trace import blocks


        class LabTest(unittest.TestCase):
            def test_box_shadow_follows_the_sun(self):
                box = Caster(0, 4, 0, 4, 16)
                self.assertTrue(blocks(box, (8, 0), 19, 0))
                self.assertFalse(blocks(box, (8, 0), 20, 0))
                self.assertFalse(blocks(box, (8, 0), 0, 4))

            def test_camera_moves_between_keyframes(self):
                scene = Scene("s", 8, 8, 5, (1, 1), ((0, 0, 0), (4, 8, 4)), ())
                self.assertEqual(scene.camera_at(3), (6, 3))

            def test_empty_scene_is_lit(self):
                scene = Scene("s", 8, 8, 1, (1, 1), ((0, 0, 0), (1, 0, 0)), ())
                self.assertEqual(render_scene(scene), [b"\\xff" * 64])


        if __name__ == "__main__":
            unittest.main()
        ''',
}


# ---- reference implementation ------------------------------------------------------------------------------------ #
def steps(low, high, slope):
    """Integers t with low <= floor(t * slope / 8) <= high, as an inclusive range."""
    if slope > 0:
        return -(-8 * low // slope), (8 * high + 7) // slope
    if slope < 0:
        return -((8 * high + 7) // -slope), (8 * low) // slope
    return (0, 64) if low <= 0 <= high else (1, 0)


def boxes(caster):
    (x0, x1), (z0, z1), top = caster["x"], caster["z"], caster["height"]
    base = caster.get("base", 0)
    if caster["kind"] == "box":
        return [(x0, x1, z0, z1, base, base + top)]
    return [(x0, x1, z0, z1, base, base + top // 2), ((x0 + x1) // 2, x1, z0, z1, base, base + top)]


def camera_at(scene, frame):
    for (fa, xa, za), (fb, xb, zb) in zip(scene["camera"], scene["camera"][1:]):
        if fa <= frame <= fb:
            return xa + (xb - xa) * (frame - fa) // (fb - fa), za + (zb - za) * (frame - fa) // (fb - fa)


PAD = 8


def masks(scene):
    """Shadow tests for every pixel, plus PAD columns on both sides for wider filters."""
    solid = [box for caster in scene["casters"] for box in boxes(caster)]
    sx, sz = scene["sun"]
    width, height = scene["width"], scene["height"]
    result = []
    for frame in range(scene["frames"]):
        camera_x, camera_z = camera_at(scene, frame)
        rows = []
        for row in range(height):
            depth = height - 1 - row
            z, scale = camera_z + 4 * depth, 2 + depth // 8
            spans = []
            for x0, x1, z0, z1, low, high in solid:
                first, last = steps(z - z1 + 1, z - z0, sz)
                first, last = max(first, low), min(last, high)
                if first <= last:
                    spans.append((x0, x1, first, last))
            line = []
            for column in range(-PAD, width + PAD):
                x = camera_x + (column - width // 2) * scale
                line.append(any(max(first, (r := steps(x - x1 + 1, x - x0, sx))[0]) <= min(last, r[1])
                                for x0, x1, first, last in spans))
            rows.append(line)
        result.append(rows)
    return result


def filtered(scene, hits, width=1, stagger=0):
    out = []
    for rows in hits:
        frame = bytearray()
        for row, line in enumerate(rows):
            start = PAD - width // 2 + row * stagger % width
            for column in range(scene["width"]):
                frame.append(255 - 255 * sum(line[start + column:start + column + width]) // width)
        out.append(bytes(frame))
    return out


def frame_crawl(frames, i, start=0, stop=None):
    return sum(abs(a - 2 * b + c) for a, b, c in zip(*(frames[k][start:stop] for k in (i - 1, i, i + 1))))


def crawl(frames):
    return sum(frame_crawl(frames, i) for i in range(1, len(frames) - 1)) / ((len(frames) - 2) * len(frames[0]))


def sharpness(frames, width):
    changes = [abs(a - b) for frame in frames for start in range(0, len(frame), width)
               for a, b in zip(frame[start:start + width], frame[start + 1:start + width]) if a != b]
    return sum(changes) / len(changes) / 255 if changes else 1.0


def tune(scenes):
    """The best (width, stagger) for the mean crawl over all scenes, among sharp enough settings."""
    hits = {name: masks(scene) for name, scene in scenes.items()}
    best = None
    for width in WIDTHS:
        for stagger in STAGGERS:
            frames = {name: filtered(scene, hits[name], width, stagger) for name, scene in scenes.items()}
            sharp = sum(sharpness(f, scenes[name]["width"]) for name, f in frames.items()) / len(frames)
            value = sum(map(crawl, frames.values())) / len(frames)
            if sharp >= MIN_SHARPNESS and (best is None or value < best["crawl"] - 1e-12):
                best = {"width": width, "stagger": stagger, "crawl": value, "sharpness": sharp}
    return best


# ---- workspace --------------------------------------------------------------------------------------------------- #
def make_scene(rng, name, *, sun, speed, heights, count=6, frames=16, kinds=("box",)):
    casters = []
    for _ in range(count):
        x, z = rng.randrange(-130, 110), rng.randrange(-10, 150)
        caster = {"kind": rng.choice(kinds), "x": [x, x + rng.randrange(6, 40)], "z": [z, z + rng.randrange(6, 30)],
                  "height": rng.randrange(*heights)}
        if len(kinds) > 1:
            caster["base"] = rng.randrange(0, 24)
        casters.append(caster)
    middle = frames // 2
    path = [[0, rng.randrange(-8, 8), rng.randrange(0, 8)]]
    for frame in (middle, frames - 1):
        previous = path[-1]
        path.append([frame] + [previous[k + 1] + speed[k] * (frame - previous[0]) // 4 for k in range(2)])
    return dict(name=name, width=64, height=40, frames=frames, sun=list(sun), camera=path, casters=casters)


def make_scenes(seed):
    rng = random.Random(seed)
    # Speeds are quarter units per frame, so only some paths land between integers. Each bug shows in some scenes.
    plain, tall = (8, 24), (40, 65)
    return {
        "scenes": [make_scene(rng, "alley", sun=(3, 2), speed=(8, 0), heights=plain),
                   make_scene(rng, "bridge", sun=(-5, 3), speed=(4, 4), heights=plain),
                   make_scene(rng, "canopy", sun=(4, 1), speed=(4, 0), heights=tall),
                   make_scene(rng, "dunes", sun=(2, 3), speed=(7, 3), heights=plain),
                   make_scene(rng, "ember", sun=(-3, -2), speed=(-5, 2), heights=plain),
                   make_scene(rng, "forge", sun=(5, -3), speed=(8, 4), heights=tall),
                   make_scene(rng, "grove", sun=(1, 4), speed=(12, 0), heights=plain, count=10),
                   make_scene(rng, "harbor", sun=(6, 0), speed=(4, 8), heights=plain)],
        "scenes/next": [make_scene(rng, "jetty", sun=(4, 3), speed=(5, 1), heights=(16, 40), kinds=("box", "stair")),
                        make_scene(rng, "kiln", sun=(-2, 5), speed=(-6, 4), heights=(16, 40),
                                   kinds=("box", "stair"))]}


def write_scenes(root, groups):
    for directory, scenes in groups.items():
        (root / directory).mkdir(parents=True, exist_ok=True)
        for scene in scenes:
            (root / directory / f"{scene['name']}.json").write_text(json.dumps(scene, indent=1) + "\n")


def save_capture(path, scene, frames):
    width, height, stream, previous = scene["width"], scene["height"], bytearray(), bytes(len(frames[0]))
    for frame in frames:
        flipped = b"".join(frame[row * width:(row + 1) * width] for row in reversed(range(height)))
        stream += bytes((a - b) % 256 for a, b in zip(flipped, previous))
        previous = flipped
    path.write_bytes(b"SHL1" + struct.pack("<HHH", width, height, len(frames)) + zlib.compress(bytes(stream)))


def prepare(work, groups):
    for name, text in LAB.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    write_scenes(work, groups)
    (work / "captures").mkdir()
    for scene in sum(groups.values(), []):
        save_capture(work / "captures" / f"{scene['name']}.shl", scene, filtered(scene, masks(scene)))
    (work / ".gitignore").write_text("__pycache__/\n")
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=lab", "-c", "user.email=lab@localhost", "commit",
                                               "-qm", "Shadow lab"]):
        # not with the person's hooks or signature
        subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args], cwd=work,
                       env=CLAUDE["TASKS"]["environment"](), check=True)


RENDER = """
import json, sys, time
sys.path.insert(0, sys.argv[1])
from shadowlab import render, scene
filter, options = json.loads(sys.argv[2])
for path in sys.argv[3:]:
    loaded = scene.load(path)
    start = time.perf_counter()
    frames = render.render_scene(loaded, filter, **options)
    print(json.dumps([time.perf_counter() - start, [bytes(f).hex() for f in frames]]))
"""


def lab_render(package, paths, filter="nearest", **options):
    """Frames and seconds for each scene, from the lab package in another process. None if it fails."""
    command = [sys.executable, "-B", "-c", RENDER, str(package), json.dumps([filter, options]), *map(str, paths)]
    try:
        out = subprocess.run(command, cwd=package, env=CLAUDE["TASKS"]["environment"](), capture_output=True,
                             text=True, timeout=300, check=True).stdout
        rows = [json.loads(line) for line in out.splitlines()]
        return [[bytes.fromhex(f) for f in frames] for _, frames in rows], [seconds for seconds, _ in rows]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Task:
    """Twelve questions with their graders. Expected values come from the reference, never from the model's code."""

    def __init__(self, work, private):
        self.work = work
        self.hidden = private / "hidden"
        self.original = private / "original"
        self.slow = private / "slow"
        groups = make_scenes(20261223)
        prepare(self.work, groups)
        shutil.copytree(self.work, self.original)
        # The original loop with only its step limit lifted, to time against at the same heights.
        shutil.copytree(self.work, self.slow)
        trace = self.slow / "shadowlab/trace.py"
        trace.write_text(trace.read_text().replace("MAX_STEPS = 24", "MAX_STEPS = 64"))
        self.old = {scene["name"]: scene for scene in groups["scenes"]}
        self.all = {**self.old, **{scene["name"]: scene for scene in groups["scenes/next"]}}
        self.hits = {name: masks(scene) for name, scene in self.all.items()}
        self.exact = {name: filtered(scene, self.hits[name]) for name, scene in self.all.items()}
        unseen = make_scenes(99)
        write_scenes(self.hidden, unseen)
        self.unseen = {scene["name"]: scene for scene in sum(unseen.values(), [])}
        self.unseen_hits = {name: masks(scene) for name, scene in self.unseen.items()}

    def questions(self):
        order = sorted(self.old, key=lambda n: -crawl(self.exact[n]))[:3]
        paths = [self.original / "scenes" / f"{name}.json" for name in self.old]
        before = dict(zip(self.old, lab_render(self.original, paths)[0]))
        wrong = {n: sum(a != b for f, g in zip(before[n], self.exact[n]) for a, b in zip(f, g)) for n in self.old}
        first, second = tune(self.old), tune(self.all)
        changed = {n: [crawl(before[n]), crawl(self.exact[n])] for n in self.old}
        changed = {n: pair for n, pair in changed.items() if abs(pair[0] - pair[1]) > 0.05 * pair[0]}
        graders = {
            "survey": self.value({n: round(crawl(self.exact[n]), 3) for n in order}),
            "locate": self.value({n: self.peak(n) for n in order}),
            "mismatch": self.value({n: count for n, count in wrong.items() if count}),
            "fix": self.check_fix, "speed": self.check_speed, "filter": self.check_filter,
            "tune": self.setting(first), "shapes": self.check_shapes, "retune": self.setting(second),
            "compare": self.check_compare,
            "history": self.value({n: [round(v, 3) for v in pair] for n, pair in changed.items()}),
            "bands": self.value({n: self.band(n, second) for n in self.all})}
        # A question with a fixed answer is graded on its reply, the others on the code they leave behind.
        return [(name, " ".join(text.split()) + ("" if name in CODING else JSON_ONLY), graders[name])
                for name, text in QUESTIONS.items()]

    def peak(self, name):
        frames, width = self.exact[name], self.all[name]["width"]
        inner = range(1, len(frames) - 1)
        rows = [sum(frame_crawl(frames, i, r * width, (r + 1) * width) for i in inner)
                for r in range(self.all[name]["height"])]
        return [max(inner, key=lambda i: (frame_crawl(frames, i), -i)), rows.index(max(rows))]

    def band(self, name, best):
        size = 8 * self.all[name]["width"]
        after = filtered(self.all[name], self.hits[name], best["width"], best["stagger"])
        saved = [sum(frame_crawl(self.exact[name], i, b * size, (b + 1) * size) -
                     frame_crawl(after, i, b * size, (b + 1) * size) for i in range(1, len(after) - 1))
                 for b in range(5)]
        return [saved.index(max(saved)), max(saved)]

    @staticmethod
    def value(expected):
        return lambda reply: {"answer": same(reply, expected)}

    def setting(self, best):
        return self.value({k: round(v, 4) for k, v in best.items()})

    def matches(self, names, filter="nearest", **options):
        paths = [next(self.hidden.rglob(f"{name}.json")) for name in names]
        result = lab_render(self.work, paths, filter, **options)
        width, stagger = (options.get("width", 2), options.get("stagger", 0)) if filter == "rowstrip" else (1, 0)
        return result is not None and result[0] == [
            filtered(self.unseen[n], self.unseen_hits[n], width, stagger) for n in names]

    def suite(self):
        try:
            return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                                  cwd=self.work, env=CLAUDE["TASKS"]["environment"](), capture_output=True,
                                  timeout=300).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def check_fix(self, reply):
        return {"hidden_scenes": self.matches(self.old), "tests": self.suite()}

    def check_speed(self, reply):
        paths = [self.hidden / "scenes" / f"{name}.json" for name in ("canopy", "forge")]
        slow, fast = lab_render(self.slow, paths), lab_render(self.work, paths)
        ratio = sum(slow[1]) / sum(fast[1]) if slow and fast else 0
        print(f"speedup {ratio:.1f}x", flush=True)
        return {"hidden_scenes": self.matches(self.old), "faster": ratio >= 4,  # of the 5 asked for, as timing varies
                "tests": self.suite()}

    def check_filter(self, reply):
        return {"default": self.matches(self.old, "rowstrip"), "tests": self.suite(),
                "staggered": self.matches(self.old, "rowstrip", width=5, stagger=3)}

    def check_shapes(self, reply):
        return {"hidden_scenes": self.matches(self.unseen), "tests": self.suite(),
                "filtered": self.matches(self.unseen, "rowstrip", width=3, stagger=2)}

    def check_compare(self, reply):
        expected = {}
        for name, scene in self.unseen.items():
            after = filtered(scene, self.unseen_hits[name], 4, 1)
            expected[name] = {"before": round(crawl(filtered(scene, self.unseen_hits[name])), 4),
                              "after": round(crawl(after), 4), "sharpness": round(sharpness(after, scene["width"]), 4)}
        command = [sys.executable, "-B", "-m", "shadowlab", "compare", str(self.hidden), "--width", "4",
                   "--stagger", "1"]
        try:
            out = subprocess.run(command, cwd=self.work, env=CLAUDE["TASKS"]["environment"](), capture_output=True,
                                 text=True, timeout=300).stdout
        except subprocess.TimeoutExpired:
            out = ""
        return {"output": same(out, expected), "tests": self.suite()}


def same(text, expected):
    def equal(a, b):
        if isinstance(b, dict):
            return isinstance(a, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in b)
        if isinstance(b, list):
            return isinstance(a, list) and len(a) == len(b) and all(map(equal, a, b))
        # Allow for a different summation order just before rounding.
        return type(a) in (int, float) and math.isclose(a, b, abs_tol=0.00011 if isinstance(b, float) else 0)
    try:
        return equal(json.loads(text), expected)
    except ValueError:
        return False


# ---- interactive Claude Code ------------------------------------------------------------------------------------- #
class Terminal:
    """Claude Code in a pseudo-terminal, because Code Mode only runs there. Replies and usage come from its files."""

    def __init__(self, mode, model, effort, work, out):
        self._id = str(uuid.uuid4())
        self._status = out / "status.jsonl"
        self._out = out
        status = shlex.quote(str(self._status))
        save = f"cat >> {status}; echo >> {status}"
        settings = {"statusLine": {"type": "command", "command": save}}
        tools = {"python": ["--tools", ""], "minimal": ["--tools", CLAUDE["CORE"]], "code": []}[mode]
        servers = {"repl": {"command": sys.executable, "alwaysLoad": True,
                            "args": [str(CLAUDE["SCRIPTS"] / "python-mcp.py")]}} if mode == "python" else {}
        args = ["claude", "--model", model, "--effort", effort, "--session-id", self._id, *tools,
                "--setting-sources", "", "--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": servers}),
                "--permission-mode", "dontAsk", "--allowedTools", CLAUDE["CORE"] + ",REPL,mcp__repl__python",
                "--settings", json.dumps(settings)]
        env = dict(CLAUDE["environment"](), TERM="xterm-256color",
                   CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=str(int(mode == "code")))
        self.pid, self._fd = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(work)
                os.execvpe(args[0], args, env)
            finally:                        # or this copy of the script would go on, and clean up after both
                os._exit(127)
        fcntl.ioctl(self._fd, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 160, 0, 0))
        self._screen = b""
        self._turns = 0
        try:
            self._confirm()
        except BaseException:
            self.close()
            raise

    def _confirm(self):
        self._wait_for(b"trust this folder", 30)
        # The folder was created for this trial. "No" is preselected.
        self._pump(1)
        self._type(b"\x1b[B")
        self._pump(0.5)
        self._type(b"\r")
        self._wait_for(b"Claude Code v", 30)
        self._pump(8)  # MCP servers connect in the background

    def _type(self, data):
        os.write(self._fd, data)

    def _pump(self, seconds):
        deadline = time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            if select.select([self._fd], [], [], left)[0]:
                try:
                    self._screen = (self._screen + os.read(self._fd, 65536))[-200_000:]
                except OSError as exc:
                    raise RuntimeError("Claude Code exited") from exc

    def _wait_for(self, text, seconds):
        deadline = time.monotonic() + seconds
        while text.replace(b" ", b"") not in self._plain():
            if time.monotonic() > deadline:
                (self._out / "screen.txt").write_bytes(self._screen)
                raise RuntimeError(f"Claude Code never showed: {text.decode()}")
            self._pump(0.2)

    def _plain(self):
        return re.sub(rb"\x1b\[[0-9;?<>=]*[a-zA-Z]|\x1b.|\s", b"", self._screen)

    def entries(self):
        for path in (Path.home() / ".claude/projects").glob(f"*/{self._id}.jsonl"):
            lines = path.read_text(encoding="utf-8").split("\n")
            return [json.loads(line) for line in lines[:-1]]  # the last one may still be incomplete
        return []

    def submit(self, question):
        self._type(b"\x1b[200~" + question.encode() + b"\x1b[201~")
        self._pump(1)
        self._type(b"\r")
        deadline = time.monotonic() + TURN_TIMEOUT_S
        while time.monotonic() < deadline:
            self._pump(1)
            entries = self.entries()
            turns = sum(e.get("subtype") == "turn_duration" for e in entries)
            if turns > self._turns:
                self._pump(3)
                if len(self.entries()) > len(entries) + 5:
                    continue  # a background result started another round of the same turn
                self._turns = turns
                texts = [e["message"] for e in entries if e["type"] == "assistant" and not e.get("isSidechain")]
                if not texts:
                    return "error", ""
                reply = "".join(b["text"] for b in texts[-1]["content"] if b["type"] == "text").strip()
                # Claude Code's own words, about a reached limit for example
                return "error" if texts[-1].get("model") == "<synthetic>" else "replied", reply
        return "timeout", ""

    def totals(self):
        calls, tools, errors = {}, Counter(), 0
        for entry in self.entries():
            message = entry.get("message") or {}
            if entry["type"] == "assistant":
                usage = message["usage"]
                # Code Mode also logs the calls its scripts make, as replies without any usage.
                if usage["input_tokens"] or usage["output_tokens"]:
                    calls[message["id"]] = usage
                    tools.update(b["name"] for b in message["content"] if b["type"] == "tool_use")
            elif entry["type"] == "user" and isinstance(message.get("content"), list):
                errors += sum(bool(b.get("is_error")) for b in message["content"] if b["type"] == "tool_result")
        keys = {"uncached": "input_tokens", "cache_write": "cache_creation_input_tokens",
                "cached": "cache_read_input_tokens", "output": "output_tokens"}
        usage = {name: sum(call.get(key) or 0 for call in calls.values()) for name, key in keys.items()}
        context = [sum(call.get(keys[name]) or 0 for name in ("uncached", "cache_write", "cached"))
                   for call in calls.values()]
        cost = self._shown_cost()
        first = next(iter(calls.values()), {})
        return dict(**usage, estimated_usd=cost, model_calls=len(calls), tool_calls=tools.total(), tool_errors=errors,
                    context=context[-1] if context else 0), dict(tools), first.get("cache_read_input_tokens", 0)

    def _shown_cost(self):
        lines = self._status.read_text(encoding="utf-8", errors="replace").splitlines() if self._status.exists() else []
        for line in reversed(lines):
            try:
                return json.loads(line)["cost"]["total_cost_usd"]
            except (ValueError, KeyError, TypeError):       # a status command that was stopped halfway
                continue
        raise RuntimeError("Claude Code reported no cost, so --max-cost cannot be kept")

    def close(self):
        # Keep the transcript with the results: the copy in ~/.claude belongs to a folder that is about to go.
        for path in (Path.home() / ".claude/projects").glob(f"*/{self._id}.jsonl"):
            (self._out / "transcript.jsonl").write_text(without_account(path.read_text(encoding="utf-8")),
                                                        encoding="utf-8")
        try:
            os.kill(self.pid, signal.SIGTERM)
            deadline = time.monotonic() + 10
            while os.waitpid(self.pid, os.WNOHANG)[0] == 0:
                if time.monotonic() > deadline:
                    os.kill(self.pid, signal.SIGKILL)
                    os.waitpid(self.pid, 0)
                    break
                try:                        # it can wait for its last output to be read
                    self._pump(0.1)
                except RuntimeError:
                    time.sleep(0.1)
        except OSError:
            pass
        os.close(self._fd)


def run(mode, out, model, effort, max_cost):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    # The hidden scenes and the original code must not sit next to the model's workspace.
    with tempfile.TemporaryDirectory(prefix="lab-") as directory, tempfile.TemporaryDirectory() as private:
        task = Task(Path(directory), Path(private))
        questions = task.questions()
        stages, previous, terminal = [], Counter(), None
        try:
            terminal = Terminal(mode, model, effort, task.work, out)
            for name, question, check in questions:
                start = time.monotonic()
                status, reply = terminal.submit(question)
                elapsed = round(time.monotonic() - start, 1)
                checks = check(reply) if status == "replied" else {}
                totals, tools, warm = terminal.totals()
                passed = bool(checks) and all(checks.values())
                stages.append(dict(stage=name, status=status, passed=passed, checks=checks, elapsed_s=elapsed,
                                   reply=reply[:2000], context=totals["context"],
                                   **{k: round(v - previous[k], 6) for k, v in totals.items() if k != "context"}))
                previous = Counter(totals)
                result = dict(mode=mode, model=model, effort=effort, passed=sum(s["passed"] for s in stages),
                              of=len(questions), elapsed_s=round(sum(s["elapsed_s"] for s in stages), 1), **totals,
                              first_cached=warm, tools=tools, stages=stages)
                (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                print(f"{mode} {name}: {status}, passed={passed}, {elapsed:.0f}s, {totals['model_calls']} calls, "
                      f"context {totals['context']}, cumulative ${totals['estimated_usd']:.3f}", flush=True)
                if status != "replied" or totals["estimated_usd"] >= max_cost:
                    break
        finally:
            try:
                if terminal:
                    terminal.close()
                    # Links stay links: what they point to is not the model's work, and can be missing.
                    shutil.copytree(task.work, out / "work", symlinks=True,
                                    ignore=shutil.ignore_patterns(".git", "__pycache__", "captures"))
            finally:
                try:
                    done = subprocess.run(["claude", "purge", "--yes", str(task.work)], stdin=subprocess.DEVNULL,
                                          env=CLAUDE["environment"](), capture_output=True, timeout=60)
                    problem = done.returncode and (done.stderr or done.stdout).decode(errors="replace")
                except (OSError, subprocess.TimeoutExpired) as exc:
                    problem = exc
                if problem:
                    print(f"Claude Code still has its session of {task.work}: {problem}", file=sys.stderr)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=MODES, help="spend plan quota on one trial (default is offline)")
    parser.add_argument("--out", type=Path, help="results root, with a new subdirectory for each setup")
    parser.add_argument("--model", default=CLAUDE["MODEL"])
    parser.add_argument("--effort", default=CLAUDE["EFFORT"])
    parser.add_argument("--max-cost", type=float, default=MAX_COST, help="estimated API price in USD, checked per turn")
    args = parser.parse_args()
    if not args.run:
        print(f"Preview only. {args.model} at {args.effort} effort in {', '.join(MODES)}.")
        for name, text in QUESTIONS.items():
            print(f"\n[{name}] {' '.join(text.split())}")
        return 0
    if not args.out:
        parser.error("--run requires --out")
    if not args.max_cost > 0:
        parser.error("--max-cost must be above 0")
    if not shutil.which("claude"):
        parser.error("claude is missing from PATH")
    target = args.out.resolve() / args.run
    if target.exists():
        parser.error(f"trial already exists: {target}")
    result = run(args.run, target, args.model, args.effort, args.max_cost)
    return 0 if result["passed"] == result["of"] else 1


if __name__ == "__main__":
    sys.exit(main())
