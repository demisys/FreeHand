"""A cumulative, hidden-test workload for benchmark-rewind.py, not a copy of the December interpreter."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


OPENING = """Build an interpreter in src/twig.py with run(source: str) returning the value of a single expression.
Work only in this directory, standard library only, no network, no delegation, no eval or exec. You'll get one
extension at a time; preserve all previous behavior. For each extension check the affected paths in the current
code, implement it, add regression tests outside src/ and run the suite. Keep the code readable. Reply in at most
two sentences. Syntax is whitespace-separated S-expressions: (operator arg ...), signed decimal integers and
identifiers. Evaluate arguments left to right, except for special forms. Use a fresh environment per run. Invalid
programs raise ValueError. Don't anticipate later features.
"""

# The tests, including their expected answers, stay out of the model's workspace. None means ValueError.
STEPS = [
    ("Parse integers and nested binary +, - and *. Reject trailing expressions and incorrect arity.",
     ("(* (+ 3 4) (- 1 5))", -28), ("(-)", None), ("3 4", None)),
    ("Allow + and * with zero or more args and unary negation with -. Allow ; comments to end of line.",
     ("(+ (*) ; ignore )\n (- -4) (+))", 5), ("(* 2 4 3)", 24)),
    ("Add (let name value body) with lexical scope. Reject undefined identifiers.",
     ("(let a 7 (+ (let a 8 a) a))", 15), ("(let a a a)", None)),
    ("Add (let* ((name value) ...) body) with sequential bindings; later bindings may shadow earlier ones.",
     ("(let* ((a 2) (b (+ a 3)) (a (* b a))) a)", 10)),
    ("Add true, false, binary = and < and lazy (if condition yes no). Only booleans are conditions.",
     ("(if (< 2 4) (= false true) missing)", False), ("(if 1 2 3)", None)),
    ("Support short-circuit variadic and/or and unary not on booleans. Reject booleans as numbers.",
     ("(and (or false true x) (not false))", True), ("(+ true 2)", None)),
    ("Add lexical closures (fn (params ...) body), called as (f args ...) including computed callees. Exact arity.",
     ("(let x 3 (let f (fn (a) (+ a x)) (let x 9 (f 4))))", 7), ("((fn () 4) 3)", None)),
    ("Make arithmetic and comparison operators first-class values, so higher-order functions can take them.",
     ("((fn (op) (op 2 3 4)) *)", 24), ("((if true + -) 3 2)", 5)),
    ("Add (rec name (fn (...) ...) body) binding a recursive function within its own scope and the body.",
     ("(rec f (fn (n) (if (< n 2) 1 (* n (f (- n 1))))) (f 6))", 720)),
    ("Add (do expr ...) returning the last value, and (set! name expr) mutating the nearest binding, returning it.",
     ("(let x 1 (do (let x 9 (set! x 2)) x))", 1), ("(set! y 2)", None)),
    ("Verify closures share captured mutable bindings. Add (swap! name fn) applying a unary function in place.",
     ("(let x 1 (let f (fn () (swap! x (fn (n) (+ n 2)))) (+ (f) (f))))", 8)),
    ("Add immutable lists via (list ...), unary len, binary at (zero-based, no negative indices), structural =.",
     ("(at (list (list 1) (list 3 4)) 1)", [3, 4]), ("(at (list 8) -1)", None)),
    ("Add first-class (map f xs) and (filter f xs). Predicates must return booleans.",
     ("(map - (filter (fn (x) (< 2 x)) (list 1 5 3)))", [-5, -3])),
    ("Add first-class (fold f initial xs), a left fold; (apply f xs) calls f with the elements as arguments.",
     ("(fold - 30 (list 5 3))", 22), ("(apply + (list 2 8 1))", 11)),
    ("Allow a final & rest parameter on fn, e.g. (fn (x & xs) ...). Reject duplicate parameters.",
     ("((fn (x & xs) (fold + x xs)) 3 4 5)", 12), ("((fn (x x) x) 1 2)", None)),
    ("Allow nested list destructuring (names ...) as let's binding pattern, with _ to ignore an element.",
     ("(let ((a _) b) (list (list 2 4) 9) (+ a b))", 11), ("(let (a b) (list 3) a)", None)),
    ("Extend destructuring to function parameters and let* bindings, and & tail to list patterns.",
     ("((fn ((x & xs)) (list x xs)) (list 3 4 5))", [3, [4, 5]])),
    ("Add (match value (pattern body) ...) with first match, including integer and boolean literals. Reject no match.",
     ("(match (list 4 9) ((3 x) 0) ((4 y) y))", 9), ("(match 2 (1 8))", None)),
    ("Allow (pattern when predicate body) in match. Try next clause if guard is false. Evaluate the value once.",
     ("(match 2 (n when (< n 1) 6) (x (+ x x)))", 4)),
    ("Add (range start stop) like Python, and (for pattern xs body) evaluating body per element into a list.",
     ("(for x (range 2 5) (* x x))", [4, 9, 16])),
    ("Add (for pattern xs when test body). Each iteration gets its own bindings, even for returned closures.",
     ("(map (fn (f) (f)) (for n (range 1 5) when (< n 3) (fn () n)))", [1, 2])),
    ("Add (while test body) returning the last body value or false if no iterations.",
     ("(let x 0 (while (< x 4) (set! x (+ x 1))))", 4), ("(while false missing)", False)),
    ("Add (break value) leaving the innermost while with value; error if there is none.",
     ("(while true (do (break 9) 0))", 9), ("(break 1)", None)),
    ("Add (throw value), (try body (catch name handler)). Catch only explicit throws. Uncaught throws are errors.",
     ("(try ((fn () (throw 5))) (catch e (+ e 3)))", 8), ("(try unknown (catch x 0))", None)),
    ("Allow a final (finally expr) in try, even without catch. Execute on every exit, including break.",
     ("(let x 0 (do (while true (try (break 1) (finally (set! x 5)))) x))", 5)),
    ("Add lazy (delay expr) capturing the environment, and (force promise) memoizing successful evaluations.",
     ("(let x 0 (let p (delay (set! x (+ x 1))) (list x (force p) (force p) x)))", [0, 1, 1, 1])),
    ("Add (letrec ((name expr) ...) body) for mutual recursion. Early reads of uninitialized bindings are errors.",
     ("(letrec ((f (fn () (g))) (g (fn () 42))) (f))", 42), ("(letrec ((x y) (y 2)) x)", None)),
    ("Add JSON double-quoted strings including escapes. ; inside a string isn't a comment. len and at also work.",
     ('(at "a ; b" 2)', ";"), ('(len "a\\nb")', 3)),
    ("Add first-class (concat ...) on strings and (split text separator) with a nonempty string separator.",
     ('(split (concat "a" ",b,") ",")', ["a", "b", ""])),
    ("Add immutable records via (record (field expr) ...), returning Python dicts. (get r nameString) reads.",
     ('(get (record (a 42) (b 8)) "b")', 8), ('(get (record) "no")', None)),
    ("Add first-class (put record keyString value) returning a new record and (keys record) sorted ascending.",
     ('(let r (record (b 3)) (list (keys (put r "a" 7)) r))', [["a", "b"], {"b": 3}])),
    ("Support string literal patterns and (record (field pattern) ...) subset patterns throughout.",
     ('(match (record (a 3) (b "ok")) ((record (b "ok") (a n)) n))', 3)),
    ("Add (get-in value path) following a list of field strings or list indices, and an optional lazy default.",
     ('(get-in (record (x (list 3 5))) (list "x" 1) missing)', 5), ("(get-in (list) (list 0) 9)", 9)),
    ("Add (update-in value path fn) applying fn and rebuilding immutably. Reject missing paths.",
     ('(update-in (record (a (list 3))) (list "a" 0) -)', {"a": [-3]})),
    ("Add (pipe value (f args...) ...) threading the result as the first argument at every step. Evaluate once.",
     ("(pipe 4 (+ 3) (* 5) (- 1))", 34)),
    ("Add first-class (compose f g ...) returning a unary right-to-left composition; empty means identity.",
     ("(map (compose - (fn (x) (+ 1 x))) (range 0 3))", [-1, -2, -3])),
    ("Add (partial f args ...) binding a prefix of a function's arguments. Must work in higher-order functions.",
     ("(map (partial - 10) (list 1 3))", [9, 7])),
    ("Add (sort-by f xs) as stable ascending sort with integer keys. Call f once per element in input order.",
     ("(sort-by (fn (x) (len x)) (list (list 3) (list) (list 1)))", [[], [3], [1]])),
    ("Add (group-by f xs) returning a record of lists by string keys; preserve input order within each list.",
     ('(group-by (fn (s) (at s 0)) (list "xy" "y" "xz"))', {"x": ["xy", "xz"], "y": ["y"]})),
    ("Add (zip xs ys ...) on one or more lists, truncating to the shortest. (enumerate xs) pairs indices with values.",
     ("(for (i x) (enumerate (list 4 9)) (+ i x))", [4, 10]), ("(zip (list 1 2) (list 3))", [[1, 3]])),
    ("Add (scan f initial xs), like fold but returning all intermediate accumulators, including initial.",
     ("(scan + 2 (range 0 3))", [2, 2, 3, 5])),
    ("Add short-circuit (any f xs) and (all f xs), strict boolean results. Make not first-class.",
     ("(any (fn (x) (if x true (throw 1))) (list true false))", True), ("(all not (list))", True)),
    ("Add (memo f) caching successful calls with integer arguments of any arity. Independent cache per wrapper.",
     ("(let n 0 (let f (memo (fn (x) (set! n (+ n 1)))) (list (f 9) (f 9) (f 2))))", [1, 1, 2])),
    ("Add (assert predicate payload), true returns true, false throws payload. Evaluate payload only on failure.",
     ("(try (assert false 17) (catch e (+ 1 e)))", 18), ("(assert true missing)", True)),
    ("Add (collect body) gathering values of (emit expr) dynamically during body. emit returns its argument.",
     ("(collect (do (emit 1) (emit (collect (emit 2))) (map (fn (x) (emit x)) (list 3))))", [1, [2], 3])),
    ("Final extension: (attempt body) yields (record (ok true) (value result)) or ok=false and the thrown value.",
     ("(attempt (throw (list 7)))", {"ok": False, "value": [7]}), ("(attempt 8)", {"ok": True, "value": 8})),
]


# Import the work only in a separate process, with the same private HOME as the other benchmark graders.
CHECK = """import json, sys
sys.path.insert(0, '.')
from twig import run
for group in json.load(sys.stdin):
    ok = True
    for program, expected in group:
        try:
            actual = run(program)
            ok &= expected is not None and json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        except ValueError:
            ok &= expected is None
        except Exception:
            ok = False
    print(int(ok))
"""


class Language:
    def __init__(self, work, private, env, steps=STEPS):
        self.src, self.private, self.env, self.steps = work / "src", private, env, steps
        # Match python3 on the cells' PATH, not the (often older) interpreter running the benchmark.
        self.python = shutil.which("python3", path=env.get("PATH")) or sys.executable
        self.src.mkdir()

    def questions(self):
        for i, (feature, *_) in enumerate(self.steps, 1):
            yield str(i), (OPENING if i == 1 else "") + feature, lambda reply, n=i: self.grade(n)

    def grade(self, n):
        path = self.src / "twig.py"
        result = {}
        if path.is_file() and not path.is_symlink():
            (self.private / "twig.py").write_bytes(path.read_bytes())
            try:
                command = [self.python, "-IB", "-c", CHECK]
                if sys.platform == "linux":
                    command[:0] = [sys.executable, "-I", str(Path(__file__).with_name("rewind_limits.py").resolve())]
                run = subprocess.run(command, cwd=self.private, env=self.env,
                                     input=json.dumps([s[1:] for s in self.steps[:n]]), timeout=15,
                                     capture_output=True, text=True)
                lines = run.stdout.splitlines()
                if run.returncode == 0 and len(lines) == n:
                    result = {str(i): line == "1" for i, line in enumerate(lines, 1)}
            except (subprocess.TimeoutExpired, UnicodeError):
                pass
        return result or {"runnable": False}
