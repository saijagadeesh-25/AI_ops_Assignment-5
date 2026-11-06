"""
mutation_check.py -- checks that test_eta_app.py actually fails when the app is broken (A2).
Copies partA to a temp folder, breaks one thing at a time in eta_app.py, runs the tests.
Run from the project root:  python partA/mutation_check.py   (writes partA/mutation_results.txt)
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUTATIONS = [
    ("cross-field rule removed", "if self.distance_km > 150 and self.n_stops > 20:", "if False:"),
    ("client X-Request-ID ignored", 'rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())',
     "rid = str(uuid.uuid4())"),
    ("/metrics requests counted", 'if path != "/metrics":', "if True:"),
    ("batch limit raised to 600", "max_length=500", "max_length=600"),
    ("predictions returned sorted", "round(float(p), 1) for p in preds", "round(float(p), 1) for p in sorted(preds)"),
    ("hour range allows 24", "hour: int = Field(ge=0, le=23)", "hour: int = Field(ge=0, le=24)"),
    ("500 leaks the exception text", '"error": "internal_error", "request_id": rid})\n    return {',
     '"error": "internal_error", "request_id": rid, "detail": str(sys.exc_info()[1])})\n    return {'),
]


def main():
    src = open(os.path.join(ROOT, "partA", "eta_app.py")).read()
    lines = []
    for name, old, new in MUTATIONS:
        assert old in src, f"mutation target not found: {name}"
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(ROOT, "partA"), os.path.join(tmp, "partA"),
                            ignore=shutil.ignore_patterns("__pycache__", "*.json", "*.txt"))
            shutil.copytree(os.path.join(ROOT, "data"), os.path.join(tmp, "data"))
            mutated = src.replace(old, new)
            if "sys.exc_info" in new:
                mutated = "import sys\n" + mutated
            open(os.path.join(tmp, "partA", "eta_app.py"), "w").write(mutated)
            r = subprocess.run([sys.executable, "-m", "pytest", "partA", "-q", "-p", "no:cacheprovider"],
                               cwd=tmp, capture_output=True, text=True)
            summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:]
            caught = r.returncode != 0
            lines.append(f"{'CAUGHT ' if caught else 'MISSED '} {name:<32} -> {summary}")
            print(lines[-1], flush=True)
    lines.append(f"\n{sum(l.startswith('CAUGHT') for l in lines)}/{len(MUTATIONS)} broken versions were caught by the tests")
    print(lines[-1])
    open(os.path.join(ROOT, "partA", "mutation_results.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
