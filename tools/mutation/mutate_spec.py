"""Mutation runner driven by a JSON table: applies one mutant at a time, builds test_vulkan, runs a gtest filter, restores the file.

usage:  python tools/mutation/mutate_spec.py <gtest_filter> <spec.json>
spec:   [{"name": "...", "file": "<path relative to the repo root>", "old": "<text that occurs exactly once>", "new": "<mutated text>"}, ...]
Prints one line per mutant (KILLED / SURVIVED / BUILD FAILED / ANCHOR NOT FOUND) and a summary; rebuilds the unmutated state at the end.
Used for the clone / dilation / erosion / bit shift slice (specs in tools/mutation/specs/). Line endings of the edited files are kept (CRLF).
The sources are modified while it runs (restored afterwards): run one runner at a time and do not edit the mutated files meanwhile.
Build directory: build/vulkan (Debug); GVL_ROOT and VULKAN_SDK override the repository and SDK path.
Other builds (the CUDA backend, e.g. tests/smoke/test_logging.cpp): GVL_MUT_BUILD_CMD is the whole build command (run through the shell), GVL_MUT_EXE the
test executable that runs the gtest filter.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.environ.get("GVL_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXE = os.environ.get("GVL_MUT_EXE") or os.path.join(ROOT, "build", "vulkan", "tests", "vulkan", "Debug", "test_vulkan.exe")
env = dict(os.environ, VULKAN_SDK=os.environ.get("VULKAN_SDK", r"C:\VulkanSDK\1.4.363.0"))
os.chdir(ROOT)


def apply(path, old, new):
    data = open(path, "rb").read().decode("utf-8")
    crlf = "\r\n" in data
    text = data.replace("\r\n", "\n")
    if text.count(old) != 1:
        raise LookupError(f"anchor found {text.count(old)} times, expected 1")
    text = text.replace(old, new)
    open(path, "wb").write((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def build():
    if os.environ.get("GVL_MUT_BUILD_CMD"):
        return subprocess.run(os.environ["GVL_MUT_BUILD_CMD"], shell=True, capture_output=True, text=True, env=env)
    return subprocess.run(["cmake", "--build", "build/vulkan", "--config", "Debug", "--parallel", "--target", "test_vulkan"],
                          capture_output=True, text=True, env=env)


flt, spec_path = sys.argv[1], sys.argv[2]
results = []
for m in json.load(open(spec_path)):
    path = m["file"]
    backup = path + ".mutbak"
    shutil.copyfile(path, backup)
    try:
        try:
            apply(path, m["old"], m["new"])
        except LookupError as e:
            results.append((m["name"], "ANCHOR NOT FOUND", str(e)))
            print(results[-1], flush=True)
            continue
        built = build()
        if built.returncode != 0:
            results.append((m["name"], "BUILD FAILED", built.stdout[-400:]))
        else:
            run = subprocess.run([EXE, "--gtest_filter=" + flt], capture_output=True, text=True, env=env)
            failed = [l for l in run.stdout.splitlines() if l.startswith("[  FAILED  ]") and " ms)" in l]
            results.append((m["name"], "KILLED" if run.returncode != 0 else "SURVIVED", "; ".join(x[13:70] for x in failed[:4])))
        print(results[-1], flush=True)
    finally:
        shutil.copyfile(backup, path)
        os.remove(backup)
for r in results:
    print(r[0], "->", r[1], "|", r[2])
build()
print("restored and rebuilt")
