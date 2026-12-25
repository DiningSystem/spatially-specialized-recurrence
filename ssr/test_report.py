"""Run pytest and write a portable test report without host identifiers."""
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import torch
import torchvision


def main():
    out = Path("docs")
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "results.xml"
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        status = subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", f"--junitxml={xml}"],
                                env=env).returncode
        if not xml.exists():
            raise SystemExit(status or 1)
        tree = ET.parse(xml)
        for suite in tree.iter("testsuite"):
            suite.attrib.pop("hostname", None)
        lines = ["# Test report", "", f"Python {platform.python_version()}, PyTorch {torch.__version__}, "
                 f"torchvision {torchvision.__version__}.", "",
                 "Generated with `python -m ssr.test_report`.", "",
                 "| Test | Result |", "|---|---|"]
        for case in tree.iter("testcase"):
            name = case.get("classname", "") + "::" + case.get("name", "")
            problem = next((case.find(tag) for tag in ("failure", "error", "skipped")
                            if case.find(tag) is not None), None)
            result = "passed" if problem is None else problem.tag
            if problem is not None:
                result += " — " + problem.get("message", "").replace("|", "/")
                problem.text = ""
            lines.append(f"| `{name}` | {result} |")
        tree.write(out / "test-results.xml", encoding="utf-8", xml_declaration=True)
        (out / "test-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    raise SystemExit(status)


if __name__ == "__main__":
    main()
