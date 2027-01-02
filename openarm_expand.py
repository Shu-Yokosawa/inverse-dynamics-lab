"""Optional offline Xacro regeneration from the two pinned Git objects."""

import argparse
import io
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import openarm_model as model


def expand(repo, variant):
    import xacro
    import xacro.substitution_args

    if version("xacro") != "2.1.1" or version("PyYAML") != "6.0.3":
        raise ValueError("expected xacro 2.1.1 and PyYAML 6.0.3")
    revision = model.REVISIONS[variant]
    archive = subprocess.check_output(
        ["git", "-C", str(repo), "archive", revision, "urdf", "config", "LICENSE.txt"])
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(tmp, filter="data")
        root = Path(tmp)

        def find(package):
            if package != "openarm_description":
                raise ValueError(f"unexpected package {package}")
            return str(root)

        args = dict(bimanual="true", hand="true", ee_type="openarm_hand", ros2_control="false")
        if variant == "corrected":
            args["sim_gazebo"] = "false"
        with patch.object(xacro.substitution_args, "_eval_find", find):
            doc = xacro.process_file(str(root / "urdf/robot/v10.urdf.xacro"), mappings=args)
        # Discard Xacro's location-dependent banner and normalize XML whitespace.
        tree = ET.fromstring(doc.toxml())
        ET.indent(tree)
        notice = ("<!-- Copyright 2025-2026 Enactic, Inc. Apache-2.0.\n"
                  f"     Expanded and reformatted for Inverse Dynamics Lab from {revision}. -->\n")
        result = notice.encode() + ET.tostring(tree) + b"\n"
        if tmp.encode() in result:
            raise ValueError("nonportable file path in expansion")
        return result, (root / "LICENSE.txt").read_bytes()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="openarm_description clone with both revisions")
    args = parser.parse_args()
    for key in model.REVISIONS:
        data, license_text = expand(args.repository, key)
        if data != model.source(key) or license_text != (model.MODEL / "LICENSE.txt").read_bytes():
            raise SystemExit(f"{key}: expansion or license mismatch")
        print(f"{key}: matched")
