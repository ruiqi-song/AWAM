#!/usr/bin/env python3
"""Apply the idempotent SAPIEN/mplib compatibility edits used by AWAM."""

from pathlib import Path
import importlib.util


def main() -> None:
    # SAPIEN 3.0.0b1 assumes both system GLVND directories exist. Minimal server
    # images often omit them, in which case SAPIEN should fall back to its bundled
    # ICD instead of failing during import.
    sapien_spec = importlib.util.find_spec("sapien")
    if sapien_spec is None or not sapien_spec.submodule_search_locations:
        raise RuntimeError("SAPIEN is not installed")
    vulkan_tricks = Path(next(iter(sapien_spec.submodule_search_locations))) / "_vulkan_tricks.py"
    vulkan_text = vulkan_tricks.read_text(encoding="utf-8")
    vulkan_text = vulkan_text.replace(
        'if any(("nvidia" in f) for f in os.listdir(d)):',
        'if os.path.isdir(d) and any(("nvidia" in f) for f in os.listdir(d)):',
    )
    vulkan_tricks.write_text(vulkan_text, encoding="utf-8")

    import mplib
    import sapien


    sapien_loader = Path(sapien.__file__).resolve().parent / "wrapper" / "urdf_loader.py"
    sapien_text = sapien_loader.read_text(encoding="utf-8")
    sapien_text = sapien_text.replace(
        'open(urdf_file, "r")', 'open(urdf_file, "r", encoding="utf-8")'
    )
    sapien_text = sapien_text.replace('urdf_file[:-4] + "srdf"', 'urdf_file[:-4] + ".srdf"')
    sapien_text = sapien_text.replace(
        'open(srdf_file, "r")', 'open(srdf_file, "r", encoding="utf-8")'
    )
    sapien_loader.write_text(sapien_text, encoding="utf-8")

    mplib_planner = Path(mplib.__file__).resolve().parent / "planner.py"
    mplib_text = mplib_planner.read_text(encoding="utf-8")
    mplib_text = mplib_text.replace(
        "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:",
        "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:",
    )
    mplib_planner.write_text(mplib_text, encoding="utf-8")

    print(f"patched: {sapien_loader}")
    print(f"patched: {mplib_planner}")


if __name__ == "__main__":
    main()
