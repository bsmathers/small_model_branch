#!/usr/bin/env python3
"""Build a native counterexample against the current engine source. Requires Zig 0.16.

Nonzero exit means hidden sleep duration leaked through the branch API. This is a
separate engine regression, not part of the Python solver tests. No repo/build
files are edited; the fixture builds in a temporary directory.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from common import REPO


def main(fixture=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tables", default=REPO/"selfplay/data/tables")
    parser.add_argument("--teams-a", default=REPO/"selfplay/teams/superpool/gen1ou")
    parser.add_argument("--teams-b", default=REPO/"selfplay/data/teams/hl_05_26/gen1ou")
    args = parser.parse_args()
    zig = shutil.which("zig")
    if zig is None:
        parser.error("Zig 0.16 is required for this native regression test")
    with tempfile.TemporaryDirectory(prefix="metamon-engine-check-") as directory:
        tmp = Path(directory)
        (tmp/"engine").symlink_to((REPO/"selfplay/zig/engine").resolve(), target_is_directory=True)
        shutil.copy2(REPO/"selfplay/zig/build.zig.zon", tmp/"build.zig.zon")
        source = Path(fixture) if fixture else Path(__file__).with_suffix(".zig")
        shutil.copy2(source, tmp/"check.zig")
        shutil.copy2(source.parent/"engine_test_support.zig", tmp/"engine_test_support.zig")
        env_path = json.dumps(str(REPO/"selfplay/zig/src/env.zig"))
        harness_path = json.dumps(str(REPO/"duel/harness/src/rl_exports.zig"))
        (tmp/"build.zig").write_text(f'''const std = @import("std");
pub fn build(b: *std.Build) void {{
    const target = b.standardTargetOptions(.{{}});
    const optimize = b.standardOptimizeOption(.{{}});
    const engine = b.dependency("pkmn", .{{ .target = target, .optimize = optimize, .showdown = true, .log = true, .chance = false, .calc = false }});
    const flags = b.addOptions();
    flags.addOption(bool, "have_blas", false);
    flags.addOption(bool, "openblas", false);
    const harness = b.createModule(.{{ .root_source_file = .{{ .cwd_relative = {harness_path} }}, .target = target, .optimize = optimize }});
    harness.addImport("pkmn", engine.module("pkmn"));
    harness.addOptions("build_options", flags);
    const env = b.createModule(.{{ .root_source_file = .{{ .cwd_relative = {env_path} }}, .target = target, .optimize = optimize, .link_libc = true }});
    env.addImport("pkmn", engine.module("pkmn"));
    env.addImport("harness", harness);
    const check = b.createModule(.{{ .root_source_file = b.path("check.zig"), .target = target, .optimize = optimize, .link_libc = true }});
    check.addImport("pkmn", engine.module("pkmn"));
    check.addImport("env", env);
    check.addImport("harness", harness);
    b.installArtifact(b.addExecutable(.{{ .name = "engine-contracts", .root_module = check }}));
}}
''')
        result = subprocess.run([zig, "build", "-Doptimize=ReleaseFast", "--global-cache-dir", str(tmp/"global-cache")], cwd=tmp)
        if result.returncode == 0:
            result = subprocess.run([str(tmp/"zig-out/bin/engine-contracts"), str(args.tables), str(args.teams_a), str(args.teams_b)])
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
