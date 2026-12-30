const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .ReleaseFast });

    const lib_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    lib_mod.addIncludePath(b.path("include"));
    lib_mod.addCSourceFile(.{
        .file = b.path("csrc/nanobranch_core.c"),
        .flags = &.{ "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror" },
    });
    if (target.result.os.tag != .windows) {
        lib_mod.linkSystemLibrary("m", .{});
    }

    const lib = b.addLibrary(.{
        .name = "nanobranch",
        .root_module = lib_mod,
        .linkage = .static,
    });
    lib.installHeader(b.path("include/nanobranch.h"), "nanobranch.h");
    b.installArtifact(lib);

    const nb_mod = b.addModule("nanobranch", .{
        .root_source_file = b.path("zig/nanobranch.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    nb_mod.addIncludePath(b.path("include"));
    nb_mod.linkLibrary(lib);

    const test_step = b.step("test", "Build and run NanoBranch C99 core tests");
    const c_test_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    c_test_mod.addIncludePath(b.path("include"));
    c_test_mod.addCSourceFile(.{
        .file = b.path("tests/test_core.c"),
        .flags = &.{ "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror" },
    });
    c_test_mod.linkLibrary(lib);
    const c_test = b.addExecutable(.{
        .name = "test_nanobranch_core",
        .root_module = c_test_mod,
    });
    const run_c_test = b.addRunArtifact(c_test);
    test_step.dependOn(&run_c_test.step);
}
