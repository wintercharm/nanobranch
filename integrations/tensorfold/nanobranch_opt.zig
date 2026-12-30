//! Optional `-Dnanobranch=true` loader for `nanobranch` in TensorFold,
//! mirroring `ashhart/TensorFold/zig/build/myelin_opt.zig`. Default: false.
const std = @import("std");

pub const Config = struct {
    enabled: bool,
    local_path: ?[]const u8,
    dep: ?*std.Build.Dependency,
    options_mod: *std.Build.Module,

    pub fn init(b: *std.Build) Config {
        const enabled = b.option(bool, "nanobranch", "Include optional zero-DRAM NanoBranch drafter (default: false)") orelse false;
        const local_path = b.option([]const u8, "nanobranch-path", "Local nanobranch checkout directory (used with -Dnanobranch=true)");
        const dep: ?*std.Build.Dependency = if (enabled and local_path == null)
            b.lazyDependency("nanobranch", .{})
        else
            null;
        const options = b.addOptions();
        options.addOption(bool, "enabled", enabled);
        return .{
            .enabled = enabled,
            .local_path = local_path,
            .dep = dep,
            .options_mod = options.createModule(),
        };
    }

    pub fn pkgPath(c: Config, b: *std.Build, sub: []const u8) std.Build.LazyPath {
        if (c.local_path) |dir| {
            const joined = std.fs.path.join(b.allocator, &.{ dir, sub }) catch @panic("OOM");
            return .{ .cwd_relative = joined };
        }
        return c.dep.?.path(sub);
    }

    pub fn attachToModule(c: Config, b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, root_mod: *std.Build.Module) void {
        root_mod.addImport("nanobranch_build_options", c.options_mod);
        if (!c.enabled) return;
        const nb_mod = b.createModule(.{
            .root_source_file = c.pkgPath(b, "zig/nanobranch.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        nb_mod.addIncludePath(c.pkgPath(b, "include"));
        nb_mod.addCSourceFile(.{
            .file = c.pkgPath(b, "csrc/nanobranch_core.c"),
            .flags = &.{ "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror" },
        });
        if (target.result.os.tag != .windows) {
            nb_mod.linkSystemLibrary("m", .{});
        }
        root_mod.addImport("nanobranch", nb_mod);
    }
};
