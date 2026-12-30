//! TensorFold drafter adapter matching `zig/src/core/suffix_drafter/drafter.zig`
//! (`feed` / `commit` / `propose`) and feeding `spec_tree_universal` 2-branch trees.
const std = @import("std");
const nb = @import("nanobranch");

pub const Limits = struct {
    tokens: usize = 65536,
    drafts: usize = 10,
    min_conf: f32 = 0.58,
    forced_expert: i32 = -1,
};

pub const Drafter = struct {
    pack: ?nb.Pack,
    inner: nb.Drafter,

    pub fn init(gpa: std.mem.Allocator, pack_path_z: ?[:0]const u8, limits: Limits) !Drafter {
        var pack: ?nb.Pack = null;
        if (pack_path_z) |p| {
            pack = try nb.Pack.openMmap(p);
        }
        errdefer if (pack) |*pk| pk.deinit();
        const inner = try nb.Drafter.init(gpa, pack, .{
            .tokens = limits.tokens,
            .drafts = limits.drafts,
            .min_conf = limits.min_conf,
            .forced_expert = limits.forced_expert,
        });
        return .{ .pack = pack, .inner = inner };
    }

    pub fn deinit(self: *Drafter) void {
        self.inner.deinit();
        if (self.pack) |*pk| pk.deinit();
        self.* = undefined;
    }

    pub fn verifyVocab(self: Drafter, lookup: nb.VocabLookup) bool {
        if (self.pack) |pk| return pk.verifyVocab(lookup);
        return true;
    }

    pub fn feed(self: *Drafter, tokens: []const u32) void {
        self.inner.feed(tokens);
    }

    pub fn commit(self: *Drafter, tokens: []const u32) void {
        self.inner.commit(tokens);
    }

    /// Compatible with `suffix_drafter.Drafter.propose(tail, most, price)`.
    /// `price_f32` is a normalized minimum step confidence in [0, 1]
    /// (convert TensorFold `odds.one` fixed-point 0..65536 values via `@as(f32, @floatFromInt(p)) / 65536.0`).
    pub fn propose(self: *Drafter, tail: []const u32, most: usize, price_f32: f32) []const u32 {
        return self.inner.propose(tail, most, price_f32);
    }

    /// Emit 2-branch draft tree nodes (using BP-DAG piped junctions) for `spec_tree_universal`.
    pub fn proposeTree(self: *Drafter, tail: []const u32, max_nodes: usize, min_conf: f32) []const nb.TreeNode {
        return self.inner.proposeTree(tail, max_nodes, min_conf);
    }
};

test "TensorFold Drafter adapter lifecycle, feed, commit, propose, proposeTree" {
    const gpa = std.testing.allocator;
    var d = try Drafter.init(gpa, null, .{
        .tokens = 4096,
        .drafts = 8,
        .min_conf = 0.50,
    });
    defer d.deinit();

    const Dummy = struct {
        fn lookup(_: ?*anyopaque, _: i32) ?[]const u8 {
            return "tok";
        }
    };
    try std.testing.expect(d.verifyVocab(.{ .ctx = null, .func = Dummy.lookup }));

    const prompt = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40 };
    d.feed(&prompt);

    const out = d.propose(&.{}, 4, 0.50);
    try std.testing.expect(out.len >= 2);
    try std.testing.expectEqual(@as(u32, 50), out[0]);
    try std.testing.expectEqual(@as(u32, 60), out[1]);

    d.commit(&[_]u32{50});
    const tree = d.proposeTree(&.{}, 8, 0.40);
    try std.testing.expect(tree.len >= 1);
    try std.testing.expectEqual(@as(i32, -1), tree[0].parent_idx);
}
