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
    /// `price` is fixed-point 0..65536 (matching TensorFold `odds.one`), converted to [0, 1].
    pub fn propose(self: *Drafter, tail: []const u32, most: usize, price_f32: f32) []const u32 {
        return self.inner.propose(tail, most, price_f32);
    }

    /// Emit 2-branch draft tree nodes (using BP-DAG piped junctions) for `spec_tree_universal`.
    pub fn proposeTree(self: *Drafter, tail: []const u32, max_nodes: usize, min_conf: f32) []const nb.TreeNode {
        return self.inner.proposeTree(tail, max_nodes, min_conf);
    }
};
