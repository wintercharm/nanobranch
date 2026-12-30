//! Idiomatic Zig wrapper over `libnanobranch` (C99 core), matching TensorFold's
//! `suffix_drafter.Drafter` lifecycle and adding 2-branch `proposeTree()` support
//! for `spec_tree_universal.Drafting`.
const std = @import("std");

pub const c = struct {
    pub const NB_MAX_DRAFT: usize = 16;

    pub const nb_bpdag_t = opaque {};
    pub const nb_ctx_t = opaque {};

    pub const nb_tree_node_t = extern struct {
        token_id: i32,
        parent_idx: i32,
        conf: f32,
        tier: u8,
        _pad: [3]u8,
    };

    pub const nb_vocab_lookup_fn = *const fn (
        token_id: i32,
        out_bytes: *[*]const u8,
        out_len: *usize,
        user_data: ?*anyopaque,
    ) callconv(.c) c_int;

    pub extern "c" fn nb_bpdag_open_mmap(path: [*:0]const u8) ?*nb_bpdag_t;
    pub extern "c" fn nb_bpdag_create_mem(buf: [*]const u8, size: usize) ?*nb_bpdag_t;
    pub extern "c" fn nb_bpdag_destroy(bd: ?*nb_bpdag_t) void;
    pub extern "c" fn nb_bpdag_info(bd: *const nb_bpdag_t, out_info6: *[6]i32) void;
    pub extern "c" fn nb_bpdag_verify_vocab(
        bd: *const nb_bpdag_t,
        lookup_fn: nb_vocab_lookup_fn,
        user_data: ?*anyopaque,
    ) c_int;

    pub extern "c" fn nb_ctx_create(max_context: i32) ?*nb_ctx_t;
    pub extern "c" fn nb_ctx_destroy(ctx: ?*nb_ctx_t) void;
    pub extern "c" fn nb_ctx_reset_lane(ctx: *nb_ctx_t, keep_tage: c_int) void;
    pub extern "c" fn nb_ctx_set_bpdag(ctx: *nb_ctx_t, bd: ?*const nb_bpdag_t, forced_expert: i32) void;
    pub extern "c" fn nb_ctx_ingest_prompt(ctx: *nb_ctx_t, tokens: [*]const i32, n_tokens: i32, warm_tage: c_int) void;
    pub extern "c" fn nb_ctx_append_tokens(ctx: *nb_ctx_t, tokens: [*]const i32, n_tokens: i32, update_tage: c_int) void;
    pub extern "c" fn nb_ctx_has_momentum(ctx: *const nb_ctx_t, min_conf: f32) c_int;
    pub extern "c" fn nb_ctx_predict(
        ctx: *nb_ctx_t,
        extra_tok: i32,
        max_w: c_int,
        out_tokens: [*]i32,
        out_confs: [*]f32,
        out_tiers: [*]i32,
    ) c_int;
    pub extern "c" fn nb_ctx_predict_tree(
        ctx: *nb_ctx_t,
        extra_tok: i32,
        max_nodes: c_int,
        min_conf: f32,
        out_nodes: [*]nb_tree_node_t,
    ) c_int;
};

comptime {
    std.debug.assert(@sizeOf(c.nb_tree_node_t) == 16);
}

pub const max_draft: usize = c.NB_MAX_DRAFT;

pub const TreeNode = struct {
    token_id: u32,
    parent_idx: i32,
    conf: f32,
    tier: u8,
};

pub const Limits = struct {
    tokens: usize = 65536,
    drafts: usize = 8,
    min_conf: f32 = 0.60,
    forced_expert: i32 = -1,
};

pub const VocabLookup = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, token_id: i32) ?[]const u8,
};

pub const Pack = struct {
    raw: *c.nb_bpdag_t,

    pub fn openMmap(path_z: [:0]const u8) error{OpenFailed}!Pack {
        const ptr = c.nb_bpdag_open_mmap(path_z.ptr) orelse return error.OpenFailed;
        return .{ .raw = ptr };
    }

    pub fn createMem(bytes: []const u8) error{OpenFailed}!Pack {
        const ptr = c.nb_bpdag_create_mem(bytes.ptr, bytes.len) orelse return error.OpenFailed;
        return .{ .raw = ptr };
    }

    pub fn deinit(self: *Pack) void {
        c.nb_bpdag_destroy(self.raw);
        self.* = undefined;
    }

    pub fn info(self: Pack) [6]i32 {
        var out: [6]i32 = .{ 0, 0, 0, 0, 0, 0 };
        c.nb_bpdag_info(self.raw, &out);
        return out;
    }

    pub fn verifyVocab(self: Pack, lookup: VocabLookup) bool {
        const Tr = struct {
            fn call(tid: i32, out_bytes: *[*]const u8, out_len: *usize, user: ?*anyopaque) callconv(.c) c_int {
                const l: *const VocabLookup = @ptrCast(@alignCast(user orelse return -1));
                const slice = l.func(l.ctx, tid) orelse return -1;
                out_bytes.* = slice.ptr;
                out_len.* = slice.len;
                return 0;
            }
        };
        return c.nb_bpdag_verify_vocab(self.raw, Tr.call, @constCast(&lookup)) == 1;
    }
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    ctx: *c.nb_ctx_t,
    out: []u32,
    confs: []f32,
    tiers: []i32,
    tree_buf: []c.nb_tree_node_t,
    tree_out: []TreeNode,
    min_conf: f32,

    pub fn init(gpa: std.mem.Allocator, pack: ?Pack, limits: Limits) !Drafter {
        if (limits.drafts == 0) return error.InvalidCapacity;
        const max_ctx: i32 = @intCast(@max(@as(usize, 4096), limits.tokens));
        const ctx = c.nb_ctx_create(max_ctx) orelse return error.OutOfMemory;
        errdefer c.nb_ctx_destroy(ctx);
        if (pack) |p| {
            c.nb_ctx_set_bpdag(ctx, p.raw, limits.forced_expert);
        }
        const cap = @min(limits.drafts, max_draft);
        return .{
            .gpa = gpa,
            .ctx = ctx,
            .out = try gpa.alloc(u32, cap),
            .confs = try gpa.alloc(f32, cap),
            .tiers = try gpa.alloc(i32, cap),
            .tree_buf = try gpa.alloc(c.nb_tree_node_t, limits.drafts * 2),
            .tree_out = try gpa.alloc(TreeNode, limits.drafts * 2),
            .min_conf = limits.min_conf,
        };
    }

    pub fn deinit(self: *Drafter) void {
        self.gpa.free(self.tree_out);
        self.gpa.free(self.tree_buf);
        self.gpa.free(self.tiers);
        self.gpa.free(self.confs);
        self.gpa.free(self.out);
        c.nb_ctx_destroy(self.ctx);
        self.* = undefined;
    }

    pub fn resetLane(self: *Drafter, keep_tage: bool) void {
        c.nb_ctx_reset_lane(self.ctx, if (keep_tage) 1 else 0);
    }

    /// Seed workspace / prompt tokens (mirrors `suffix_drafter.Drafter.feed`).
    pub fn feed(self: *Drafter, tokens: []const u32) void {
        if (tokens.len == 0) return;
        c.nb_ctx_ingest_prompt(self.ctx, @ptrCast(tokens.ptr), @intCast(tokens.len), 1);
    }

    /// Append target-committed reply tokens (mirrors `suffix_drafter.Drafter.commit`).
    pub fn commit(self: *Drafter, tokens: []const u32) void {
        if (tokens.len == 0) return;
        c.nb_ctx_append_tokens(self.ctx, @ptrCast(tokens.ptr), @intCast(tokens.len), 1);
    }

    pub fn hasMomentum(self: *const Drafter, min_conf: f32) bool {
        return c.nb_ctx_has_momentum(self.ctx, min_conf) != 0;
    }

    /// Propose up to `most` linear draft tokens whose step confidences meet `price`.
    pub fn propose(self: *Drafter, tail: []const u32, most: usize, price: f32) []const u32 {
        const extra: i32 = if (tail.len > 0) @intCast(tail[tail.len - 1]) else -1;
        const cap: i32 = @intCast(@min(most, self.out.len));
        const n = c.nb_ctx_predict(
            self.ctx,
            extra,
            cap,
            @ptrCast(self.out.ptr),
            self.confs.ptr,
            self.tiers.ptr,
        );
        var keep: usize = 0;
        const limit: usize = if (n > 0) @intCast(n) else 0;
        const floor = @max(self.min_conf, price);
        while (keep < limit) : (keep += 1) {
            if (self.confs[keep] < floor) break;
        }
        return self.out[0..keep];
    }

    /// Propose a 2-branch draft tree using BP-DAG piped junctions for `spec_tree_universal`.
    pub fn proposeTree(self: *Drafter, tail: []const u32, max_nodes: usize, min_conf: f32) []const TreeNode {
        const extra: i32 = if (tail.len > 0) @intCast(tail[tail.len - 1]) else -1;
        const cap: i32 = @intCast(@min(max_nodes, self.tree_buf.len));
        const n = c.nb_ctx_predict_tree(self.ctx, extra, cap, min_conf, self.tree_buf.ptr);
        const count: usize = if (n > 0) @intCast(n) else 0;
        for (0..count) |i| {
            self.tree_out[i] = .{
                .token_id = @intCast(self.tree_buf[i].token_id),
                .parent_idx = self.tree_buf[i].parent_idx,
                .conf = self.tree_buf[i].conf,
                .tier = self.tree_buf[i].tier,
            };
        }
        return self.tree_out[0..count];
    }
};

test "Drafter lifecycle, BTB repeat hit, momentum, proposeTree, resetLane" {
    const gpa = std.testing.allocator;
    var d = try Drafter.init(gpa, null, .{
        .tokens = 4096,
        .drafts = 8,
        .min_conf = 0.50,
    });
    defer d.deinit();

    const prompt = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40 };
    d.feed(&prompt);

    const out = d.propose(&.{}, 4, 0.50);
    try std.testing.expect(out.len >= 2);
    try std.testing.expectEqual(@as(u32, 50), out[0]);
    try std.testing.expectEqual(@as(u32, 60), out[1]);
    try std.testing.expect(d.hasMomentum(0.50));

    const extra = [_]u32{50};
    d.commit(&extra);

    const tree = d.proposeTree(&.{}, 8, 0.40);
    try std.testing.expect(tree.len >= 1);
    try std.testing.expectEqual(@as(i32, -1), tree[0].parent_idx);

    d.resetLane(false);
    try std.testing.expect(!d.hasMomentum(0.90));
}

test "Pack openMmap, info, and verifyVocab mismatch on cached pack" {
    const home_ptr = std.c.getenv("HOME") orelse return error.SkipZigTest;
    const home = std.mem.span(home_ptr);
    var path_buf: [1024]u8 = undefined;
    const slice = std.fmt.bufPrint(
        path_buf[0 .. path_buf.len - 1],
        "{s}/.cache/nanobranch/packs/nanobranch-qwen38-qwen4.nbdag",
        .{home},
    ) catch return error.SkipZigTest;
    path_buf[slice.len] = 0;
    const path_z: [:0]const u8 = path_buf[0..slice.len :0];

    var pack = Pack.openMmap(path_z) catch return error.SkipZigTest;
    defer pack.deinit();

    const info = pack.info();
    try std.testing.expect(info[0] == 248320); // vocab_size
    try std.testing.expect(info[2] > 0); // num_nodes
    try std.testing.expect(info[3] > 0); // num_edges

    const Dummy = struct {
        fn lookup(_: ?*anyopaque, _: i32) ?[]const u8 {
            return "__WRONG_VOCAB__";
        }
    };
    try std.testing.expect(!pack.verifyVocab(.{ .ctx = null, .func = Dummy.lookup }));

    var d = try Drafter.init(std.testing.allocator, pack, .{
        .tokens = 4096,
        .drafts = 8,
        .min_conf = 0.55,
    });
    defer d.deinit();
    const seed = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40 };
    d.feed(&seed);
    const out = d.propose(&.{}, 4, 0.50);
    try std.testing.expect(out.len >= 1);
}
