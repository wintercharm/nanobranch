//! Idiomatic Zig wrapper over `libnanobranch` (C99 core), matching TensorFold's
//! `suffix_drafter.Drafter` lifecycle and adding 2-branch `proposeTree()` support
//! for `spec_tree_universal.Drafting`.
const std = @import("std");

pub const c = @cImport({
    @cInclude("nanobranch.h");
});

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
        var out: [6]i32 = .{0} ** 6;
        c.nb_bpdag_info(self.raw, &out);
        return out;
    }

    pub fn verifyVocab(self: Pack, lookup: VocabLookup) bool {
        const Tr = struct {
            fn call(tid: i32, out_bytes: [*c][*c]const u8, out_len: [*c]usize, user: ?*anyopaque) callconv(.c) c_int {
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
