const std = @import("std");
const config_mod = @import("config.zig");
const ServerConfig = config_mod.ServerConfig;

const log = std.log.scoped(.llm_engine);

const llama = @cImport({
    @cInclude("llama.h");
});

pub const Role = enum {
    System,
    User,
    Assistant,
};

pub const Message = struct {
    role: Role,
    content: []const u8,
};

pub const GenerationParameters = struct {
    max_new_tokens: i32 = 512,
    temperature: f32 = 0.7,
    top_p: f32 = 0.9,
};

pub const ChatResponse = struct {
    content: []const u8,
    prompt_tokens: i32,
    completion_tokens: i32,
};

pub const LLMEngine = struct {
    model: *llama.llama_model,
    context: *llama.llama_context,
    vocabulary: *llama.llama_vocab,
    sampler: *llama.llama_sampler,
    batch: llama.llama_batch,
    eos_token: i32,
    config: ServerConfig,

    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, config: ServerConfig) !LLMEngine {
        llama.llama_backend_init();
        errdefer llama.llama_backend_free();

        var model_params = llama.llama_model_default_params();
        model_params.n_gpu_layers = config.n_gpu_layers;
        model_params.use_mmap = true;

        const model_path_z = try allocator.alloc(u8, config.model_path.len);
        defer allocator.free(model_path_z);
        @memcpy(model_path_z, config.model_path);

        const model = llama.llama_model_load_from_file(model_path_z.ptr, model_params) orelse return error.ModelLoadFailed;

        var ctx_params = llama.llama_context_default_params();
        ctx_params.n_ctx = @intCast(config.n_ctx);
        ctx_params.n_threads = @intCast(config.n_threads);
        ctx_params.no_perf = config.verbose;

        const context = llama.llama_init_from_model(model, ctx_params) orelse {
            llama.llama_model_free(model);
            return error.ContextInitFailed;
        };

        const vocab = llama.llama_model_get_vocab(model) orelse {
            llama.llama_free(context);
            llama.llama_model_free(model);
            return error.ModelVocabularyUnknown;
        };

        const eos_token = llama.llama_vocab_eos(vocab);
        const vocab_type = llama.llama_vocab_type(vocab);

        if (config.verbose) {
            log.info("{{init}} EOS token ID: {d}", .{eos_token});
            log.info("{{init}} Model vocab type: {d}", .{vocab_type});
        }

        var sparams = llama.llama_sampler_chain_default_params();
        sparams.no_perf = config.verbose;

        const smpl = llama.llama_sampler_chain_init(sparams);
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_top_p(config.top_p, 1));
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_temp(config.temperature));
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_dist(llama.LLAMA_DEFAULT_SEED));

        const batch = llama.llama_batch_init(config.n_ctx, 0, 1);

        log.debug("{{init}} Model loaded successfully", .{});
        log.debug("{{init}} Context size: {} tokens", .{llama.llama_n_ctx(context)});
        log.debug("{{init}} GPU layers: {}\n", .{config.n_gpu_layers});

        return .{
            .model = model,
            .context = context,
            .vocabulary = @constCast(vocab),
            .batch = batch,
            .sampler = smpl,
            .eos_token = eos_token,
            .config = config,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *LLMEngine) void {
        llama.llama_batch_free(self.batch);
        llama.llama_sampler_free(self.sampler);
        llama.llama_free(self.context);
        llama.llama_model_free(self.model);
        llama.llama_backend_free();
    }

    fn format_prompt(self: *const LLMEngine, messages: []const Message) ![]u8 {
        var buf = std.ArrayList(u8).empty;
        errdefer buf.deinit(self.allocator);

        for (messages) |msg| {
            const role_str = switch (msg.role) {
                .System => "system",
                .User => "user",
                .Assistant => "assistant",
            };
            try buf.print(self.allocator, "<|im_start|>{s}\n{s}<|im_end|>\n", .{ role_str, msg.content });
        }

        try buf.appendSlice(self.allocator, "<|im_start|>assistant\n");

        return try buf.toOwnedSlice(self.allocator);
    }

    fn tokenize(self: *const LLMEngine, text: []const u8, add_bos: bool) ![]llama.llama_token {
        const n_max_tokens = @as(i32, @intCast(text.len)) + @as(i32, if (add_bos) 1 else 0);
        var tokens = try self.allocator.alloc(llama.llama_token, @intCast(n_max_tokens));
        errdefer self.allocator.free(tokens);

        const n_tokens = llama.llama_tokenize(
            self.vocabulary,
            text.ptr,
            @intCast(text.len),
            tokens.ptr,
            @intCast(tokens.len),
            add_bos,
            true,
        );

        if (n_tokens < 0) {
            const needed: usize = @intCast(-n_tokens);
            tokens = try self.allocator.realloc(tokens, needed);

            const n_tokens_retry = llama.llama_tokenize(
                self.vocabulary,
                text.ptr,
                @intCast(text.len),
                tokens.ptr,
                @intCast(tokens.len),
                add_bos,
                true,
            );

            if (n_tokens_retry < 0) return error.TokenisationFailed;

            tokens = self.allocator.realloc(tokens, @intCast(n_tokens_retry)) catch tokens;
        }

        if (n_tokens == 0) {
            log.warn("{{tokenize}} WARNING: tokenization produced 0 tokens for text: {s}\n", .{text});
            return error.EmptyTokenization;
        }

        tokens = self.allocator.realloc(tokens, @intCast(n_tokens)) catch tokens;
        return tokens[0..@intCast(n_tokens)];
    }

    fn token_to_string(self: *const LLMEngine, token: llama.llama_token) ![]u8 {
        var buf: [256]u8 = undefined;

        var len = llama.llama_token_to_piece(
            self.vocabulary,
            token,
            &buf,
            buf.len,
            0,
            true,
        );

        if (len < 0) {
            const needed: usize = @intCast(-len);
            const big_buf = try self.allocator.alloc(u8, needed);
            defer self.allocator.free(big_buf);

            len = llama.llama_token_to_piece(
                self.vocabulary,
                token,
                &buf,
                buf.len,
                0,
                true,
            );

            if (len < 0) return error.TokenDecodeFailed;

            const out = try self.allocator.alloc(u8, @intCast(len));
            @memcpy(out, big_buf[0..@intCast(len)]);
            return out;
        }

        const out = try self.allocator.alloc(u8, @intCast(len));
        @memcpy(out, buf[0..@intCast(len)]);
        return out;
    }

    pub fn chat(self: *LLMEngine, messages: []const Message, params: GenerationParameters) !ChatResponse {
        const memory = llama.llama_get_memory(self.context);
        _ = llama.llama_memory_seq_rm(memory, -1, -1, -1);
        llama.llama_memory_clear(memory, true);
        llama.llama_batch_free(self.batch);

        const prompt = try self.format_prompt(messages);
        defer self.allocator.free(prompt);

        log.debug("{{chat}} Formatted prompt: {s}", .{prompt});

        const tokens = try self.tokenize(prompt, true);
        defer self.allocator.free(tokens);

        log.debug("{{chat}} Tokenized: {d} tokens", .{tokens.len});

        log.debug("{{chat}} Creating batch...", .{});

        self.batch = llama.llama_batch_init(@intCast(tokens.len), 0, 1);

        self.batch.n_tokens = @intCast(tokens.len);
        for (tokens, 0..) |token, i| {
            self.batch.token[i] = token;
            self.batch.pos[i] = @intCast(i);
            self.batch.n_seq_id[i] = 1;
            self.batch.seq_id[i][0] = 0;
            self.batch.logits[i] = @intCast(@intFromBool(i == tokens.len - 1));
        }

        log.debug("{{chat}} Batch setup complete, calling decode...", .{});

        const decoded_code = llama.llama_decode(self.context, self.batch);
        log.debug("{{chat}} Decode code: {d}", .{decoded_code});

        if (decoded_code != 0) return error.PromptEvalFailed;

        var n_pos: i32 = @intCast(tokens.len);
        var full_content = std.ArrayList(u8).empty;
        errdefer full_content.deinit(self.allocator);

        log.debug("{{chat}} Starting generation loop...", .{});

        for (0..@intCast(params.max_new_tokens)) |i| {
            log.debug("{{chat}} Iteration: {}", .{i});

            const next_token = llama.llama_sampler_sample(self.sampler, self.context, -1);
            log.debug("{{chat}} Sampled token: {d}", .{next_token});

            if (next_token == self.eos_token) {
                log.debug("{{chat}} EOS reached (eq check).", .{});
                break;
            }

            if (llama.llama_vocab_is_eog(self.vocabulary, next_token)) {
                log.debug("{{chat}} EOS reached. (llama invocation)", .{});
                break;
            }

            const token_str = try self.token_to_string(next_token);
            log.debug("{{chat}} allocated token str: {s}", .{token_str});
            defer {
                log.debug("{{chat}} freeing token", .{});
                self.allocator.free(token_str);
            }
            log.debug("{{chat}} Token {d} -> {s}", .{ next_token, token_str });
            try full_content.appendSlice(self.allocator, token_str);

            // if (full_content.items.len >= 10) {
            //     const tail = full_content.items[full_content.items.len - 10..];
            //     if (std.mem.eql(u8, tail, "<|im_end|>")) {
            //         log.debug("{{chat}} Found <|im_end|>, stopping.", .{});
            //         full_content.shrinkRetainingCapacity(full_content.items.len - 10);
            //         break;
            //     }
            // } originally a failsafe in case something goes wrong. don't think it's needed anymore.

            self.batch.n_tokens = 1;
            self.batch.token[0] = next_token;
            self.batch.pos[0] = n_pos;
            self.batch.n_seq_id[0] = 1;
            self.batch.seq_id[0][0] = 0;
            self.batch.logits[0] = 1;

            n_pos += 1;
            if (llama.llama_decode(self.context, self.batch) != 0) return error.TokenEvalFailed;
        }

        if (self.config.verbose) llama.llama_memory_breakdown_print(self.context);

        log.info("{{chat}} Generation complete.", .{});

        return ChatResponse{
            .content = try full_content.toOwnedSlice(self.allocator),
            .prompt_tokens = @intCast(tokens.len),
            .completion_tokens = n_pos - @as(i32, @intCast(tokens.len)),
        };
    }
};
