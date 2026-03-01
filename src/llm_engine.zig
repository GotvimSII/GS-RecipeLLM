const std = @import("std");
const LLMConfig = @import("config.zig").LLMConfig;
const constants = @import("constants.zig");

const log = std.log.scoped(.llm_engine);

const llama = @cImport({
    @cInclude("llama.h");
});

pub const Role = enum {
    User,
    Model,
};

pub const Message = struct {
    role: Role,
    content: []const u8,
};

pub const GenerationParameters = struct {
    max_new_tokens: i32 = constants.MAX_NEW_TOKENS,
    temperature: f32 = constants.TEMPERATURE,
    top_p: f32 = constants.TOP_P,
};

const ParsedRequest = struct {
    messages: []Message,
    params: GenerationParameters,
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
    eot_token: i32,
    eos_token: i32,
    config: LLMConfig,

    allocator: std.mem.Allocator,

    request_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, config: LLMConfig) !LLMEngine {
        llama.llama_log_set(llamaLogCallback, @constCast(&config));

        llama.llama_backend_init();
        errdefer llama.llama_backend_free();

        var model_params = llama.llama_model_default_params();
        model_params.n_gpu_layers = config.n_gpu_layers;
        model_params.use_mmap = true;

        const model_path_z = try allocator.alloc(u8, config.model_path.?.len);
        defer allocator.free(model_path_z);
        @memcpy(model_path_z, config.model_path.?);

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
        const eot_token = llama.llama_vocab_eot(vocab);
        const vocab_type = llama.llama_vocab_type(vocab);
        const vocab_n_tokens = llama.llama_vocab_n_tokens(vocab);

        if (config.verbose) {
            log.info("{{init}} EOS token ID: {d}", .{eos_token});
            log.info("{{init}} EOT token ID: {d}", .{eot_token});
            log.info("{{init}} Model vocab type: {d}", .{vocab_type});
            log.info("{{init}} Model N tokens: {d}", .{vocab_n_tokens});
        }

        var sparams = llama.llama_sampler_chain_default_params();
        sparams.no_perf = config.verbose;

        const smpl = llama.llama_sampler_chain_init(sparams);
        const biases = [_]llama.llama_logit_bias{
            .{
                .token = eot_token,
                .bias = -std.math.inf(f32),
            },
            .{
                .token = eos_token,
                .bias = -std.math.inf(f32),
            },
        };
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_logit_bias(
            vocab_n_tokens,
            @intCast(biases.len),
            &biases[0],
        ));
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_top_p(config.top_p, 1));
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_temp(config.temperature));
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_penalties(32, 1.1, 0.0, 0.0));
        llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_dist(llama.LLAMA_DEFAULT_SEED));

        log.debug("{{init}} Model loaded successfully", .{});
        log.debug("{{init}} Context size: {} tokens", .{llama.llama_n_ctx(context)});
        log.debug("{{init}} GPU layers: {}\n", .{config.n_gpu_layers});

        return .{
            .model = model,
            .context = context,
            .vocabulary = @constCast(vocab),
            .sampler = smpl,
            .eot_token = eot_token,
            .eos_token = eos_token,
            .config = config,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *LLMEngine) void {
        llama.llama_sampler_free(self.sampler);
        llama.llama_free(self.context);
        llama.llama_model_free(self.model);
        llama.llama_backend_free();
    }

    fn llamaLogCallback(
        level: llama.ggml_log_level,
        text: [*c]const u8,
        user_data: ?*anyopaque,
    ) callconv(.c) void {
        const config: *LLMConfig = @ptrCast(@alignCast(user_data.?));

        if (level == llama.GGML_LOG_LEVEL_ERROR or config.verbose) {
            std.debug.print("{s}", .{text});
        }
    }

    fn format(self: *const LLMEngine, message: Message) ![]u8 {
        var buffer = std.ArrayList(u8).empty;
        errdefer buffer.deinit(self.allocator);

        try buffer.print(self.allocator, "<start_of_turn>{s}\n{s}<end_of_turn>\n", .{ "user", message.content });

        try buffer.print(self.allocator, "<start_of_turn>model\n", .{});

        std.debug.print("{s}\n", .{buffer.items});

        return try buffer.toOwnedSlice(self.allocator);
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
            tokens = try self.allocator.realloc(tokens, @intCast(-n_tokens));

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

    fn tokenToString(self: *const LLMEngine, token: llama.llama_token) ![]u8 {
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
            const big_buf = try self.allocator.alloc(u8, @intCast(-len));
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

    fn createMessage(text: []const u8) Message {
        return Message{
            .content = text,
            .role = .User,
        };
    }

    fn parseRoles(s: []const u8) !Role {
        if (std.mem.eql(u8, s, "user")) return .User else if (std.mem.eql(u8, s, "model")) return .Model else return error.UnknownRole;
    }

    pub fn chat(self: *LLMEngine, text: []const u8, params: GenerationParameters) !ChatResponse {
        self.request_count += 1;

        const message = createMessage(text);

        const prompt = try self.format(message);
        defer self.allocator.free(prompt);
        log.debug("{{chat}} Formatted prompt: {s}", .{prompt});

        const tokens = try self.tokenize(prompt, true);
        defer self.allocator.free(tokens);
        log.debug("{{chat}} Tokenized: {d} tokens", .{tokens.len});

        log.debug("{{chat}} Creating batch...", .{});
        var batch = llama.llama_batch_init(@intCast(tokens.len), 0, 1);
        defer llama.llama_batch_free(batch);

        batch.n_tokens = @intCast(tokens.len);
        for (tokens, 0..) |token, i| {
            batch.token[i] = token;
            batch.pos[i] = @intCast(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = @intCast(@intFromBool(i == tokens.len - 1));
        }

        log.debug("{{chat}} Batch setup complete, calling decode...", .{});

        const decoded_code = llama.llama_decode(self.context, batch);
        log.debug("{{chat}} decode code: {d}", .{decoded_code});

        if (decoded_code != 0) return error.PromptEvalFailed;

        var n_pos: i32 = @intCast(tokens.len);
        var full_content = std.ArrayList(u8).empty;
        errdefer full_content.deinit(self.allocator);

        log.debug("{{chat}} Starting generation loop...", .{});

        for (0..@intCast(params.max_new_tokens)) |i| {
            log.debug("{{chat}} Iteration: {}", .{i});

            const next_token = llama.llama_sampler_sample(self.sampler, self.context, -1);
            log.debug("{{chat}} Sampled token: {d}", .{next_token});

            if (next_token == 1 or next_token == 106 or next_token == 107) {
                log.debug("{{chat}} Token ID: {d}", .{next_token});
                log.debug("{{chat}} Zig EOG reached.", .{});
                break;
            }

            if (next_token == self.eos_token or next_token == self.eot_token) {
                log.debug("{{chat}} EOS/T reached (eq check).", .{});
                break;
            }

            if (llama.llama_vocab_is_eog(self.vocabulary, next_token)) {
                log.debug("{{chat}} EOG reached. (llama EOG invocation)", .{});
                break;
            }

            const token_str = try self.tokenToString(next_token);
            log.debug("{{chat}} allocated token str: {s}", .{token_str});
            defer {
                log.debug("{{chat}} freeing token", .{});
                self.allocator.free(token_str);
            }
            log.debug("{{chat}} Token {d} -> {s}", .{ next_token, token_str });
            try full_content.appendSlice(self.allocator, token_str);

            batch.n_tokens = 1;
            batch.token[0] = next_token;
            batch.pos[0] = n_pos;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;

            n_pos += 1;
            if (llama.llama_decode(self.context, batch) != 0) return error.TokenEvalFailed;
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
