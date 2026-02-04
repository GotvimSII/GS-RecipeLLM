const std = @import("std");
const httpz = @import("httpz");
const config_mod = @import("config.zig");
const llm_engine_mod = @import("llm_engine.zig");

const log = std.log.scoped(.http_server);

const ServerConfig = config_mod.ServerConfig;
const LLMEngine = llm_engine_mod.LLMEngine;
const Message = llm_engine_mod.Message;
const Role = llm_engine_mod.Role;
const GenerationParameters = llm_engine_mod.GenerationParameters;

pub const Handler = struct {
    engine: *LLMEngine,
    mutex: *std.Thread.Mutex,
    config: *const ServerConfig,

    pub fn uncaughtError(_: Handler, req: *httpz.Request, res: *httpz.Response, err: anyerror) void {
        log.err(
            "uncaught error on {s}: {}\n",
            .{ req.url.path, err },
        );
        res.status = 500;
        res.body = std.fmt.allocPrint(
            res.arena,
            "{s}\"error\":{s}\"message\":\"Internal server error: {s}\",\"code\":500{s}{s}",
            .{ "{", "{", @errorName(err), "}", "}" },
        ) catch "{\"error\":\"Unknown server error\"}";
    }
};

fn health(_: Handler, _: *httpz.Request, res: *httpz.Response) !void {
    res.status = 200;
    res.content_type = .JSON;
    res.body = "{\"status\":\"healthy :)\"}";
}

fn models(handler: Handler, _: *httpz.Request, res: *httpz.Response) !void {
    res.status = 200;
    res.content_type = .JSON;
    res.body = try std.fmt.allocPrint(
        res.arena,
        "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"local\"}}]}}",
        .{handler.config.model_path},
    );
}

const ParsedRequest = struct {
    messages: []Message,
    params: GenerationParameters,
};

fn parse_request_body(arena: std.mem.Allocator, body: []const u8, defaults: *const ServerConfig) !ParsedRequest {
    const parsed: std.json.Parsed(std.json.Value) = try std.json.parseFromSlice(
        std.json.Value,
        arena,
        body,
        .{},
    );

    const root = parsed.value.object;

    const msgs_val = root.get("messages") orelse return error.MissingMessages;
    const msgs_arr = msgs_val.array;

    var messages = try arena.alloc(Message, msgs_arr.items.len);
    for (msgs_arr.items, 0..) |item, i| {
        const obj = item.object;
        const role_s = obj.get("role") orelse return error.MissingRole;
        const content_string = obj.get("content") orelse return error.MissingContent;

        const role = try parse_role(role_s.string);
        messages[i] = .{ .role = role, .content = content_string.string };
    }

    var params = GenerationParameters{
        .max_new_tokens = defaults.max_new_tokens,
        .temperature = defaults.temperature,
        .top_p = defaults.top_p,
    };

    if (root.get("max_tokens")) |v| params.max_new_tokens = @intCast(v.integer);
    if (root.get("temperature")) |v| params.temperature = @floatCast(v.float);
    if (root.get("top_p")) |v| params.top_p = @floatCast(v.float);

    return .{
        .messages = messages,
        .params = params,
    };
}

fn parse_role(s: []const u8) !Role {
    if (std.mem.eql(u8, s, "system")) return .System;
    if (std.mem.eql(u8, s, "user")) return .User;
    if (std.mem.eql(u8, s, "assistant")) return .Assistant;
    return error.UnknownRole;
}

fn chat_completions(handler: Handler, req: *httpz.Request, res: *httpz.Response) !void {
    const body = req.body() orelse {
        res.status = 400;
        res.body = "{\"error\":{\"message\":\"request body is required\",\"code\":400}}";
        return;
    };

    const parsed = parse_request_body(res.arena, body, handler.config) catch |err| {
        res.status = 400;
        res.body = try std.fmt.allocPrint(
            res.arena,
            "{{\"error\":{{\"message\":\"{s}\",\"code\":400}}}}",
            .{@errorName(err)},
        );
        return;
    };

    handler.mutex.lock();
    defer handler.mutex.unlock();

    log.info("{{chat_completions}} Processing request.", .{});

    const response = handler.engine.chat(parsed.messages, parsed.params) catch |err| {
        res.status = 500;
        res.body = try std.fmt.allocPrint(
            res.arena,
            "{{\"error\":{{\"message\":\"generation failed: {s}\",\"code\":500}}}}",
            .{@errorName(err)},
        );
        return;
    };
    defer handler.engine.allocator.free(response.content);

    res.status = 200;
    res.content_type = .JSON;
    res.body = try std.fmt.allocPrint(
        res.arena,
        \\{{"id":"recipellm","object":"chat.completion","choices":[{{"index":0,"message":{{"role":"assistant","content":"{s}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}}
    , //TODO change response format
        .{
            response.content,
            response.prompt_tokens,
            response.completion_tokens,
            response.prompt_tokens + response.completion_tokens,
        },
    );
}

pub fn run(
    allocator: std.mem.Allocator,
    engine: *LLMEngine,
    config: *const ServerConfig,
) !void {
    var mutex = std.Thread.Mutex{};

    const handler = Handler{
        .engine = engine,
        .mutex = &mutex,
        .config = config,
    };

    var server = try httpz.Server(Handler).init(allocator, .{
        .port = config.port,
        .address = config.host,
    }, handler);
    defer {
        server.stop();
        server.deinit();
    }

    var router = try server.router(.{});

    router.get("/health", health, .{});
    router.get("/v1/models", models, .{});
    router.post("/v1/chat/completions", chat_completions, .{});

    log.info("Listening on {s}:{}", .{ config.host, config.port });
    log.info("Endpoints:", .{});
    log.info("  GET  /health", .{});
    log.info("  GET  /v1/models", .{});
    log.info("  POST /v1/chat/completions", .{});

    try server.listen(); // block the thread
}
