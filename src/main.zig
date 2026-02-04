const std = @import("std");
const config = @import("config.zig");
const llm_engine = @import("llm_engine.zig");
const http_server = @import("http_server.zig");

const log = std.log.scoped(.main);

var runtime_log_level: std.log.Level = .info;

pub fn set_log_level(level: std.log.Level) void {
    runtime_log_level = level;
}

pub const std_options: std.Options = .{
    .log_level = .debug,
    .logFn = logFn
};

fn logFn(
    comptime level: std.log.Level,
    comptime scope: @TypeOf(.EnumLiteral),
    comptime format: []const u8,
    args: anytype,
) void {
    if (@intFromEnum(level) > @intFromEnum(runtime_log_level)) return;

    const level_txt = comptime level.asText();
    const prefix = if (scope == .default) "" else "[" ++ @tagName(scope) ++ "] ";

    var buffer: [64]u8 = undefined;
    const stderr = std.debug.lockStderrWriter(&buffer);
    defer std.debug.unlockStderrWriter();
    nosuspend stderr.print(level_txt ++ prefix ++ format ++ "\n", args) catch return;
}

pub fn main() !void {
    var da = std.heap.DebugAllocator(.{}).init;
    const allocator = da.allocator();

    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();

    const server_config = config.parse_args(args) catch return;

    if (server_config.verbose) {
        set_log_level(.debug);
    } else {
        set_log_level(.info);
    }

    if (server_config.verbose) std.debug.print("== Running in verbose mode ==\n\n", .{});

    log.info("Loading model: {s}", .{server_config.model_path});

    var engine = try llm_engine.LLMEngine.init(allocator, server_config);
    defer engine.deinit();
    log.info("Model ready.\n", .{});

    try http_server.run(allocator, &engine, &server_config);
}
