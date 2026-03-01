const std = @import("std");
const llm_engine = @import("llm_engine.zig");
const config = @import("config.zig");

const log = std.log.scoped(.main);

var runtime_log_level: std.log.Level = .info;

pub fn set_log_level(level: std.log.Level) void {
    runtime_log_level = level;
}

pub const std_options: std.Options = .{ .log_level = .debug, .logFn = logFn };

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

fn acquireSingleInstanceLock(path: []const u8) std.fs.File {
    const file = std.fs.createFileAbsolute(path, .{
        .truncate = false,
        .lock = .exclusive,
        .lock_nonblocking = true,
    }) catch |err| {
        std.debug.print("Another instance is already running; error: {}\n", .{err});
        std.process.exit(1);
    };

    return file;
}

pub fn main() !void {
    const lock = acquireSingleInstanceLock("/tmp/recipe_llm.lock");
    defer lock.close();
    var da = std.heap.DebugAllocator(.{}).init;
    defer {
        const leaked = da.deinit();
        std.debug.assert(leaked != std.heap.Check.leak);
    }
    const allocator = da.allocator();

    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();

    const llm_config = config.parse_args(args) catch return;

    if (llm_config.verbose) {
        set_log_level(.debug);
        std.debug.print("== Running in verbose mode ==\n", .{});
    } else set_log_level(.info);

    log.info("Loading model {s}", .{llm_config.model_path.?});

    var engine = try llm_engine.LLMEngine.init(allocator, llm_config);
    const params = llm_engine.GenerationParameters{
        .max_new_tokens = llm_config.max_new_tokens,
        .temperature = llm_config.temperature,
        .top_p = llm_config.top_p,
    };
    const response = try engine.chat(llm_config.prompt.?, params);
    const stdout_buffer = try allocator.alloc(u8, response.content.len);
    defer allocator.free(stdout_buffer);
    var stdout = std.fs.File.stdout().writer(stdout_buffer);
    try stdout.interface.print("{s}\n", .{response.content});
    try stdout.interface.flush();
    defer engine.deinit();
}
