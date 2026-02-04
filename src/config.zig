const std = @import("std");

pub const ServerConfig = struct {
    model_path: []const u8 = "",
    n_gpu_layers: i32 = -1,
    n_ctx: i32 = 4096,
    n_threads: i32 = 4,

    host: []const u8 = "",
    port: u16 = 8080,

    max_new_tokens: i32 = 512,
    temperature: f32 = 0.7,
    top_p: f32 = 0.9,

    verbose: bool = false,
};

pub fn parse_args(args: std.process.ArgIterator) !ServerConfig {
    var config = ServerConfig{};
    var iter = args;

    _ = iter.next();

    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            print_usage();
            std.process.exit(0);
        } else if (std.mem.eql(u8, arg, "-v") or std.mem.eql(u8, arg, "--verbose")) {
            config.verbose = true;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) {
            config.model_path = next_or_fail(&iter, arg);
        } else if (std.mem.eql(u8, arg, "--n-gpu-layers")) {
            config.n_gpu_layers = try std.fmt.parseInt(i32, next_or_fail(&iter, arg), 10);
        } else if (std.mem.eql(u8, arg, "--n-ctx")) {
            config.n_ctx = try std.fmt.parseInt(i32, next_or_fail(&iter, arg), 10);
        } else if (std.mem.eql(u8, arg, "--n-threads")) {
            config.n_threads = try std.fmt.parseInt(i32, next_or_fail(&iter, arg), 10);
        } else if (std.mem.eql(u8, arg, "--host")) {
            config.host = next_or_fail(&iter, arg);
        } else if (std.mem.eql(u8, arg, "--port")) {
            config.port = try std.fmt.parseInt(u16, next_or_fail(&iter, arg), 10);
        } else if (std.mem.eql(u8, arg, "--max-tokens")) {
            config.max_new_tokens = try std.fmt.parseInt(i32, next_or_fail(&iter, arg), 10);
        } else if (std.mem.eql(u8, arg, "--temperature")) {
            config.temperature = try std.fmt.parseFloat(f32, next_or_fail(&iter, arg));
        } else if (std.mem.eql(u8, arg, "--top-p")) {
            config.top_p = try std.fmt.parseFloat(f32, next_or_fail(&iter, arg));
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            print_usage();
            std.process.exit(1);
        }
    }

    if (config.model_path.len == 0) {
        std.debug.print("Error: --model is required\n", .{});
        print_usage();
        std.process.exit(1);
    }

    return config;
}

fn next_or_fail(iter: *std.process.ArgIterator, flag: []const u8) []const u8 {
    return iter.next() orelse {
        std.debug.print("Error: {s} requires an argument\n", .{flag});
        print_usage();
        std.process.exit(1);
    };
}

fn print_usage() void {
    const usage =
        \\Usage: recipe_llama_service [options]
        \\
        \\Model:
        \\  -m, --model <path>          Path to GGUF model file (required)
        \\  --n-gpu-layers <int>        Layers to offload to GPU (-1 = all) [default: -1]
        \\  --n-ctx <int>               Context window size [default: 4096]
        \\  --n-threads <int>           CPU threads [default: 4]
        \\
        \\Server:
        \\  --host <addr>               Bind address [default: 0.0.0.0]
        \\  --port <uint16>             Listen port [default: 8080]
        \\
        \\Generation defaults (overridable per-request):
        \\  --max-tokens <int>          Max tokens to generate [default: 512]
        \\  --temperature <float>       Sampling temperature [default: 0.7]
        \\  --top-p <float>             Nucleus sampling top-p [default: 0.9]
        \\
        \\Other:
        \\  -v, --verbose               Enable verbose output
        \\  -h, --help                  Show this message
    ;
    std.debug.print("{s}\n", .{usage});
}
