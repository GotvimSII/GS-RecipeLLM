const std = @import("std");
const constants = @import("constants.zig");

pub const LLMConfig = struct {
    model_path: ?[]const u8 = null,
    n_gpu_layers: i32 = -1,
    n_ctx: i32 = 4096,
    n_threads: i32 = 4,

    prompt: ?[]const u8 = null,

    max_new_tokens: i32 = constants.MAX_NEW_TOKENS,
    temperature: f32 = constants.TEMPERATURE,
    top_p: f32 = constants.TOP_P,

    verbose: bool = false,
};

pub fn parse_args(args: std.process.ArgIterator) !LLMConfig {
    var config = LLMConfig{};
    var iter = args;

    _ = iter.next();

    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            print_usage();
            std.process.exit(0);
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            config.prompt = arg;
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

    if (config.model_path == null) {
        std.debug.print("Error: -m/--model is required\n", .{});
        print_usage();
        std.process.exit(1);
    }

    if (config.prompt == null) {
        std.debug.print("Error: a prompt is required\n", .{});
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
        \\Usage: recipe_llm [options...] PROMPT
        \\
        \\Example: recipe_llm "What's the capital of France?" -m llama_9b_it.gguf
        \\
        \\PROMPT can be any string
        \\
        \\Model:
        \\  -m, --model <path>          Path to GGUF model file (required)
        \\  --n-gpu-layers <int>        Layers to offload to GPU (-1 = all) [default: -1]
        \\  --n-ctx <int>               Context window size [default: 4096]
        \\  --n-threads <int>           CPU threads [default: 4]
        \\
        \\Generation defaults (overridable):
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
