const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const httpz = b.dependency("httpz", .{
        .target = target,
        .optimize = optimize,
    });
    
    const llama_cpp_dir = b.option([]const u8, "LLAMA_CPP_DIR", "Path to llama.cpp root");
    const rocm_dir = b.option([]const u8, "ROCM_DIR", "Path to ROCm root (/opt/rocm)");

    if (llama_cpp_dir == null) @panic("LLAMA_CPP_DIR must be set. Pass it via -DLLAMA_CPP_DIR=<path>");
    
    const llama_lib_dir = b.fmt("{s}/build/bin", .{llama_cpp_dir.?});

    const ggml_hip_path = b.fmt("{s}/libggml-hip.so", .{llama_lib_dir});
    const ggml_hip_found = blk: {
        const file = std.fs.cwd().openFile(
            ggml_hip_path,
            .{ .mode = .read_only },
        ) catch break :blk false;
        file.close();
        break :blk true;
    };

    const exe = b.addExecutable(.{
        .name = "recipe_llama_service",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "httpz", .module = httpz.module("httpz")},
            },
        }),
    });

    exe.root_module.addIncludePath(.{ .cwd_relative = b.fmt("{s}/include", .{llama_cpp_dir.?}) });
    exe.root_module.addIncludePath(.{ .cwd_relative = b.fmt("{s}/ggml/include", .{llama_cpp_dir.?}) });
    exe.root_module.addLibraryPath(.{ .cwd_relative = b.fmt("{s}", .{llama_lib_dir}) });

    exe.root_module.linkSystemLibrary("llama", .{ .needed = true });
    exe.root_module.linkSystemLibrary("ggml", .{ .weak = true });

    if (ggml_hip_found) {
        if (rocm_dir) |rocm| {
            exe.root_module.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/lib", .{rocm}) });
            exe.root_module.addRPath(.{ .cwd_relative = b.fmt("{s}/lib", .{rocm}) });
        } else {
            std.log.warn(
                "[build.zig] WARNING: libggml-hip.so was found but ROCM_DIR was not provided.\n" ++
                    "Link will likely fail at runtime. Pass -DROCM_DIR=/opt/rocm (or wherever ROCm is).\n",
                .{},
            );
        }

        exe.root_module.linkSystemLibrary("ggml-hip", .{ .needed = true });
        std.log.info("[build.zig] ggml-hip was found ({s}) and linked...", .{ggml_hip_path});
    } else {
        std.log.warn("[build.zig] ggml-hip was not found, falling back to CPU...", .{});
    }

    exe.root_module.addRPath(.{ .cwd_relative = b.fmt("{s}", .{llama_lib_dir}) });

    exe.root_module.link_libc = true;

    std.log.info("[build.zig] llama.cpp root: {s}", .{llama_cpp_dir.?});
    std.log.info("[build.zig] llama lib: {s}", .{llama_lib_dir});
    if (rocm_dir) |rocm| {
        std.log.info("[build.zig] ROCm root: {s}", .{rocm});
    }

    b.installArtifact(exe);

    const run_step = b.step("run", "Run the app");

    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    run_cmd.step.dependOn(b.getInstallStep());

    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
    });

    const run_exe_tests = b.addRunArtifact(exe_tests);

    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_exe_tests.step);
}
