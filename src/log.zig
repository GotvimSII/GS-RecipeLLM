const std = @import("std");

var log_level: std.log.Level = .info;

pub fn set_log_level(level: std.log.Level) void {
    log_level = level;
}

pub fn get_log_level() std.log.Level {
    return log_level;
}