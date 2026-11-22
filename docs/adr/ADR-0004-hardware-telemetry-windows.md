# ADR-0004: Native Windows Hardware Telemetry and Honest Measurement Policy

## Status
Accepted

## Context
Accurate hardware telemetry is essential for dynamic memory budgeting, streaming buffer allocation, and runtime health monitoring. Fake, simulated, or hardcoded telemetry leads to inaccurate memory budgeting, pagefile thrashing, and out-of-memory crashes.

On Windows 10, low-level metrics are accessible through Win32 APIs:
- RAM: `GlobalMemoryStatusEx` (`MEMORYSTATUSEX`) provides total physical RAM, available physical RAM, total pagefile, available pagefile, and memory load percentage.
- Storage: `GetDiskFreeSpaceExW` provides total bytes, free bytes, and caller-available bytes for local volumes.
- CPU: `GetSystemInfo` and instruction set detection (`is_x86_feature_detected!`) report processor architecture, logical core count, and vector instruction availability (AVX, AVX2, AVX512, FMA).

## Decision
1. Use `windows-sys` crate for direct, zero-overhead Win32 FFI bindings.
2. Implement native functions for:
   - `get_memory_status()`
   - `get_disk_space(path)`
   - `get_cpu_info()`
3. Adhere strictly to the **Honest Telemetry Policy**:
   - If any metric fails to be gathered or is unavailable, return `None` and display `"N/A"`.
   - Never substitute mock, simulated, or invented hardware numbers.
   - Detect CPU vector capabilities dynamically at runtime without requiring AVX2 or CUDA.

## Consequences
- Reliable, real-time memory budgeting informed by actual Windows operating system state.
- Zero mock data in production paths.
- Extremely lightweight (<1ms execution time per poll) with negligible CPU overhead.
