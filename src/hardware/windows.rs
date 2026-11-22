use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::ProcessStatus::{
    GetPerformanceInfo, GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::SystemInformation::{
    GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessIoCounters, IO_COUNTERS};

#[derive(Debug, Clone, Copy)]
pub struct Win32MemoryStatus {
    pub memory_load_percent: u32,
    pub total_phys_bytes: u64,
    pub avail_phys_bytes: u64,
    pub total_page_file_bytes: u64,
    pub avail_page_file_bytes: u64,
    pub total_virtual_bytes: u64,
    pub avail_virtual_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Win32DiskStatus {
    pub free_bytes_available_to_caller: u64,
    pub total_bytes: u64,
    pub total_free_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Win32SystemInfo {
    pub number_of_processors: u32,
    pub page_size: u32,
    pub allocation_granularity: u32,
    pub processor_architecture: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct Win32PerformanceInfo {
    pub commit_total_pages: usize,
    pub commit_limit_pages: usize,
    pub commit_peak_pages: usize,
    pub physical_total_pages: usize,
    pub physical_available_pages: usize,
    pub system_cache_pages: usize,
    pub kernel_total_pages: usize,
    pub kernel_paged_pages: usize,
    pub kernel_nonpaged_pages: usize,
    pub page_size: usize,
    pub handle_count: u32,
    pub process_count: u32,
    pub thread_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Win32ProcessMemory {
    pub working_set_size: usize,
    pub peak_working_set_size: usize,
    pub private_usage: usize,
    pub page_fault_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct Win32ProcessIo {
    pub read_operation_count: u64,
    pub write_operation_count: u64,
    pub other_operation_count: u64,
    pub read_transfer_count: u64,
    pub write_transfer_count: u64,
    pub other_transfer_count: u64,
}

pub fn query_win32_performance_info() -> Option<Win32PerformanceInfo> {
    unsafe {
        let mut pi: PERFORMANCE_INFORMATION = std::mem::zeroed();
        pi.cb = std::mem::size_of::<PERFORMANCE_INFORMATION>() as u32;
        if GetPerformanceInfo(&mut pi, pi.cb) != 0 {
            Some(Win32PerformanceInfo {
                commit_total_pages: pi.CommitTotal,
                commit_limit_pages: pi.CommitLimit,
                commit_peak_pages: pi.CommitPeak,
                physical_total_pages: pi.PhysicalTotal,
                physical_available_pages: pi.PhysicalAvailable,
                system_cache_pages: pi.SystemCache,
                kernel_total_pages: pi.KernelTotal,
                kernel_paged_pages: pi.KernelPaged,
                kernel_nonpaged_pages: pi.KernelNonpaged,
                page_size: pi.PageSize,
                handle_count: pi.HandleCount,
                process_count: pi.ProcessCount,
                thread_count: pi.ThreadCount,
            })
        } else {
            None
        }
    }
}

pub fn query_win32_process_memory() -> Option<Win32ProcessMemory> {
    unsafe {
        let mut pmc: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let h = GetCurrentProcess();
        if GetProcessMemoryInfo(h, &mut pmc as *mut _ as *mut _, pmc.cb) != 0 {
            Some(Win32ProcessMemory {
                working_set_size: pmc.WorkingSetSize,
                peak_working_set_size: pmc.PeakWorkingSetSize,
                private_usage: pmc.PrivateUsage,
                page_fault_count: pmc.PageFaultCount,
            })
        } else {
            None
        }
    }
}

pub fn query_win32_process_io() -> Option<Win32ProcessIo> {
    unsafe {
        let mut io: IO_COUNTERS = std::mem::zeroed();
        let h = GetCurrentProcess();
        if GetProcessIoCounters(h, &mut io) != 0 {
            Some(Win32ProcessIo {
                read_operation_count: io.ReadOperationCount,
                write_operation_count: io.WriteOperationCount,
                other_operation_count: io.OtherOperationCount,
                read_transfer_count: io.ReadTransferCount,
                write_transfer_count: io.WriteTransferCount,
                other_transfer_count: io.OtherTransferCount,
            })
        } else {
            None
        }
    }
}



pub fn query_win32_memory() -> Option<Win32MemoryStatus> {
    unsafe {
        let mut status: MEMORYSTATUSEX = std::mem::zeroed();
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut status) != 0 {
            Some(Win32MemoryStatus {
                memory_load_percent: status.dwMemoryLoad,
                total_phys_bytes: status.ullTotalPhys,
                avail_phys_bytes: status.ullAvailPhys,
                total_page_file_bytes: status.ullTotalPageFile,
                avail_page_file_bytes: status.ullAvailPageFile,
                total_virtual_bytes: status.ullTotalVirtual,
                avail_virtual_bytes: status.ullAvailVirtual,
            })
        } else {
            None
        }
    }
}

pub fn query_win32_disk<P: AsRef<Path>>(path: P) -> Option<Win32DiskStatus> {
    let wide: Vec<u16> = OsStr::new(path.as_ref().as_os_str())
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    unsafe {
        let mut free_bytes_available: u64 = 0;
        let mut total_bytes: u64 = 0;
        let mut total_free_bytes: u64 = 0;

        if GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_bytes_available,
            &mut total_bytes,
            &mut total_free_bytes,
        ) != 0
        {
            Some(Win32DiskStatus {
                free_bytes_available_to_caller: free_bytes_available,
                total_bytes,
                total_free_bytes,
            })
        } else {
            None
        }
    }
}

pub fn query_win32_system_info() -> Win32SystemInfo {
    unsafe {
        let mut info: SYSTEM_INFO = std::mem::zeroed();
        GetSystemInfo(&mut info);
        Win32SystemInfo {
            number_of_processors: info.dwNumberOfProcessors,
            page_size: info.dwPageSize,
            allocation_granularity: info.dwAllocationGranularity,
            processor_architecture: info.Anonymous.Anonymous.wProcessorArchitecture,
        }
    }
}
