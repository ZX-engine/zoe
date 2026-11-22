use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::SystemInformation::{
    GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
};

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
