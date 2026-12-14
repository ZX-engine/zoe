use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use windows_sys::Win32::Foundation::{CloseHandle, ERROR_SUCCESS, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, GetDiskFreeSpaceExW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows_sys::Win32::System::ProcessStatus::{
    GetPerformanceInfo, GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegOpenKeyExW, RegQueryValueExW, KEY_READ,
};
use windows_sys::Win32::System::SystemInformation::{
    GetSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessIoCounters, IO_COUNTERS};
use windows_sys::Win32::System::IO::DeviceIoControl;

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

/// Storage media classification reported by Windows itself.
///
/// The classification is based on the device's seek-penalty property, never on
/// measured throughput. A missing property produces `None`, which callers must
/// report as unknown rather than guessing from the drive model.
#[derive(Debug, Clone, Copy)]
pub struct Win32StorageMedia {
    pub physical_disk_number: Option<u32>,
    pub incurs_seek_penalty: Option<bool>,
}

const IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS: u32 = 0x0056_0000;
const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
const STORAGE_DEVICE_SEEK_PENALTY_PROPERTY: u32 = 7;
const PROPERTY_STANDARD_QUERY: u32 = 0;

#[repr(C)]
struct StoragePropertyQuery {
    property_id: u32,
    query_type: u32,
    // The native structure ends in `BYTE AdditionalParameters[1]` and has a
    // 12-byte aligned size. The padding keeps the input length identical.
    additional_parameters: [u8; 4],
}

fn wide(path: &OsStr) -> Vec<u16> {
    path.encode_wide().chain(std::iter::once(0)).collect()
}

/// Open a device/volume for query-only IOCTLs.
///
/// `dwDesiredAccess = 0` requests attributes only, so this works without
/// administrator rights for the queries used here.
fn open_device(name: &OsStr) -> Option<HANDLE> {
    let name = wide(name);
    // SAFETY: `name` is a NUL-terminated UTF-16 string that outlives the call.
    // A null security descriptor and template handle are documented as valid.
    let handle = unsafe {
        CreateFileW(
            name.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        None
    } else {
        Some(handle)
    }
}

fn volume_disk_number(volume: HANDLE) -> Option<u32> {
    // VOLUME_DISK_EXTENTS is variable-length: { DWORD count; DISK_EXTENT[] }.
    // A byte buffer avoids declaring a fixed-size extent array and is read with
    // explicit little-endian decoding.
    let mut buffer = [0u8; 1024];
    let mut returned: u32 = 0;
    // SAFETY: the output buffer is valid for `buffer.len()` bytes, the input
    // size is zero for this IOCTL, and `returned` is a valid out-pointer.
    let ok = unsafe {
        DeviceIoControl(
            volume,
            IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
            std::ptr::null(),
            0,
            buffer.as_mut_ptr().cast(),
            buffer.len() as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 || returned < 12 {
        return None;
    }
    let count = u32::from_le_bytes(buffer[0..4].try_into().ok()?);
    if count == 0 {
        return None;
    }
    // DISK_EXTENT starts at offset 8 (4-byte count + 4-byte alignment) and its
    // first field is DiskNumber.
    Some(u32::from_le_bytes(buffer[8..12].try_into().ok()?))
}

fn seek_penalty(disk: HANDLE) -> Option<bool> {
    let query = StoragePropertyQuery {
        property_id: STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
        query_type: PROPERTY_STANDARD_QUERY,
        additional_parameters: [0; 4],
    };
    // DEVICE_SEEK_PENALTY_DESCRIPTOR: version, size, BOOLEAN, padding.
    let mut descriptor = [0u8; 16];
    let mut returned: u32 = 0;
    // SAFETY: `query` is a valid readable input buffer, `descriptor` is a valid
    // writable output buffer, and `returned` is a valid out-pointer.
    let ok = unsafe {
        DeviceIoControl(
            disk,
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&query as *const StoragePropertyQuery).cast(),
            std::mem::size_of::<StoragePropertyQuery>() as u32,
            descriptor.as_mut_ptr().cast(),
            descriptor.len() as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 || returned < 9 {
        // The seek-penalty property is fixed-size; any failure is reported as
        // unknown rather than guessed from the drive model or throughput.
        return None;
    }
    Some(descriptor[8] != 0)
}

/// Query the physical media backing the volume that contains `path`.
///
/// Drive letters are resolved through `IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS`,
/// then the physical drive is asked for its seek-penalty property. UNC paths
/// and failures return unknown values instead of a fabricated class.
pub fn query_win32_storage_media<P: AsRef<Path>>(path: P) -> Win32StorageMedia {
    let root = path.as_ref();
    let volume_name = root
        .to_string_lossy()
        .trim_end_matches(['\\', '/'])
        .to_string();
    let volume_name = format!("\\\\.\\{volume_name}");
    let Some(volume) = open_device(OsStr::new(&volume_name)) else {
        return Win32StorageMedia {
            physical_disk_number: None,
            incurs_seek_penalty: None,
        };
    };
    let disk_number = volume_disk_number(volume);
    // SAFETY: `volume` was returned by CreateFileW and is closed exactly once.
    unsafe {
        CloseHandle(volume);
    }

    let Some(disk_number) = disk_number else {
        return Win32StorageMedia {
            physical_disk_number: None,
            incurs_seek_penalty: None,
        };
    };
    let disk_name = format!("\\\\.\\PhysicalDrive{disk_number}");
    let Some(disk) = open_device(OsStr::new(&disk_name)) else {
        return Win32StorageMedia {
            physical_disk_number: Some(disk_number),
            incurs_seek_penalty: None,
        };
    };
    let penalty = seek_penalty(disk);
    // SAFETY: `disk` was returned by CreateFileW and is closed exactly once.
    unsafe {
        CloseHandle(disk);
    }
    Win32StorageMedia {
        physical_disk_number: Some(disk_number),
        incurs_seek_penalty: penalty,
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

// ---------------------------------------------------------------------------
// Desktop Window Manager
// ---------------------------------------------------------------------------

/// `DWMWA_USE_IMMERSIVE_DARK_MODE`.
///
/// Windows 10 builds before 2004 used attribute 19 for the same purpose;
/// both are tried so the title bar follows the application theme on every
/// supported release.
const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
const DWMWA_USE_IMMERSIVE_DARK_MODE_LEGACY: u32 = 19;
/// `DWMWA_CAPTION_COLOR`.
///
/// Windows 11 only. On that release the caption can be tinted to the exact
/// colour of the application background, so the native title bar and the
/// interface read as one surface.
const DWMWA_CAPTION_COLOR: u32 = 35;

/// Tint the native title bar of `hwnd` to match the application theme.
///
/// The window keeps the native Windows frame, so the minimise, maximise,
/// restore, close, drag and resize behaviour is the one Windows provides.
/// This only changes the colour of the caption that Windows draws above the
/// client area.
///
/// `caption_color` is the packed `0x00RRGGBB` colour of the application
/// background. Returns true when the Desktop Window Manager accepted the
/// request. A false result means the running Windows release does not support
/// the attribute, which is not an error: the window simply keeps the system
/// caption colour.
pub fn set_caption_theme(hwnd: isize, dark: bool, caption_color: u32) -> bool {
    if hwnd == 0 {
        return false;
    }
    // SAFETY: `hwnd` is the native window handle of a live window. The
    // attribute value is a local `i32`/`u32` whose address is passed with the
    // exact size of that value, as the Win32 call requires.
    unsafe {
        let handle = hwnd as windows_sys::Win32::Foundation::HWND;
        let enabled: i32 = i32::from(dark);
        let applied = DwmSetWindowAttribute(
            handle,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&enabled as *const i32).cast(),
            std::mem::size_of::<i32>() as u32,
        );
        if applied != 0 {
            let _ = DwmSetWindowAttribute(
                handle,
                DWMWA_USE_IMMERSIVE_DARK_MODE_LEGACY,
                (&enabled as *const i32).cast(),
                std::mem::size_of::<i32>() as u32,
            );
        }
        // The caption colour is ignored by Windows 10, which is harmless.
        let color = caption_color & 0x00FF_FFFF;
        DwmSetWindowAttribute(
            handle,
            DWMWA_CAPTION_COLOR,
            (&color as *const u32).cast(),
            std::mem::size_of::<u32>() as u32,
        ) != 0
    }
}

/// Read the Windows system theme preference.
///
/// Windows stores the preference of the user in
/// `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize` under
/// `AppsUseLightTheme`. A value of one means the light theme is selected.
/// Returns true when the light theme is selected.
///
/// A missing key or a failed read is reported as "not light", so the
/// application stays on its own dark theme instead of guessing.
pub fn system_prefers_light_theme() -> bool {
    const SUB_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";
    const VALUE_NAME: &str = "AppsUseLightTheme";

    let sub_key: Vec<u16> = SUB_KEY.encode_utf16().chain(std::iter::once(0)).collect();
    let value_name: Vec<u16> = VALUE_NAME
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: the key handle is opened read only and closed exactly once.
    // The value buffer is a local array whose length is passed in and out.
    unsafe {
        let mut key: windows_sys::Win32::System::Registry::HKEY = std::ptr::null_mut();
        let status = RegOpenKeyExW(
            windows_sys::Win32::System::Registry::HKEY_CURRENT_USER,
            sub_key.as_ptr(),
            0,
            KEY_READ,
            &mut key,
        );
        if status != ERROR_SUCCESS {
            return false;
        }

        let mut value: u32 = 0;
        let mut size: u32 = std::mem::size_of::<u32>() as u32;
        let mut kind: u32 = 0;
        let read = RegQueryValueExW(
            key,
            value_name.as_ptr(),
            std::ptr::null_mut(),
            &mut kind,
            (&mut value as *mut u32).cast(),
            &mut size,
        );
        let _ = RegCloseKey(key);
        if read != ERROR_SUCCESS {
            return false;
        }
        value == 1
    }
}
