use crate::core::{Result, ZoeError};
use crate::hf::{DownloadState, DownloadStatus};
use std::ffi::OsStr;
use std::fs::File;
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use windows_sys::Win32::Networking::WinHttp::*;

struct UrlParts {
    secure: bool,
    host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<UrlParts> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| ZoeError::Validation("invalid URL".into()))?;
    let secure = match scheme {
        "https" => true,
        "http" => false,
        _ => return Err(ZoeError::Validation("unsupported scheme".into())),
    };
    let (hostport, path) = match rest.split_once('/') {
        Some((h, p)) => (h, format!("/{}", p)),
        None => (rest, "/".to_string()),
    };
    let (host, port) = if let Some((h, p)) = hostport.split_once(':') {
        let port: u16 = p.parse().map_err(|_| ZoeError::Validation("bad port".into()))?;
        (h.to_string(), port)
    } else {
        (hostport.to_string(), if secure { 443 } else { 80 })
    };
    Ok(UrlParts {
        secure,
        host,
        port,
        path,
    })
}

fn to_wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

/// Perform a GET request and return the response body as a string.
pub fn http_get(url: &str, token: Option<&str>) -> Result<String> {
    let parts = parse_url(url)?;
    let wide_host = to_wide(&parts.host);
    let wide_path = to_wide(&parts.path);

    unsafe {
        let session = WinHttpOpen(
            to_wide("ZOE/1.0").as_ptr(),
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        if session.is_null() {
            return Err(ZoeError::Network("WinHttpOpen failed".into()));
        }
        let connect = WinHttpConnect(session, wide_host.as_ptr(), parts.port, 0);
        if connect.is_null() {
            WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpConnect failed".into()));
        }
        let flags = if parts.secure {
            WINHTTP_FLAG_SECURE
        } else {
            0
        };
        let request = WinHttpOpenRequest(
            connect,
            to_wide("GET").as_ptr(),
            wide_path.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            flags,
        );
        if request.is_null() {
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpOpenRequest failed".into()));
        }

        if let Some(tok) = token {
            let header = format!("Authorization: Bearer {}\r\n", tok);
            let wide_header = to_wide(&header);
            WinHttpAddRequestHeaders(
                request,
                wide_header.as_ptr(),
                (wide_header.len() as u32).saturating_sub(1),
                WINHTTP_ADDREQ_FLAG_ADD,
            );
        }

        let send_ok = WinHttpSendRequest(
            request,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            0,
            0,
        );
        if send_ok == 0 {
            let _ = WinHttpCloseHandle(request);
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpSendRequest failed".into()));
        }
        if WinHttpReceiveResponse(request, std::ptr::null_mut()) == 0 {
            let _ = WinHttpCloseHandle(request);
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpReceiveResponse failed".into()));
        }

        // Status code
        let mut status: u32 = 0;
        let mut len = std::mem::size_of::<u32>() as u32;
        WinHttpQueryHeaders(
            request,
            WINHTTP_QUERY_STATUS_CODE | 0x00020000, // WINHTTP_QUERY_FLAG_NUMBER
            std::ptr::null(),
            &mut status as *mut _ as *mut _,
            &mut len,
            std::ptr::null_mut(),
        );
        if status != 200 {
            let _ = WinHttpCloseHandle(request);
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err(ZoeError::Network(format!("HTTP {}", status)));
        }

        // Read body
        let mut body: Vec<u8> = Vec::new();
        let mut buf = [0u8; 65536];
        loop {
            let mut read: u32 = 0;
            if WinHttpReadData(request, buf.as_mut_ptr().cast(), buf.len() as u32, &mut read) == 0 {
                break;
            }
            if read == 0 {
                break;
            }
            body.extend_from_slice(&buf[..read as usize]);
        }

        let _ = WinHttpCloseHandle(request);
        let _ = WinHttpCloseHandle(connect);
        let _ = WinHttpCloseHandle(session);

        String::from_utf8(body).map_err(|_| ZoeError::Network("invalid UTF-8".into()))
    }
}

/// Download a single file to `dest`, updating `state` and honouring `cancel`.
pub fn download_file(
    url: &str,
    token: Option<&str>,
    dest: &Path,
    state: Arc<Mutex<DownloadState>>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let parts = parse_url(url)?;
    let wide_host = to_wide(&parts.host);
    let wide_path = to_wide(&parts.path);

    // Resume support: if partial file exists, request Range.
    let mut existing = 0u64;
    if let Ok(meta) = std::fs::metadata(dest) {
        existing = meta.len();
    }

    unsafe {
        let session = WinHttpOpen(
            to_wide("ZOE/1.0").as_ptr(),
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        if session.is_null() {
            return Err(ZoeError::Network("WinHttpOpen failed".into()));
        }
        let connect = WinHttpConnect(session, wide_host.as_ptr(), parts.port, 0);
        if connect.is_null() {
            WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpConnect failed".into()));
        }
        let flags = if parts.secure {
            WINHTTP_FLAG_SECURE
        } else {
            0
        };
        let request = WinHttpOpenRequest(
            connect,
            to_wide("GET").as_ptr(),
            wide_path.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            flags,
        );
        if request.is_null() {
            WinHttpCloseHandle(connect);
            WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpOpenRequest failed".into()));
        }

        if let Some(tok) = token {
            let header = format!("Authorization: Bearer {}\r\n", tok);
            let wide_header = to_wide(&header);
            WinHttpAddRequestHeaders(
                request,
                wide_header.as_ptr(),
                (wide_header.len() as u32).saturating_sub(1),
                WINHTTP_ADDREQ_FLAG_ADD,
            );
        }

        if existing > 0 {
            let header = format!("Range: bytes={}-\r\n", existing);
            let wide_header = to_wide(&header);
            WinHttpAddRequestHeaders(
                request,
                wide_header.as_ptr(),
                (wide_header.len() as u32).saturating_sub(1),
                WINHTTP_ADDREQ_FLAG_ADD,
            );
        }

        if WinHttpSendRequest(
            request,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            0,
            0,
        ) == 0
        {
            let _ = WinHttpCloseHandle(request);
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpSendRequest failed".into()));
        }
        if WinHttpReceiveResponse(request, std::ptr::null_mut()) == 0 {
            let _ = WinHttpCloseHandle(request);
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err(ZoeError::Network("WinHttpReceiveResponse failed".into()));
        }

        let mut status: u32 = 0;
        let mut len = std::mem::size_of::<u32>() as u32;
        WinHttpQueryHeaders(
            request,
            WINHTTP_QUERY_STATUS_CODE | 0x00020000,
            std::ptr::null(),
            &mut status as *mut _ as *mut _,
            &mut len,
            std::ptr::null_mut(),
        );
        if status != 200 && status != 206 {
            let _ = WinHttpCloseHandle(request);
            let _ = WinHttpCloseHandle(connect);
            let _ = WinHttpCloseHandle(session);
            return Err(ZoeError::Network(format!("HTTP {}", status)));
        }

        // Content length (may be total or remaining)
        let mut content_length: u64 = 0;
        let mut header_buf = vec![0u16; 512];
        let mut idx: u32 = 0;
        let mut q_len = (header_buf.len() * 2) as u32;
        if WinHttpQueryHeaders(
            request,
            WINHTTP_QUERY_CONTENT_LENGTH,
            std::ptr::null(),
            header_buf.as_mut_ptr().cast(),
            &mut q_len,
            &mut idx,
        ) != 0
        {
            let s = String::from_utf16_lossy(&header_buf[..(q_len as usize / 2)]);
            content_length = s.trim().parse().unwrap_or(0);
        }

        // Open dest file (append if resuming)
        let mut file = if existing > 0 {
            std::fs::OpenOptions::new()
                .append(true)
                .open(dest)
                .map_err(ZoeError::Io)?
        } else {
            File::create(dest).map_err(ZoeError::Io)?
        };

        let total = if existing > 0 && content_length > 0 {
            existing + content_length
        } else if content_length > 0 {
            content_length
        } else {
            0
        };

        {
            let mut s = state.lock().unwrap();
            s.total_bytes = total;
            s.downloaded_bytes = existing;
            s.status = DownloadStatus::Downloading;
        }

        let start = Instant::now();
        let mut downloaded = existing;
        let mut buf = [0u8; 65536];
        loop {
            // Pause handling: wait while paused.
            {
                let s = state.lock().unwrap();
                if s.status == DownloadStatus::Paused {
                    drop(s);
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    continue;
                }
            }
            if cancel.load(Ordering::Relaxed) {
                let mut s = state.lock().unwrap();
                s.status = DownloadStatus::Cancelled;
                return Err(ZoeError::Cancelled("download cancelled".into()));
            }
            let mut read: u32 = 0;
            if WinHttpReadData(request, buf.as_mut_ptr().cast(), buf.len() as u32, &mut read) == 0 {
                break;
            }
            if read == 0 {
                break;
            }
            file.write_all(&buf[..read as usize])
                .map_err(ZoeError::Io)?;
            downloaded += read as u64;
            let elapsed = start.elapsed().as_secs_f64().max(0.001);
            let speed = (downloaded.saturating_sub(existing)) as f64 / elapsed;
            {
                let mut s = state.lock().unwrap();
                s.downloaded_bytes = downloaded;
                s.speed_bps = speed as u64;
            }
        }

        let _ = WinHttpCloseHandle(request);
        let _ = WinHttpCloseHandle(connect);
        let _ = WinHttpCloseHandle(session);

        {
            let mut s = state.lock().unwrap();
            s.downloaded_bytes = downloaded;
            s.status = DownloadStatus::Completed;
        }
        Ok(())
    }
}
