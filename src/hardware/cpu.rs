use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub model_name: String,
    pub logical_cores: u32,
    pub physical_cores: Option<u32>,
    pub has_avx: bool,
    pub has_avx2: bool,
    pub has_avx512f: bool,
    pub has_fma: bool,
    pub has_sse41: bool,
    pub has_sse42: bool,
    /// Package temperature in degrees Celsius, when a reliable sensor exists.
    ///
    /// Win32 does not expose a portable package-temperature API. ACPI/WMI
    /// thermal zones are firmware-dependent, frequently absent on desktops and
    /// virtual machines, and can report chassis rather than CPU values. This
    /// field stays `None` unless a real sensor is read; the UI then shows
    /// "Temperature unavailable" instead of a fabricated number.
    pub temperature_celsius: Option<f32>,
}

impl CpuInfo {
    pub fn detect() -> Self {
        let logical_cores = super::windows::query_win32_system_info().number_of_processors;

        // Try getting CPU brand string from environment or registry, fallback to generic
        let model_name = std::env::var("PROCESSOR_IDENTIFIER")
            .unwrap_or_else(|_| "x86_64 Compatible Processor".to_string());

        let has_avx = is_x86_feature_detected!("avx");
        let has_avx2 = is_x86_feature_detected!("avx2");
        let has_avx512f = is_x86_feature_detected!("avx512f");
        let has_fma = is_x86_feature_detected!("fma");
        let has_sse41 = is_x86_feature_detected!("sse4.1");
        let has_sse42 = is_x86_feature_detected!("sse4.2");

        Self {
            model_name,
            logical_cores,
            physical_cores: None, // Win32 GetLogicalProcessorInformation can be added if needed
            has_avx,
            has_avx2,
            has_avx512f,
            has_fma,
            has_sse41,
            has_sse42,
            temperature_celsius: None,
        }
    }

    pub fn display_temperature(&self) -> String {
        self.temperature_celsius
            .map(|value| format!("{value:.1} °C"))
            .unwrap_or_else(|| "Temperature unavailable".to_string())
    }

    pub fn feature_summary(&self) -> String {
        let mut feats = Vec::new();
        if self.has_avx {
            feats.push("AVX");
        }
        if self.has_avx2 {
            feats.push("AVX2");
        }
        if self.has_avx512f {
            feats.push("AVX-512");
        }
        if self.has_fma {
            feats.push("FMA");
        }
        if self.has_sse42 {
            feats.push("SSE4.2");
        }
        if feats.is_empty() {
            "Base x86_64".into()
        } else {
            feats.join(", ")
        }
    }
}
