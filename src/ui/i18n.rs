//! Central localisation catalogue for the ZOE desktop interface.
//!
//! Every string a user can read lives here, in one place, with the English
//! and the Arabic wording side by side. The Slint side declares only the
//! *keys* (`ui/strings.slint`); the wording is never duplicated there.
//!
//! The catalogue is compiled into a generated struct, so a key that exists in
//! one language but not the other is a compile error rather than a blank
//! label at runtime. `tests/localization_tests.rs` additionally asserts that
//! no entry is empty and that the Arabic catalogue is complete.
//!
//! Slint's own `tr()` mechanism is deliberately not used: it depends on the
//! optional gettext-based `tr` feature, which is not part of the vendored
//! dependency set for this build. A plain Rust catalogue keeps the runtime
//! dependency-free and gives exact control over the Arabic wording.

use crate::ui::UiStrings;
use serde::{Deserialize, Serialize};
use slint::SharedString;

/// The languages the interface ships with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Locale {
    /// English (left to right).
    #[default]
    English,
    /// Arabic (right to left).
    Arabic,
}

impl Locale {
    /// Stable wire name, also used as the persisted preference value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Arabic => "ar",
        }
    }

    /// Parse a persisted or wire value. Unknown values fall back to English.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "en" | "english" => Some(Self::English),
            "ar" | "arabic" => Some(Self::Arabic),
            _ => None,
        }
    }

    /// True when the language is written right to left.
    pub fn is_rtl(self) -> bool {
        matches!(self, Self::Arabic)
    }

    /// Every locale, in menu order.
    pub fn all() -> [Self; 2] {
        [Self::English, Self::Arabic]
    }
}

/// Builds the generated string struct for one language.
///
/// The macro expands to a struct literal, so the Rust compiler rejects the
/// catalogue as soon as it disagrees with the key list in `ui/strings.slint`.
macro_rules! catalogue {
    ($($field:ident => $en:literal , $ar:literal);* $(;)?) => {
        impl UiStrings {
            /// The English wording.
            pub fn english() -> Self {
                Self {
                    $($field: SharedString::from($en),)*
                }
            }

            /// The Arabic wording.
            pub fn arabic() -> Self {
                Self {
                    $($field: SharedString::from($ar),)*
                }
            }
        }
    };
}

catalogue! {
    // -- Common -----------------------------------------------------------
    app_name => "ZOE", "ZOE";
    app_tagline => "Local AI Runtime", "محرك النماذج المحلي";
    ok => "OK", "موافق";
    cancel => "Cancel", "إلغاء";
    copy => "Copy", "نسخ";
    copied => "Copied", "تم النسخ";
    close => "Close", "إغلاق";
    refresh => "Refresh", "تحديث";
    loading => "Loading", "جارٍ التحميل";
    none => "None", "لا شيء";
    unknown => "Unknown", "غير معروف";
    enabled => "Enabled", "مُفعّل";
    disabled => "Disabled", "مُعطّل";
    apply => "Apply", "تطبيق";
    save => "Save", "حفظ";
    saved => "Saved", "تم الحفظ";
    error => "Error", "خطأ";
    warning => "Warning", "تحذير";
    temperature_unavailable => "Temperature unavailable", "درجة الحرارة غير متاحة";
    show_more => "Show more", "عرض المزيد";
    show_less => "Show less", "عرض أقل";
    not_available => "Not available", "غير متاح";

    // -- Field labels ----------------------------------------------------
    label_state => "State", "الحالة";
    label_execution_mode => "Execution mode", "نمط التنفيذ";
    label_execution_note => "Note", "ملاحظة";
    label_backend => "Backend", "المحرك";
    label_active_model => "Active model", "النموذج النشط";
    label_loaded_model => "Loaded model", "النموذج المحمَّل";
    label_total => "Total", "الإجمالي";
    label_available => "Available", "المتاح";
    label_used => "Used", "المستخدم";
    label_load => "Load", "الحِمل";
    label_capacity => "Capacity", "السعة";
    label_free => "Free", "المساحة الحرة";
    label_media => "Media", "الوسيط";
    label_device => "Device", "الجهاز";
    label_cpu_model => "Processor", "المعالج";
    label_logical_processors => "Logical processors", "المعالجات المنطقية";
    label_instruction_set => "Instruction set", "مجموعة التعليمات";
    label_prompt_tokens => "Prompt tokens", "رموز الطلب";
    label_generated_tokens => "Generated tokens", "الرموز المولَّدة";
    label_errors => "Errors", "الأخطاء";
    label_base_url => "Base URL", "العنوان الأساسي";
    label_host => "Host", "المضيف";
    label_port => "Port", "المنفذ";
    label_model_id => "Model id", "معرّف النموذج";
    label_health => "Health", "الحالة";
    label_none_selected => "None selected", "لم يُحدَّد شيء";
    label_not_exposed => "Not exposed by this runtime", "لا يوفّره هذا المحرك";

    // -- Runtime states ----------------------------------------------------
    state_ready => "Ready", "جاهز";
    state_unloaded => "Unloaded", "غير محمَّل";
    state_busy => "Busy", "مشغول";
    state_error => "Error", "خطأ";
    state_unavailable => "Unavailable", "غير متاح";
    state_idle => "Idle", "خامل";
    state_running => "Running", "قيد التشغيل";
    state_done => "Done", "اكتمل";

    // -- Language codes ---------------------------------------------------
    language_code_en => "EN", "EN";
    language_code_ar => "ع", "ع";
    topbar_theme => "Theme", "المظهر";

    // -- Navigation -------------------------------------------------------
    nav_overview => "Overview", "نظرة عامة";
    nav_models => "Models", "النماذج";
    nav_ai_test => "AI test", "اختبار الذكاء";
    nav_performance => "Performance", "الأداء";
    nav_memory => "Memory & storage", "الذاكرة والتخزين";
    nav_api => "API & connections", "الواجهة البرمجية والاتصالات";
    nav_settings => "Settings", "الإعدادات";
    nav_collapse => "Collapse navigation", "طيّ قائمة التنقل";
    nav_expand => "Expand navigation", "توسيع قائمة التنقل";
    nav_label => "Navigation", "التنقل";

    // -- Top command bar --------------------------------------------------
    topbar_runtime => "Runtime", "حالة التشغيل";
    topbar_language => "Language", "اللغة";
    topbar_refresh => "Refresh telemetry", "تحديث القياسات";
    topbar_model => "Active model", "النموذج النشط";

    // -- Overview ---------------------------------------------------------
    overview_title => "Overview", "نظرة عامة";
    overview_subtitle => "The state of the ZOE runtime at a glance.", "حالة محرك ZOE في لمحة.";
    overview_model_title => "Model", "النموذج";
    overview_model_subtitle => "What is loaded and how it is executing.", "ما الذي تم تحميله وكيف يعمل.";
    overview_ram_title => "Memory", "الذاكرة";
    overview_ram_subtitle => "Physical memory and the ZOE working set.", "الذاكرة الفعلية ومجموعة عمل ZOE.";
    overview_cpu_title => "Processor", "المعالج";
    overview_cpu_subtitle => "CPU model and instruction set support.", "طراز المعالج ودعم مجموعة التعليمات.";
    overview_storage_title => "Storage", "التخزين";
    overview_storage_subtitle => "Capacity and media type of the model drive.", "سعة قرص النماذج ونوع وسيطه.";
    overview_perf_title => "Recent performance", "الأداء الأخير";
    overview_perf_subtitle => "Counters collected since the runtime started.", "عدادات جُمعت منذ بدء التشغيل.";
    overview_api_title => "API", "الواجهة البرمجية";
    overview_api_subtitle => "Local server address and health.", "عنوان الخادم المحلي وحالته.";
    overview_events_title => "Runtime events", "أحداث التشغيل";
    overview_events_subtitle => "The most recent state changes.", "أحدث تغيّرات الحالة.";
    overview_actions_title => "Quick actions", "إجراءات سريعة";
    overview_actions_subtitle => "Common tasks, one click away.", "المهام الشائعة على بعد نقرة.";
    overview_load_model => "Load model", "تحميل النموذج";
    overview_unload_model => "Unload model", "إلغاء تحميل النموذج";
    overview_manage_models => "Manage models", "إدارة النماذج";
    overview_open_ai_test => "Open AI test", "فتح اختبار الذكاء";
    overview_open_settings => "Open settings", "فتح الإعدادات";
    overview_open_api => "Open API", "فتح الواجهة";
    overview_pressure => "Memory pressure", "ضغط الذاكرة";
    overview_working_set => "ZOE working set", "مجموعة عمل ZOE";
    overview_available_ram => "Available memory", "الذاكرة المتاحة";
    overview_requests => "Requests", "الطلبات";
    overview_tokens => "Generated tokens", "الرموز المولّدة";
    overview_errors => "Errors", "الأخطاء";
    overview_uptime => "Uptime", "مدة التشغيل";
    overview_last_latency => "Last generation", "آخر عملية توليد";
    overview_no_events => "No runtime events yet", "لا توجد أحداث تشغيل بعد";
    overview_no_events_body => "Load a model to see the runtime start working.", "حمّل نموذجاً لترى محرك التشغيل يبدأ عمله.";
    overview_memory_tight => "Memory pressure is high", "ضغط الذاكرة مرتفع";
    overview_memory_tight_body => "Reduce the resident weight budget or unload the model.", "قلّل ميزانية الأوزان المقيمة أو أوقف تحميل النموذج.";

    // -- Models -----------------------------------------------------------
    models_title => "Models", "النماذج";
    models_subtitle => "Import, inspect and control the local model registry.", "استورد وافحص وتحكّم في سجل النماذج المحلي.";
    models_import_title => "Import a local model", "استيراد نموذج محلي";
    models_import_subtitle => "Point ZOE at a GGUF file on this machine.", "وجّه ZOE إلى ملف GGUF على هذا الجهاز.";
    models_import_placeholder => "C:\\path\\to\\model.gguf", "مسار ملف النموذج (C:\\path\\to\\model.gguf)";
    models_import_action => "Inspect and import", "فحص واستيراد";
    models_list_title => "Registered models", "النماذج المسجّلة";
    models_list_subtitle => "Models the runtime knows about.", "النماذج التي يعرفها محرك التشغيل.";
    models_empty_title => "No models imported yet", "لم يتم استيراد أي نموذج بعد";
    models_empty_body => "Import a GGUF file to make it available to the runtime.", "استورد ملف GGUF ليصبح متاحاً لمحرك التشغيل.";
    models_architecture => "Architecture", "المعمارية";
    models_parameters => "Parameters", "المعاملات";
    models_size => "File size", "حجم الملف";
    models_context => "Context", "السياق";
    models_quantization => "Quantisation", "التكميم";
    models_path => "Location", "المسار";
    models_created => "Registered", "تاريخ التسجيل";
    models_select => "Select", "تحديد";
    models_make_active => "Make active", "اجعله نشطاً";
    models_load => "Load", "تحميل";
    models_unload => "Unload", "إلغاء التحميل";
    models_state_imported => "Imported", "مستورد";
    models_state_ready => "Ready", "جاهز";
    models_state_loading => "Loading", "جارٍ التحميل";
    models_state_failed => "Failed", "فشل";
    models_state_unavailable => "Unavailable", "غير متاح";
    models_import_ok => "Imported '{name}' ({params} parameters).", "تم استيراد «{name}» ({params} معامل).";
    models_import_failed => "Import failed: {error}", "فشل الاستيراد: {error}";
    models_load_ok => "Model loaded ({mode}).", "تم تحميل النموذج ({mode}).";
    models_load_failed => "Load failed: {error}", "فشل التحميل: {error}";
    models_unload_ok => "Model unloaded.", "تم إلغاء تحميل النموذج.";
    models_unload_failed => "Unload failed: {error}", "فشل إلغاء التحميل: {error}";
    models_no_map => "This model has no execution map yet, so it cannot be loaded.", "لا توجد خريطة تنفيذ لهذا النموذج بعد، لذا لا يمكن تحميله.";
    models_active_badge => "Active", "نشط";
    models_loaded_badge => "Loaded", "محمّل";
    models_count => "{count} models", "{count} نموذج";
    models_hf_title => "Hugging Face", "نماذج Hugging Face";
    models_hf_subtitle => "Search the Hub and download a GGUF file into the local model folder.", "ابحث في Hub ونزِّل ملف GGUF إلى مجلد النماذج المحلي.";
    models_hf_search_label => "Search repositories", "ابحث في المستودعات";
    models_hf_search_placeholder => "qwen2.5 gguf", "ابحث عن نموذج، مثال: qwen2.5 gguf";
    models_hf_search_action => "Search", "بحث";
    models_hf_repositories => "Repositories", "المستودعات";
    models_hf_files => "GGUF files", "ملفات GGUF";
    models_hf_file_size => "Size", "الحجم";
    models_hf_destination => "Download folder", "مجلد التنزيل";
    models_hf_destination_placeholder => "C:\\models", "مجلد الوجهة (C:\\models)";
    models_hf_download_action => "Download", "تنزيل";
    models_hf_downloads_title => "Transfers", "عمليات النقل";
    models_hf_downloads_subtitle => "Files the runtime is downloading right now.", "الملفات التي ينزّلها المحرك الآن.";
    models_hf_no_results => "No repository matched that search.", "لم يطابق أي مستودع هذا البحث.";
    models_hf_no_files => "This repository publishes no GGUF file.", "لا ينشر هذا المستودع أي ملف GGUF.";
    models_hf_pause => "Pause", "إيقاف مؤقت";
    models_hf_resume => "Resume", "متابعة";
    models_hf_cancel => "Cancel", "إلغاء";
    models_hf_status => "Status", "الحالة";
    models_hf_speed => "Speed", "السرعة";
    models_hf_progress => "Progress", "التقدّم";
    models_hf_error => "Error", "خطأ";
    models_hf_searching => "Searching the Hugging Face Hub...", "يجري البحث في Hugging Face Hub...";
    models_hf_loading => "Reading the repository file list...", "يجري قراءة قائمة ملفات المستودع...";

    // -- AI test ----------------------------------------------------------
    aitest_title => "AI test", "اختبار الذكاء";
    aitest_subtitle => "Send a prompt to the loaded model and inspect the real result.", "أرسل موجّهاً إلى النموذج المحمّل وافحص النتيجة الحقيقية.";
    aitest_prompt_label => "Prompt", "الموجّه";
    aitest_prompt_placeholder => "Write a short note about the sky...", "اكتب ملاحظة قصيرة عن السماء...";
    aitest_send => "Send request", "إرسال الطلب";
    aitest_cancel => "Cancel request", "إلغاء الطلب";
    aitest_clear => "Clear", "مسح";
    aitest_copy_result => "Copy result", "نسخ النتيجة";
    aitest_response_label => "Response", "الاستجابة";
    aitest_response_empty => "The model's answer will appear here.", "ستظهر إجابة النموذج هنا.";
    aitest_state_ready => "Idle", "في انتظار الطلب";
    aitest_state_running => "Generating", "جارٍ التوليد";
    aitest_state_done => "Completed", "اكتمل";
    aitest_state_failed => "Failed", "فشل";
    aitest_state_cancelled => "Cancelled", "أُلغي";
    aitest_elapsed => "Generation time", "زمن التوليد";
    aitest_tokens => "Generated tokens", "الرموز المولّدة";
    aitest_prompt_tokens => "Prompt tokens", "رموز الموجّه";
    aitest_max_tokens => "Maximum tokens", "أقصى عدد رموز";
    aitest_max_tokens_hint => "Upper bound for the generated answer.", "الحد الأقصى لطول الإجابة المولّدة.";
    aitest_temperature => "Temperature", "درجة العشوائية";
    aitest_temperature_hint => "Lower values produce more predictable output.", "القيم المنخفضة تنتج نتائج أكثر قابلية للتنبّؤ.";
    aitest_model_required => "Load a model before running a test.", "حمّل نموذجاً قبل تشغيل الاختبار.";
    aitest_result_copied => "Result copied to the clipboard.", "تم نسخ النتيجة إلى الحافظة.";
    aitest_generation_note => "The response is produced by the local model. Nothing is simulated.", "تُنتَج الاستجابة من النموذج المحلي، ولا شيء منها مُحاكى.";
    aitest_response_placeholder => "The answer produced by the loaded model appears here.", "يظهر هنا الرد الذي أنتجه النموذج المحمَّل.";

    // -- Performance ------------------------------------------------------
    perf_title => "Performance", "الأداء";
    perf_subtitle => "Live measurements from the running process.", "قياسات مباشرة من العملية قيد التشغيل.";
    perf_main_title => "Main metrics", "المقاييس الرئيسية";
    perf_main_subtitle => "The values that matter for everyday use.", "القيم المهمة للاستخدام اليومي.";
    perf_advanced_title => "Detailed counters", "العدادات التفصيلية";
    perf_advanced_subtitle => "Native buffers, cache behaviour and disk activity.", "المخازن الأصلية وسلوك الذاكرة المؤقتة ونشاط القرص.";
    perf_cpu => "CPU utilisation", "استخدام المعالج";
    perf_ram => "RAM utilisation", "استخدام الذاكرة";
    perf_ram_available => "Available memory", "الذاكرة المتاحة";
    perf_process_memory => "ZOE process memory", "ذاكرة عملية ZOE";
    perf_weight_residency => "Model weight residency", "إقامة أوزان النموذج";
    perf_storage_activity => "Storage activity", "نشاط التخزين";
    perf_inference_speed => "Inference speed", "سرعة الاستدلال";
    perf_working_set => "Working set", "مجموعة العمل";
    perf_private_memory => "Private memory", "الذاكرة الخاصة";
    perf_weight_budget => "Weight cache budget", "ميزانية ذاكرة الأوزان";
    perf_resident_weights => "Resident weights", "الأوزان المقيمة";
    perf_evictions => "Evictions", "عمليات الإخراج";
    perf_cache_hits => "Cache hits", "إصابات الذاكرة المؤقتة";
    perf_cache_misses => "Cache misses", "إخفاقات الذاكرة المؤقتة";
    perf_disk_read => "Disk read", "القراءة من القرص";
    perf_disk_write => "Disk write", "الكتابة على القرص";
    perf_kv_cache => "Context memory (KV cache)", "ذاكرة السياق (KV Cache)";
    perf_context => "Context utilisation", "استخدام السياق";
    perf_native_buffers => "Native buffer measurements", "قياسات المخازن الأصلية";
    perf_tokens_per_second => "Tokens per second", "الرموز في الثانية";
    perf_requests_total => "Inference requests", "طلبات الاستدلال";
    perf_prompt_tokens => "Prompt tokens", "رموز الموجّه";
    perf_generated_tokens => "Generated tokens", "الرموز المولّدة";
    perf_loads => "Model loads", "عمليات تحميل النماذج";
    perf_unloads => "Model unloads", "عمليات إلغاء تحميل النماذج";
    perf_rejected => "Rejected requests", "الطلبات المرفوضة";
    perf_cancelled => "Cancelled requests", "الطلبات الملغاة";
    perf_page_faults => "Page faults", "أخطاء الصفحات";
    perf_commit => "Committed memory", "الذاكرة المُلتزَمة";
    perf_stream_groups => "Groups loaded", "المجموعات المحمّلة";
    perf_stream_bytes => "Bytes read", "البايتات المقروءة";
    perf_stream_read_time => "Read time", "زمن القراءة";
    perf_stream_layers => "Layers executed", "الطبقات المنفّذة";
    perf_stream_cancellations => "Cancellations", "عمليات الإلغاء";
    perf_stream_active => "ZOE-managed streaming is the active path.", "التدفّق المُدار من ZOE هو المسار النشط.";
    perf_stream_inactive => "These counters stay empty while the native mmap path is active.", "تبقى هذه العدادات فارغة أثناء عمل مسار mmap الأصلي.";
    perf_live => "Live", "مباشر";

    // -- Memory and storage -----------------------------------------------
    memory_title => "Memory & storage", "الذاكرة والتخزين";
    memory_subtitle => "How ZOE budgets RAM and where the weights live.", "كيف يوزّع ZOE الذاكرة وأين تُحفظ الأوزان.";
    memory_auto_title => "Automatic management", "الإدارة التلقائية";
    memory_auto_subtitle => "ZOE derives the budget from the detected RAM and the current pressure.", "يحسب ZOE الميزانية من الذاكرة المكتشفة ومن الضغط الحالي.";
    memory_budget_title => "Memory budget", "ميزانية الذاكرة";
    memory_budget_subtitle => "The shares ZOE is allowed to grow into.", "الحصص التي يُسمح لـ ZOE بالنمو فيها.";
    memory_residency_title => "Model weight cache", "ذاكرة أوزان النموذج المؤقتة";
    memory_residency_subtitle => "Controls how much RAM keeps model weights ready for execution.", "يتحكم في مقدار الذاكرة التي تُبقي أوزان النموذج جاهزة للتشغيل.";
    memory_cache_title => "Cache settings", "إعدادات الذاكرة المؤقتة";
    memory_cache_subtitle => "How the output head is handled in the resident cache.", "كيف يُعالَج رأس الإخراج في الذاكرة المقيمة.";
    memory_prefetch_title => "Prefetch", "الاستباق";
    memory_prefetch_subtitle => "Weights read ahead of the layer that needs them.", "أوزان تُقرأ مسبقاً قبل الطبقة التي تحتاجها.";
    memory_disk_title => "Disk cache and offload", "الذاكرة المؤقتة على القرص والتنزيل";
    memory_disk_subtitle => "ZOE-managed offload is separate from the Windows pagefile.", "التنزيل المُدار من ZOE منفصل عن ملف تبديل صفحات Windows.";
    memory_context_title => "Context memory (KV cache)", "ذاكرة السياق (KV Cache)";
    memory_context_subtitle => "Holds the conversation history for the current context window.", "تحتفظ بسجلّ المحادثة لنافذة السياق الحالية.";
    memory_safety_title => "Memory safety", "أمان الذاكرة";
    memory_safety_subtitle => "Reserves that keep Windows responsive under load.", "احتياطيات تُبقي Windows مستجيباً تحت الحمل.";
    memory_budget_weight => "Model weights", "أوزان النموذج";
    memory_budget_kv => "Context memory", "ذاكرة السياق";
    memory_budget_prefetch => "Prefetch", "الاستباق";
    memory_budget_scratch => "Working buffers", "مخازن العمل";
    memory_safety_reserve => "Safety reserve", "الاحتياطي الآمن";
    memory_commit_reserve => "Commit reserve", "احتياطي الالتزام";
    memory_resident_hint => "Maximum RAM allocated to cached model weights. This does not include all native compute or KV memory.", "الحد الأقصى من ذاكرة RAM المخصصة لأوزان النموذج المخزنة مؤقتاً، ولا يشمل جميع ذاكرات الحساب أو KV Cache.";
    memory_kv_hint => "RAM reserved for the KV cache that holds the conversation context.", "الذاكرة المحجوزة لذاكرة KV Cache التي تحتفظ بسياق المحادثة.";
    memory_prefetch_hint => "The live budget ZOE currently assigns to prefetching weights.", "الميزانية التي يخصّصها ZOE حالياً لاستباق الأوزان.";
    memory_disk_hint => "ZOE-managed offload is not the Windows pagefile; both exist independently.", "التنزيل المُدار من ZOE ليس ملف تبديل صفحات Windows؛ وكلاهما موجود بشكل مستقل.";
    memory_context_hint => "The effective context window, clamped by the KV budget when the model asks for more.", "نافذة السياق الفعّالة، وتُقيَّد بميزانية ذاكرة KV Cache عندما يطلب النموذج المزيد.";
    memory_safety_hint => "RAM held back so Windows and other applications keep running smoothly.", "ذاكرة محجوزة ليبقى Windows والتطبيقات الأخرى تعمل بسلاسة.";
    memory_storage_type => "Storage type", "نوع التخزين";
    memory_storage_value => "Detected media type of the volume that holds the models.", "نوع وسيط القسم الذي يحتوي النماذج، كما تم اكتشافه.";
    memory_pagefile_note => "The Windows pagefile is managed by Windows and is not shown here.", "ملف تبديل صفحات Windows يديره Windows ولا يظهر هنا.";
    memory_pressure_now => "Current pressure", "الضغط الحالي";
    memory_apply => "Apply memory settings", "تطبيق إعدادات الذاكرة";
    memory_saved => "Settings saved. They apply at the next model load.", "تم حفظ الإعدادات. وهي تسري عند تحميل النموذج التالي.";
    memory_rejected => "Settings rejected: {error}", "تم رفض الإعدادات: {error}";
    memory_requires_unload => "Unload the model before changing these settings.", "أوقف تحميل النموذج قبل تغيير هذه الإعدادات.";
    memory_mode_auto => "Automatic", "تلقائي";
    memory_mode_native => "Native mmap", "mmap الأصلي";
    memory_mode_streaming => "ZOE-managed streaming", "التدفّق المُدار من ZOE";
    memory_mode_label => "Inference mode", "وضع الاستدلال";
    memory_context_length => "Context length", "طول السياق";
    memory_threads => "Worker threads", "خيوط العمل";
    memory_pin_head => "Keep the output head in memory", "إبقاء رأس الإخراج في الذاكرة";
    memory_pin_head_hint => "Pins the output projection in the resident cache so the next token does not need a disk read.", "يثبّت إسقاط الإخراج في الذاكرة المقيمة حتى لا يحتاج الرمز التالي إلى قراءة من القرص.";
    memory_allow_fallback => "Allow fallback to native mmap", "السماح بالرجوع إلى mmap الأصلي";
    memory_allow_fallback_hint => "When streaming cannot start, the native mmap path may take over. The reason is always reported.", "عند تعذّر بدء التدفّق قد يتولّى مسار mmap الأصلي المهمة. ويُعرض السبب دائماً.";

    // -- API and connections ----------------------------------------------
    api_title => "API & connections", "الواجهة البرمجية والاتصالات";
    api_subtitle => "Connect other applications to this local runtime.", "وصّل التطبيقات الأخرى بهذا المحرك المحلي.";
    api_state_title => "Server state", "حالة الخادم";
    api_state_subtitle => "The address other applications should use.", "العنوان الذي تستخدمه التطبيقات الأخرى.";
    api_base_url => "Base URL", "العنوان الأساسي";
    api_host => "Host", "المضيف";
    api_port => "Port", "المنفذ";
    api_model_id => "Active model id", "معرّف النموذج النشط";
    api_auth => "Authentication", "المصادقة";
    api_auth_value => "None. The server only accepts loopback clients.", "لا شيء. الخادم يقبل عملاء الواجهة المحلية فقط.";
    api_health_title => "Health check", "فحص الحالة";
    api_health_subtitle => "A real request to the local health endpoint.", "طلب حقيقي إلى نقطة الحالة المحلية.";
    api_test_connection => "Test connection", "اختبار الاتصال";
    api_copy_url => "Copy API URL", "نسخ عنوان الواجهة";
    api_url_copied => "API URL copied to the clipboard.", "تم نسخ عنوان الواجهة إلى الحافظة.";
    api_examples_title => "Request examples", "أمثلة الطلبات";
    api_examples_subtitle => "Copy a working example for your client.", "انسخ مثالاً عملياً لعميلك.";
    api_example_python => "Python", "بايثون (Python)";
    api_example_javascript => "JavaScript", "جافا سكريبت (JavaScript)";
    api_example_powershell => "PowerShell", "باور شيل (PowerShell)";
    api_example_openai => "OpenAI-compatible client", "عميل متوافق مع OpenAI";
    api_endpoints_title => "Available endpoints", "نقاط النهاية المتاحة";
    api_endpoints_subtitle => "The routes this runtime actually serves.", "المسارات التي يقدّمها هذا المحرك فعلياً.";
    api_probe_running => "Contacting the local server...", "جارٍ الاتصال بالخادم المحلي...";
    api_probe_ok => "The server answered in {ms} ms.", "استجاب الخادم خلال {ms} مللي ثانية.";
    api_probe_failed => "The connection failed: {error}", "فشل الاتصال: {error}";
    api_security_note => "The server binds to the loopback interface only and is not reachable from the network.", "يرتبط الخادم بواجهة loopback فقط ولا يمكن الوصول إليه من الشبكة.";
    api_loopback_note => "Administrative routes reject any client that is not local.", "ترفض المسارات الإدارية أي عميل غير محلي.";
    api_stream_note => "Token streaming is not implemented in this build; the request fails instead of pretending.", "بث الرموز غير منفّذ في هذه النسخة؛ فيفشل الطلب بدلاً من التظاهر.";
    api_console_note => "A separate browser console is served from the same address.", "تُقدَّم وحدة تحكّم متصفح منفصلة من العنوان نفسه.";

    // -- Settings ---------------------------------------------------------
    settings_title => "Settings", "الإعدادات";
    settings_subtitle => "Preferences and runtime configuration.", "التفضيلات وإعداد التشغيل.";
    settings_general_title => "General", "عام";
    settings_general_subtitle => "Language, appearance and motion.", "اللغة والمظهر والحركة.";
    settings_language => "Language", "اللغة";
    settings_language_hint => "Switch between English and Arabic. The layout mirrors automatically.", "التبديل بين الإنجليزية والعربية، وينعكس التخطيط تلقائياً.";
    settings_language_en => "English", "الإنجليزية";
    settings_language_ar => "Arabic", "العربية";
    settings_appearance => "Theme", "المظهر";
    settings_appearance_hint => "Switch between the dark and the light theme. Both are fully designed.", "التبديل بين المظهر الداكن والفاتح. كلاهما مصمَّم بالكامل.";
    settings_theme_dark => "Dark", "داكن";
    settings_theme_light => "Light", "فاتح";
    settings_theme_system => "Match system", "حسب النظام";
    settings_model_title => "Model and inference", "النموذج والاستدلال";
    settings_model_subtitle => "How the next model is loaded.", "كيف يُحمَّل النموذج التالي.";
    settings_default_model => "Default model", "النموذج الافتراضي";
    settings_default_model_hint => "The model the API uses when a request does not name one.", "النموذج الذي تستخدمه الواجهة عندما لا يحدد الطلب نموذجاً.";
    settings_context_length => "Context length", "طول السياق";
    settings_context_length_hint => "Tokens kept for the conversation. Leave empty to use the model's own value.", "عدد الرموز المحفوظة للمحادثة. اتركه فارغاً لاستخدام قيمة النموذج.";
    settings_generation => "Generation", "التوليد";
    settings_generation_hint => "Limits applied to the answers produced by the model.", "الحدود المطبقة على الإجابات التي يولّدها النموذج.";
    settings_threads => "Worker threads", "خيوط العمل";
    settings_threads_hint => "Leave empty to let the runtime decide.", "اتركه فارغاً ليقرّر محرك التشغيل.";
    settings_inference_mode => "Inference mode", "وضع الاستدلال";
    settings_inference_mode_hint => "Native mmap maps the whole file; ZOE-managed streaming reads the weights in bounded chunks.", "يعمل mmap الأصلي على الملف كاملاً، أما التدفّق المُدار من ZOE فيقرأ الأوزان على دفعات محدودة.";
    settings_memory_title => "Memory", "الذاكرة";
    settings_memory_subtitle => "The same controls as the Memory screen.", "نفس أدوات التحكّم في شاشة الذاكرة.";
    settings_api_title => "API", "الواجهة البرمجية";
    settings_api_subtitle => "Address and access rules of the local server.", "عنوان الخادم المحلي وقواعد الوصول إليه.";
    settings_diagnostics_title => "Diagnostics", "التشخيص";
    settings_diagnostics_subtitle => "Version, backend and live runtime status.", "الإصدار والخلفية وحالة التشغيل المباشرة.";
    settings_version => "Application version", "إصدار التطبيق";
    settings_backend_info => "Backend", "الخلفية";
    settings_settings_path => "Settings file", "ملف الإعدادات";
    settings_runtime_status => "Runtime status", "حالة التشغيل";
    settings_logs => "Logs", "السجلات";
    settings_logs_hint => "Runtime logs are written to the console and to the log files under target/logs.", "تُكتب سجلات التشغيل إلى الطرفية وإلى ملفات السجلات ضمن target/logs.";
    settings_troubleshooting => "Troubleshooting", "استكشاف الأخطاء";
    settings_troubleshooting_hint => "Common causes for a model that will not load.", "الأسباب الشائعة لعدم تحميل النموذج.";
    settings_save => "Save settings", "حفظ الإعدادات";
    settings_saved => "Settings saved.", "تم حفظ الإعدادات.";
    settings_rejected => "Settings rejected: {error}", "تم رفض الإعدادات: {error}";
    settings_reload_hint => "These settings apply to the next model load.", "تسري هذه الإعدادات عند تحميل النموذج التالي.";
}

impl Locale {
    /// The catalogue for this locale.
    pub fn strings(self) -> UiStrings {
        match self {
            Self::English => UiStrings::english(),
            Self::Arabic => UiStrings::arabic(),
        }
    }
}

/// Substitute `{name}` placeholders in a catalogue template.
///
/// The catalogue is a fixed set of templates; the dynamic parts of a message
/// are filled in at the point of use so that the wording itself stays in one
/// place.
pub fn fill(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = template.to_string();
    for (key, value) in values {
        out = out.replace(&format!("{{{key}}}"), value);
    }
    out
}
