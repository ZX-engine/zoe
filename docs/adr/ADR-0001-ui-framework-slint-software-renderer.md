# ADR-0001: UI Framework Selection — Slint with Winit and Software Renderer

## Status
Accepted

## Context
ZOE requires a desktop administrative interface for configuring runtime parameters, inspecting registered models, monitoring memory budgets, and viewing live hardware telemetry. The development and deployment machine profile includes:
- Windows 10 64-bit
- Intel Core i7-2620M (Sandy Bridge, 2C/4T)
- Intel HD Graphics 3000 (legacy integrated GPU lacking modern Vulkan, Direct3D 12, or stable OpenGL 3.3+ drivers on Windows 10)
- 6 GB RAM
- 240 GB Kingston SSD

Modern GPU-accelerated GUI frameworks (such as Iced with wgpu, Tauri with WebView2 GPU acceleration, or Slint with FemtoVG/OpenGL) pose severe stability risks, driver crash risks, or excessive RAM consumption on Sandy Bridge Intel HD 3000 under Windows 10.

## Decision
We select **Slint 1.19** configured explicitly with:
- Backend: `backend-winit`
- Renderer: `renderer-software`
- Non-default features disabled to eliminate GPU rendering dependencies (`renderer-femtovg`, `renderer-skia-opengl`, `renderer-vello`)
- Runtime environment hint: `SLINT_BACKEND=software`

Licensing verification:
- Slint is licensed under GPL-3.0-only OR LicenseRef-Slint-Royalty-free-2.0 OR LicenseRef-Slint-Software-3.0.
- For ZOE as an open-source/internal runtime and administrative tool, GPL-3.0 / Royalty-Free is compliant.

Language and Typography:
- Slint's software renderer has documented limitations with complex script shaping (e.g. Arabic bi-directional text) in the embedded font rasterizer.
- Therefore, all administrative UI labels, metrics, and logs will use clean, standard English typography.

Resource Footprint:
- The software renderer uses CPU-based blitting into a software frame buffer, consuming minimal RAM (<30MB) and zero GPU VRAM.
- UI refresh rate is decoupled from telemetry polling: telemetry updates occur on a 1000ms timer, preventing high CPU load.

## Consequences
- Guaranteed rendering compatibility on legacy Intel HD Graphics 3000 without GPU driver crashes.
- Low memory and CPU overhead.
- No chat UI or heavyweight graphics assets will be included in the UI.
