//! Reference `#![no_std]` ESP32 / ESP32-S3 firmware entrypoint using `iyal_core`.
//! Requires an installed ESP Rust HAL (`esp-hal` / `esp-idf-hal`) & Xtensa/RISC-V toolchain
//! for physical flashing (Phase 7). Zero heap allocation; model lives in Flash `.rodata`.

#![no_std]
#![no_main]

use iyal_core::{
    ESP32_PROFILE, ESP32_S3_PROFILE, FlashI8Model, McuHardwareProfile, RuntimeHooks, SerialRepl,
    StaticArena,
};

// Link `.iyl8` / `.iyalm` directly into Flash XIP `.rodata` (0 SRAM used for weights).
// static MODEL_FLASH: &[u8] = include_bytes!("../finetune/checkpoints/pico/iyal_pico_i8.iyl8");

static mut PICO_ARENA: StaticArena = StaticArena::new();

pub struct EspWatchdogHooks {
    pub feed_count: usize,
}

impl RuntimeHooks for EspWatchdogHooks {
    fn feed_watchdog(&mut self, _layer_idx: usize) {
        self.feed_count += 1;
        // HAL hook: esp_hal::timer::timg::Wdt::feed(...) or esp_task_wdt_reset()
    }
    fn stack_free_bytes(&self) -> usize {
        32 * 1024 // Query uxTaskGetStackHighWaterMark(NULL) on ESP-IDF
    }
    fn min_stack_bytes(&self) -> usize {
        ESP32_PROFILE.min_stack_margin_bytes
    }
}

pub fn run_serial_prompt(
    use_s3: bool,
    flash_model: &[u8],
    prompt_utf8: &[u8],
    out_buf: &mut [u8; 64],
) -> Result<usize, iyal_core::CoreError> {
    let profile: &McuHardwareProfile = if use_s3 {
        &ESP32_S3_PROFILE
    } else {
        &ESP32_PROFILE
    };
    let model = FlashI8Model::parse(flash_model)?;
    let mut hooks = EspWatchdogHooks { feed_count: 0 };
    // SAFETY: single-threaded microcontroller inference task owns `PICO_ARENA`.
    let arena = unsafe { &mut *core::ptr::addr_of_mut!(PICO_ARENA) };
    let (len, _metrics) = SerialRepl::infer_line(profile, &model, arena, prompt_utf8, 48, out_buf, &mut hooks)?;
    Ok(len)
}
