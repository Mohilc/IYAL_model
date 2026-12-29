#![cfg_attr(not(test), no_std)]

//! Pure `#![no_std]`, zero-heap-allocation inference core for IYAL embedded targets (ESP32 / ESP32-S3).

pub mod math;
pub mod model;
pub mod runtime;
pub mod skills;

pub use math::{exp_f32, gelu_tanh_f32, round_f32, sqrt_f32, tanh_f32};
pub use model::{
    CoreError, FlashI8Model, PicoCoreConfig, StaticArena, PICO_MAX_CTX, PICO_MAX_DIM, PICO_MAX_FF,
    PICO_MAX_LAYERS, PICO_MAX_VOCAB,
};
pub use runtime::{
    CoreByteTokenizer, McuChip, McuHardwareProfile, NoopHooks, RuntimeHooks, SerialBenchMetrics,
    SerialRepl, ESP32_PROFILE, ESP32_S3_PROFILE,
};
pub use skills::{
    guard_and_execute, has_prompt_override, lookup_mcu_knowledge, parse_mcu_command_bytes,
    process_prompt_on_mcu, DeviceKind, McuCommand, McuDeviceState, McuExecutionReceipt,
    McuSafetyReject, McuStepOutcome, SensorKind, MCU_KNOWLEDGE_TABLE, SAFE_GPIO_ALLOWLIST,
};
