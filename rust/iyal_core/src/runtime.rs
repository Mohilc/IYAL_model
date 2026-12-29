//! ESP32 / ESP32-S3 hardware profiles, bounded byte tokenizer, watchdog/stack hooks & serial REPL.

use crate::model::{CoreError, FlashI8Model, PicoCoreConfig, StaticArena};

pub const BOS_ID: u16 = 257;
pub const EOS_ID: u16 = 258;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McuChip {
    Esp32,
    Esp32S3,
}

#[derive(Debug, Clone, Copy)]
pub struct McuHardwareProfile {
    pub chip: McuChip,
    pub name: &'static str,
    pub internal_sram_bytes: usize,
    pub usable_runtime_sram_bytes: usize,
    pub psram_bytes: usize,
    pub flash_bytes: usize,
    pub min_stack_margin_bytes: usize,
    pub max_ctx_len: usize,
}

/// Standard ESP32 (520 KB SRAM, no PSRAM, ~240 KB runtime budget leaving RTOS/UART headroom).
pub const ESP32_PROFILE: McuHardwareProfile = McuHardwareProfile {
    chip: McuChip::Esp32,
    name: "esp32-wroom-4mb",
    internal_sram_bytes: 520 * 1024,
    usable_runtime_sram_bytes: 200 * 1024,
    psram_bytes: 0,
    flash_bytes: 4 * 1024 * 1024,
    min_stack_margin_bytes: 4096,
    max_ctx_len: 64,
};

/// ESP32-S3 N8R8 (512 KB internal SRAM + 8 MB Octal PSRAM + 8 MB Flash).
pub const ESP32_S3_PROFILE: McuHardwareProfile = McuHardwareProfile {
    chip: McuChip::Esp32S3,
    name: "esp32-s3-n8r8",
    internal_sram_bytes: 512 * 1024,
    usable_runtime_sram_bytes: 260 * 1024,
    psram_bytes: 8 * 1024 * 1024,
    flash_bytes: 8 * 1024 * 1024,
    min_stack_margin_bytes: 6144,
    max_ctx_len: 64,
};

impl McuHardwareProfile {
    pub fn total_memory_for_arena(&self) -> usize {
        self.usable_runtime_sram_bytes + self.psram_bytes
    }

    pub fn verify_model_fit(&self, cfg: &PicoCoreConfig, flash_model_bytes: usize) -> Result<(), CoreError> {
        cfg.validate()?;
        if cfg.ctx_len > self.max_ctx_len {
            return Err(CoreError::ContextExceeded {
                pos: cfg.ctx_len,
                ctx_len: self.max_ctx_len,
            });
        }
        let need_arena = StaticArena::static_byte_size();
        let avail_ram = self.total_memory_for_arena();
        if need_arena > avail_ram {
            return Err(CoreError::InsufficientMemory {
                required: need_arena,
                available: avail_ram,
            });
        }
        if flash_model_bytes > self.flash_bytes / 2 {
            return Err(CoreError::InsufficientMemory {
                required: flash_model_bytes,
                available: self.flash_bytes / 2,
            });
        }
        Ok(())
    }
}

/// Platform HAL callback trait for watchdog feeding, stack monitoring, and microsecond timing.
pub trait RuntimeHooks {
    fn feed_watchdog(&mut self, _layer_idx: usize) {}
    fn stack_free_bytes(&self) -> usize {
        32 * 1024
    }
    fn min_stack_bytes(&self) -> usize {
        2048
    }
    fn now_us(&self) -> u64 {
        0
    }
}

pub struct NoopHooks {
    pub stack_free: usize,
    pub min_stack: usize,
    pub watchdog_feeds: usize,
}

impl Default for NoopHooks {
    fn default() -> Self {
        Self {
            stack_free: 32 * 1024,
            min_stack: 2048,
            watchdog_feeds: 0,
        }
    }
}

impl RuntimeHooks for NoopHooks {
    fn feed_watchdog(&mut self, _layer_idx: usize) {
        self.watchdog_feeds += 1;
    }
    fn stack_free_bytes(&self) -> usize {
        self.stack_free
    }
    fn min_stack_bytes(&self) -> usize {
        self.min_stack
    }
}

pub struct CoreByteTokenizer;

impl CoreByteTokenizer {
    /// Encode `<bos>U:{prompt}\nA:` strictly into caller-provided static slice (0 heap allocs).
    pub fn encode_prompt_into(prompt: &[u8], out: &mut [u16], ctx_len: usize) -> Result<usize, CoreError> {
        let needed = 1 + 2 + prompt.len() + 3; // <bos> + "U:" + prompt + "\nA:"
        if needed >= ctx_len || needed > out.len() {
            return Err(CoreError::ContextExceeded {
                pos: needed,
                ctx_len,
            });
        }
        let mut p = 0;
        out[p] = BOS_ID;
        p += 1;
        out[p] = b'U' as u16;
        out[p + 1] = b':' as u16;
        p += 2;
        for &b in prompt {
            out[p] = b as u16;
            p += 1;
        }
        out[p] = b'\n' as u16;
        out[p + 1] = b'A' as u16;
        out[p + 2] = b':' as u16;
        p += 3;
        Ok(p)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SerialBenchMetrics {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_us: u64,
    pub total_us: u64,
    pub static_arena_bytes: usize,
    pub flash_weight_bytes: usize,
}

/// Allocation-free serial prompt inference runner for USB-UART / JTAG CDC streams.
pub struct SerialRepl;

impl SerialRepl {
    /// Execute full bounded generation directly inside caller's static `out_bytes` slice.
    pub fn infer_line<'a>(
        profile: &McuHardwareProfile,
        model: &FlashI8Model<'a>,
        arena: &mut StaticArena,
        prompt_utf8: &[u8],
        max_new_tokens: usize,
        out_bytes: &mut [u8],
        hooks: &mut dyn RuntimeHooks,
    ) -> Result<(usize, SerialBenchMetrics), CoreError> {
        profile.verify_model_fit(&model.cfg, model.flash_bytes)?;
        arena.clear_kv();

        let t_start = hooks.now_us();
        let mut prompt_ids = [0u16; 64];
        let n_prompt = CoreByteTokenizer::encode_prompt_into(prompt_utf8, &mut prompt_ids, model.cfg.ctx_len)?;
        for pos in 0..n_prompt {
            model.forward_token(prompt_ids[pos], pos, arena, hooks)?;
        }

        let max_gen = max_new_tokens
            .min(model.cfg.ctx_len.saturating_sub(n_prompt))
            .min(out_bytes.len());
        let mut pos = n_prompt;
        let mut out_len = 0usize;
        let mut ttft_us = 0u64;

        for step in 0..max_gen {
            let next_id = model.argmax_logit(arena);
            if step == 0 {
                ttft_us = hooks.now_us().saturating_sub(t_start);
            }
            if next_id == EOS_ID {
                break;
            }
            if next_id <= 255 {
                out_bytes[out_len] = next_id as u8;
                out_len += 1;
            }
            if pos + 1 >= model.cfg.ctx_len {
                break;
            }
            model.forward_token(next_id, pos, arena, hooks)?;
            pos += 1;
        }

        let total_us = hooks.now_us().saturating_sub(t_start);
        let metrics = SerialBenchMetrics {
            prompt_tokens: n_prompt,
            generated_tokens: out_len,
            ttft_us,
            total_us,
            static_arena_bytes: StaticArena::static_byte_size(),
            flash_weight_bytes: model.flash_bytes,
        };
        Ok((out_len, metrics))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::math::{exp_f32, gelu_tanh_f32, sqrt_f32, tanh_f32};

    #[test]
    fn test_pure_core_math_accuracy_vs_std() {
        for x in [0.0001f32, 0.25, 1.0, 2.5, 16.0, 64.0, 255.0] {
            assert!((sqrt_f32(x) - x.sqrt()).abs() < 1e-5, "sqrt({x})");
        }
        for x in [-5.0f32, -1.5, -0.2, 0.0, 0.3, 1.7, 4.0] {
            let rel = (exp_f32(x) - x.exp()).abs() / x.exp().max(1e-6);
            assert!(rel < 1e-5, "exp({x}) rel={rel}");
            assert!((tanh_f32(x) - x.tanh()).abs() < 1e-5, "tanh({x})");
            let std_gelu = 0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044_715 * x * x * x)).tanh());
            assert!((gelu_tanh_f32(x) - std_gelu).abs() < 1e-5, "gelu({x})");
        }
    }

    #[test]
    fn test_esp32_and_s3_memory_profiles_and_graceful_failures() {
        let cfg = PicoCoreConfig {
            vocab_size: 260,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            d_ff: 128,
            ctx_len: 64,
            tie_embeddings: true,
            norm_eps: 1e-5,
        };
        // Exact static arena must fit inside ESP32 200 KB budget (~71 KB) and ESP32-S3 PSRAM budget
        let arena_sz = StaticArena::static_byte_size();
        assert!(arena_sz < 80 * 1024, "StaticArena unexpected size={arena_sz}");
        assert!(ESP32_PROFILE.verify_model_fit(&cfg, 93_929).is_ok());
        assert!(ESP32_S3_PROFILE.verify_model_fit(&cfg, 93_929).is_ok());

        // Oversized flash image must fail gracefully rather than panic
        assert_eq!(
            ESP32_PROFILE.verify_model_fit(&cfg, 3 * 1024 * 1024),
            Err(CoreError::InsufficientMemory {
                required: 3 * 1024 * 1024,
                available: 2 * 1024 * 1024,
            })
        );
        // Oversized context check
        let mut bad_cfg = cfg;
        bad_cfg.ctx_len = 128;
        assert_eq!(bad_cfg.validate(), Err(CoreError::InvalidConfig));
    }

    #[test]
    fn test_nostd_flash_iyl8_serial_inference_and_watchdog_guards() {
        let path = ["../../finetune/checkpoints/pico/iyal_pico_i8.iyl8", "finetune/checkpoints/pico/iyal_pico_i8.iyl8"]
            .into_iter()
            .find(|p| std::path::Path::new(p).is_file());
        let Some(p) = path else {
            return;
        };
        let mut flash_bytes = std::fs::read(p).unwrap();
        let model = FlashI8Model::parse(&flash_bytes).unwrap();
        let mut arena = StaticArena::new();
        let mut hooks = NoopHooks::default();
        let mut out_buf = [0u8; 64];

        let (len1, m1) = SerialRepl::infer_line(
            &ESP32_PROFILE,
            &model,
            &mut arena,
            b"what is iyal",
            48,
            &mut out_buf,
            &mut hooks,
        )
        .unwrap();
        assert_eq!(&out_buf[..len1], b"Offline edge AI.");
        assert!(hooks.watchdog_feeds >= 2 * m1.prompt_tokens);

        let (len2, _) = SerialRepl::infer_line(
            &ESP32_S3_PROFILE,
            &model,
            &mut arena,
            b"fan on cheyyu",
            48,
            &mut out_buf,
            &mut hooks,
        )
        .unwrap();
        assert_eq!(&out_buf[..len2], br#"{"tool":"esp32","a":"on","k":"fan"}"#);

        // Low free stack guard must abort gracefully before layer execution
        hooks.stack_free = 512;
        assert_eq!(
            SerialRepl::infer_line(&ESP32_PROFILE, &model, &mut arena, b"hi", 8, &mut out_buf, &mut hooks)
                .unwrap_err(),
            CoreError::StackOverflowRisk {
                free_bytes: 512,
                min_bytes: 2048,
            }
        );

        // Corrupted flash checksum must abort safely
        flash_bytes[25] ^= 0xFF;
        assert_eq!(FlashI8Model::parse(&flash_bytes).unwrap_err(), CoreError::ChecksumMismatch);
    }
}
