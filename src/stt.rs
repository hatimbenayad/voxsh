use crate::model::{LocalModelPaths, ModelFormat};
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::ops::softmax;
use candle_transformers::models::whisper::{
    self as m, audio as whisper_audio, Config as WhisperConfig,
};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use tokenizers::Tokenizer;

/// Transcription output returned by any local [`SttEngine`].
#[derive(Debug, Clone)]
pub struct TranscriptResult {
    pub text: String,
    pub inference_ms: u128,
    pub backend: String,
}

/// Hardware / acceleration summary reported by `voxsh doctor`.
#[derive(Debug, Clone)]
pub struct ComputeDiagnostics {
    pub active_backend: String,
    pub compiled_features: Vec<&'static str>,
    pub detected_gpus: Vec<String>,
    pub cpu_threads: usize,
    pub acceleration_hint: Option<String>,
}

/// Abstraction over local speech-to-text inference engines.
pub trait SttEngine {
    fn backend_name(&self) -> &str;
    fn transcribe(
        &mut self,
        samples_16k: &[f32],
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptResult>;
}

enum WhisperModelBackend {
    Quantized(m::quantized_model::Whisper),
    Normal(m::model::Whisper),
}

impl WhisperModelBackend {
    fn config(&self) -> &WhisperConfig {
        match self {
            Self::Quantized(w) => &w.config,
            Self::Normal(w) => &w.config,
        }
    }

    fn encoder_forward(&mut self, x: &Tensor, flush_kv_cache: bool) -> candle_core::Result<Tensor> {
        match self {
            Self::Quantized(w) => w.encoder.forward(x, flush_kv_cache),
            Self::Normal(w) => w.encoder.forward(x, flush_kv_cache),
        }
    }

    fn decoder_forward(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush_kv_cache: bool,
    ) -> candle_core::Result<Tensor> {
        match self {
            Self::Quantized(w) => w.decoder.forward(x, xa, flush_kv_cache),
            Self::Normal(w) => w.decoder.forward(x, xa, flush_kv_cache),
        }
    }

    fn decoder_final_linear(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Quantized(w) => w.decoder.final_linear(x),
            Self::Normal(w) => w.decoder.final_linear(x),
        }
    }

    fn reset_kv_cache(&mut self) {
        match self {
            Self::Quantized(w) => w.reset_kv_cache(),
            Self::Normal(w) => w.reset_kv_cache(),
        }
    }
}

/// Pure-Rust local Whisper engine backed by Hugging Face Candle.
///
/// Supports both quantized GGUF models (`large-v3-turbo-q4`, `tiny-en-q8`, etc.)
/// and Safetensors models (`base-en`, `small-en`) with zero C/C++/LLVM build dependencies.
pub struct CandleWhisperEngine {
    model: WhisperModelBackend,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
    device: Device,
    backend_label: String,
    multilingual: bool,
    language: String,
    adaptive_window: bool,
    sot_token: u32,
    eot_token: u32,
    transcribe_token: Option<u32>,
    no_timestamps_token: u32,
    start_of_prev_token: Option<u32>,
    no_speech_tokens: Vec<u32>,
    suppress_mask: Vec<bool>,
}

impl CandleWhisperEngine {
    pub fn load(
        paths: &LocalModelPaths,
        language: &str,
        threads: Option<usize>,
        adaptive_window: bool,
    ) -> Result<Self> {
        if !paths.exists_all() {
            bail!(
                "model '{}' is not downloaded at {}; run `voxsh init --model {}` first",
                paths.spec.alias,
                paths.dir.display(),
                paths.spec.alias
            );
        }

        if let Some(t) = threads {
            if t > 0 {
                std::env::set_var("RAYON_NUM_THREADS", t.to_string());
            }
        }

        let (device, backend_label) = select_compute_device();

        let config_str = fs::read_to_string(&paths.config_path).with_context(|| {
            format!(
                "failed to read Whisper config at {}",
                paths.config_path.display()
            )
        })?;
        let whisper_cfg: WhisperConfig = serde_json::from_str(&config_str).with_context(|| {
            format!(
                "failed to parse Whisper config JSON at {}",
                paths.config_path.display()
            )
        })?;

        let tokenizer = Tokenizer::from_file(&paths.tokenizer_path).map_err(|e| {
            anyhow!(
                "failed to load Whisper tokenizer from {}: {e}",
                paths.tokenizer_path.display()
            )
        })?;

        let model = match paths.spec.format {
            ModelFormat::Gguf => {
                let vb = m::quantized_model::VarBuilder::from_gguf(&paths.weights_path, &device)
                    .with_context(|| {
                        format!(
                            "failed to load GGUF model weights from {}",
                            paths.weights_path.display()
                        )
                    })?;
                WhisperModelBackend::Quantized(
                    m::quantized_model::Whisper::load(&vb, whisper_cfg.clone())
                        .context("failed to instantiate quantized Whisper model")?,
                )
            }
            ModelFormat::Safetensors => {
                let vb = unsafe {
                    candle_nn::VarBuilder::from_mmaped_safetensors(
                        &[&paths.weights_path],
                        m::DTYPE,
                        &device,
                    )
                    .with_context(|| {
                        format!(
                            "failed to memory-map safetensors weights from {}",
                            paths.weights_path.display()
                        )
                    })?
                };
                WhisperModelBackend::Normal(
                    m::model::Whisper::load(&vb, whisper_cfg.clone())
                        .context("failed to instantiate Whisper safetensors model")?,
                )
            }
        };

        let mel_filters = build_slaney_mel_filters(whisper_cfg.num_mel_bins);

        let sot_token = token_id(&tokenizer, m::SOT_TOKEN)?;
        let eot_token = token_id(&tokenizer, m::EOT_TOKEN)?;
        let transcribe_token = tokenizer.token_to_id(m::TRANSCRIBE_TOKEN);
        let no_timestamps_token = token_id(&tokenizer, m::NO_TIMESTAMPS_TOKEN)?;
        let start_of_prev_token = tokenizer.token_to_id("<|startofprev|>");
        let no_speech_tokens: Vec<u32> = m::NO_SPEECH_TOKENS
            .iter()
            .filter_map(|t| tokenizer.token_to_id(t))
            .collect();
        let timestamp_begin = tokenizer
            .token_to_id("<|0.00|>")
            .unwrap_or(no_timestamps_token + 1);

        let mut suppress_mask = vec![false; whisper_cfg.vocab_size];
        for &id in &whisper_cfg.suppress_tokens {
            if id != eot_token {
                if let Some(slot) = suppress_mask.get_mut(id as usize) {
                    *slot = true;
                }
            }
        }
        for special in [
            m::SOT_TOKEN,
            m::TRANSCRIBE_TOKEN,
            m::TRANSLATE_TOKEN,
            m::NO_TIMESTAMPS_TOKEN,
            "<|startofprev|>",
            "<|startoflm|>",
            "<|nospeech|>",
            "<|nocaptions|>",
        ] {
            if let Some(id) = tokenizer.token_to_id(special) {
                if id != eot_token {
                    if let Some(slot) = suppress_mask.get_mut(id as usize) {
                        *slot = true;
                    }
                }
            }
        }
        for (id, slot) in suppress_mask
            .iter_mut()
            .enumerate()
            .skip(timestamp_begin as usize)
        {
            if id != eot_token as usize {
                *slot = true;
            }
        }

        Ok(Self {
            model,
            tokenizer,
            mel_filters,
            device,
            backend_label,
            multilingual: paths.spec.multilingual,
            language: language.trim().to_ascii_lowercase(),
            adaptive_window,
            sot_token,
            eot_token,
            transcribe_token,
            no_timestamps_token,
            start_of_prev_token,
            no_speech_tokens,
            suppress_mask,
        })
    }

    fn build_prefix_tokens(&self, initial_prompt: Option<&str>) -> Vec<u32> {
        let mut prefix = Vec::with_capacity(96);

        // Repo-aware vocabulary biasing via Whisper's <|startofprev|> conditioning window
        // Keep prompt concise (<= 36 tokens) so smaller multilingual models (base/small) stay well-calibrated.
        if let (Some(prev_tok), Some(prompt)) = (self.start_of_prev_token, initial_prompt) {
            let trimmed = prompt.trim();
            if !trimmed.is_empty() {
                if let Ok(enc) = self.tokenizer.encode(trimmed, false) {
                    let ids = enc.get_ids();
                    if !ids.is_empty() {
                        prefix.push(prev_tok);
                        let cap = ids.len().min(36);
                        prefix.extend_from_slice(&ids[..cap]);
                    }
                }
            }
        }

        prefix.push(self.sot_token);

        if self.multilingual {
            if !self.language.is_empty() && self.language != "auto" {
                let lang_tok = format!("<|{}|>", self.language);
                if let Some(id) = self.tokenizer.token_to_id(&lang_tok) {
                    prefix.push(id);
                }
            }
            if let Some(tr) = self.transcribe_token {
                prefix.push(tr);
            }
        }

        prefix.push(self.no_timestamps_token);
        prefix
    }

    fn decode_chunk(&mut self, mel_segment: &Tensor, prefix: &[u32]) -> Result<String> {
        self.model.reset_kv_cache();
        let audio_features = self
            .model
            .encoder_forward(mel_segment, true)
            .context("Whisper audio encoder forward pass failed")?;

        let max_target = self.model.config().max_target_positions;
        let max_new_tokens = (max_target.saturating_sub(prefix.len())).min(224);

        let mut tokens: Vec<u32> = prefix.to_vec();
        let mut generated: Vec<u32> = Vec::with_capacity(64);

        for step in 0..max_new_tokens {
            let seq_len = tokens.len();
            let input_ids = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let hidden = self
                .model
                .decoder_forward(&input_ids, &audio_features, step == 0)
                .context("Whisper text decoder forward pass failed")?;

            let last_hidden = hidden.i((..1, seq_len - 1..))?;
            let logits = self.model.decoder_final_linear(&last_hidden)?.i((0, 0))?;

            // Evaluate no-speech probability at the exact <|startoftranscript|> position
            // (matching openai/whisper decoding.py), not after <|notimestamps|>.
            if step == 0 && !self.no_speech_tokens.is_empty() {
                if let Some(sot_pos) = prefix.iter().rposition(|&id| id == self.sot_token) {
                    let sot_hidden = hidden.i((..1, sot_pos..sot_pos + 1))?;
                    let sot_logits = self.model.decoder_final_linear(&sot_hidden)?.i((0, 0))?;
                    let probs = softmax(&sot_logits, 0)?.to_vec1::<f32>()?;
                    let no_speech_prob: f32 = self
                        .no_speech_tokens
                        .iter()
                        .filter_map(|&id| probs.get(id as usize).copied())
                        .fold(0.0f32, f32::max);
                    if no_speech_prob > m::NO_SPEECH_THRESHOLD as f32 {
                        return Ok(String::new());
                    }
                }
            }

            let mut logits_vec = logits.to_vec1::<f32>()?;

            // Apply precomputed suppression mask (special/non-text/timestamp tokens; EOT preserved)
            for (slot, &suppressed) in logits_vec.iter_mut().zip(self.suppress_mask.iter()) {
                if suppressed {
                    *slot = f32::NEG_INFINITY;
                }
            }

            // Greedy argmax decoding (deterministic & fastest for sub-second CLI dictation)
            let next_token = logits_vec
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(self.eot_token);

            if next_token == self.eot_token {
                break;
            }

            tokens.push(next_token);
            generated.push(next_token);

            // Guard against both single-token and full-sentence Whisper hallucination loops
            if detect_and_trim_repetition(&mut generated) {
                break;
            }
        }

        let decoded = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|e| anyhow!("Whisper tokenizer decode failed: {e}"))?;
        Ok(decoded.trim().to_string())
    }
}

impl SttEngine for CandleWhisperEngine {
    fn backend_name(&self) -> &str {
        &self.backend_label
    }

    fn transcribe(
        &mut self,
        samples_16k: &[f32],
        initial_prompt: Option<&str>,
    ) -> Result<TranscriptResult> {
        let start = Instant::now();
        if samples_16k.is_empty() {
            return Ok(TranscriptResult {
                text: String::new(),
                inference_ms: 0,
                backend: self.backend_label.clone(),
            });
        }

        let cfg = self.model.config().clone();
        let mel_vec = whisper_audio::pcm_to_mel(&cfg, samples_16k, &self.mel_filters);
        let n_mels = cfg.num_mel_bins;
        let total_frames = mel_vec.len() / n_mels;

        // Calculate actual content frames (100 frames per second at 16kHz / hop 160)
        let content_frames = samples_16k.len().div_ceil(m::HOP_LENGTH).max(1);
        let mel_full = Tensor::from_vec(mel_vec, (1, n_mels, total_frames), &self.device)?;

        let prefix = self.build_prefix_tokens(initial_prompt);
        let mut segments = Vec::new();
        let mut seek = 0usize;

        while seek < content_frames {
            let remaining = content_frames.saturating_sub(seek);
            let window_frames = if self.adaptive_window && remaining < m::N_FRAMES - 400 {
                compute_adaptive_window_frames(remaining)
            } else {
                m::N_FRAMES
            };

            let avail = total_frames.saturating_sub(seek);
            let take = window_frames.min(avail);
            let segment = if take == window_frames {
                mel_full.narrow(2, seek, window_frames)?
            } else {
                let partial = mel_full.narrow(2, seek, take)?;
                let pad_frames = window_frames - take;
                let zeros = Tensor::zeros((1, n_mels, pad_frames), m::DTYPE, &self.device)?;
                Tensor::cat(&[&partial, &zeros], 2)?
            };

            let piece = self.decode_chunk(&segment, &prefix)?;
            if !piece.is_empty() {
                segments.push(piece);
            }
            seek += window_frames;
        }

        Ok(TranscriptResult {
            text: segments.join(" ").trim().to_string(),
            inference_ms: start.elapsed().as_millis(),
            backend: self.backend_label.clone(),
        })
    }
}

fn token_id(tokenizer: &Tokenizer, token: &str) -> Result<u32> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| anyhow!("required Whisper special token '{token}' missing from tokenizer"))
}

/// Choose a trimmed Whisper mel frame count for short clips (at least 800 frames = 8s with
/// >= 3s trailing silence padding, aligned to multiples of 200 frames, capped at 3000).
pub fn compute_adaptive_window_frames(content_frames: usize) -> usize {
    let padded = (content_frames + 300).max(800);
    let aligned = padded.div_ceil(200) * 200;
    aligned.min(m::N_FRAMES)
}

/// Detect repeating token loops (periods 1..=24, covering single-token stutters through
/// repeated full sentences) and trim the duplicate tail so clean output is preserved.
fn detect_and_trim_repetition(tokens: &mut Vec<u32>) -> bool {
    let n = tokens.len();
    if n < 6 {
        return false;
    }

    // Period 1..=3: require 4 consecutive repeats to avoid false positives on valid code/prose
    for period in 1..=3 {
        let need = period * 4;
        if n >= need {
            let pat = &tokens[n - period..n];
            if (1..4).all(|k| &tokens[n - (k + 1) * period..n - k * period] == pat) {
                tokens.truncate(n - period * 3);
                return true;
            }
        }
    }

    // Period 4..=24: 2 identical consecutive phrases (e.g. a repeated Whisper sentence)
    for period in 4..=24 {
        let need = period * 2;
        if n >= need && tokens[n - period..n] == tokens[n - need..n - period] {
            tokens.truncate(n - period);
            return true;
        }
    }

    false
}

/// Compute Whisper's exact Slaney-normalized mel filterbank matrix (`num_mel_bins x 201`),
/// matching `librosa.filters.mel(sr=16000, n_fft=400, n_mels=num_mel_bins, norm='slaney')`.
///
/// Works for both 80-bin models (`tiny`, `base`, `small`, `medium`) and 128-bin models
/// (`large-v3`, `large-v3-turbo`) with zero bundled binary assets.
pub fn build_slaney_mel_filters(num_mel_bins: usize) -> Vec<f32> {
    let n_fft_bins = 1 + m::N_FFT / 2; // 201
    let sample_rate = m::SAMPLE_RATE as f64;
    let f_min = 0.0f64;
    let f_max = sample_rate / 2.0; // 8000 Hz

    let hz_to_mel = |freq: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp; // 15.0
        let logstep = 6.4f64.ln() / 27.0;
        if freq >= min_log_hz {
            min_log_mel + (freq / min_log_hz).ln() / logstep
        } else {
            freq / f_sp
        }
    };

    let mel_to_hz = |mel: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = 6.4f64.ln() / 27.0;
        if mel >= min_log_mel {
            min_log_hz * (logstep * (mel - min_log_mel)).exp()
        } else {
            f_sp * mel
        }
    };

    let min_mel = hz_to_mel(f_min);
    let max_mel = hz_to_mel(f_max);
    let mel_pts = num_mel_bins + 2;
    let mel_f: Vec<f64> = (0..mel_pts)
        .map(|i| {
            let frac = i as f64 / (mel_pts - 1) as f64;
            mel_to_hz(min_mel + frac * (max_mel - min_mel))
        })
        .collect();

    let fft_freqs: Vec<f64> = (0..n_fft_bins)
        .map(|k| k as f64 * f_max / (n_fft_bins - 1) as f64)
        .collect();

    let mut weights = vec![0.0f32; num_mel_bins * n_fft_bins];
    for m_idx in 0..num_mel_bins {
        let f_left = mel_f[m_idx];
        let f_center = mel_f[m_idx + 1];
        let f_right = mel_f[m_idx + 2];
        let enorm = 2.0 / (f_right - f_left);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left);
            let upper = (f_right - freq) / (f_right - f_center);
            let tri = lower.min(upper).max(0.0);
            weights[m_idx * n_fft_bins + k] = (tri * enorm) as f32;
        }
    }

    weights
}

/// Select the best compiled compute backend at runtime.
pub fn select_compute_device() -> (Device, String) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, "CUDA (GPU 0)".to_string());
        }
    }

    #[cfg(feature = "metal")]
    {
        if let Ok(dev) = Device::new_metal(0) {
            return (dev, "Metal (Apple GPU)".to_string());
        }
    }

    let cpu_label = if cfg!(feature = "accelerate") {
        "CPU (Apple Accelerate)"
    } else if cfg!(feature = "mkl") {
        "CPU (Intel MKL)"
    } else {
        "CPU (Candle Pure Rust)"
    };
    (Device::Cpu, cpu_label.to_string())
}

/// Inspect compiled backends and probe system GPU availability for `voxsh doctor`.
pub fn diagnose_compute() -> ComputeDiagnostics {
    let (_, active_backend) = select_compute_device();

    let mut compiled_features = Vec::new();
    if cfg!(feature = "cuda") {
        compiled_features.push("cuda");
    }
    if cfg!(feature = "metal") {
        compiled_features.push("metal");
    }
    if cfg!(feature = "accelerate") {
        compiled_features.push("accelerate");
    }
    if cfg!(feature = "mkl") {
        compiled_features.push("mkl");
    }
    if compiled_features.is_empty() {
        compiled_features.push("cpu-default");
    }

    let mut detected_gpus = Vec::new();

    // Probe NVIDIA GPU via nvidia-smi
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
        .output()
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let l = line.trim();
                if !l.is_empty() {
                    detected_gpus.push(format!("NVIDIA CUDA-capable: {l}"));
                }
            }
        }
    }

    // Probe Vulkan runtime presence
    if std::env::var_os("VULKAN_SDK").is_some()
        || Path::new("C:\\Windows\\System32\\vulkan-1.dll").exists()
        || Path::new("/usr/lib/libvulkan.so.1").exists()
        || Path::new("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists()
    {
        detected_gpus.push("Vulkan runtime detected".to_string());
    }

    // Apple Silicon / macOS Metal
    if cfg!(target_os = "macos") {
        detected_gpus.push("macOS Metal GPU available".to_string());
    }

    let acceleration_hint = if !cfg!(feature = "cuda")
        && detected_gpus.iter().any(|g| g.starts_with("NVIDIA"))
    {
        Some("NVIDIA GPU detected: rebuild with `cargo build --release --features cuda` for GPU acceleration".to_string())
    } else if cfg!(target_os = "macos") && !cfg!(feature = "metal") {
        Some("macOS detected: rebuild with `cargo build --release --features metal` for Metal GPU acceleration".to_string())
    } else {
        None
    };

    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    ComputeDiagnostics {
        active_backend,
        compiled_features,
        detected_gpus,
        cpu_threads,
        acceleration_hint,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_80_and_128_slaney_mel_filters() {
        for bins in [80usize, 128usize] {
            let filters = build_slaney_mel_filters(bins);
            assert_eq!(filters.len(), bins * 201);
            assert!(filters.iter().all(|v| v.is_finite() && *v >= 0.0));
            // Every mel band should have positive energy across FFT bins
            for band in 0..bins {
                let row_sum: f32 = filters[band * 201..(band + 1) * 201].iter().sum();
                assert!(row_sum > 0.0, "mel band {band} (bins={bins}) had zero sum");
            }
        }
    }

    #[test]
    fn detects_and_trims_token_and_sentence_repetition_loops() {
        let mut short = vec![1, 2, 3, 4, 5];
        assert!(!detect_and_trim_repetition(&mut short));

        let mut stutter = vec![1, 2, 9, 9, 9, 9];
        assert!(detect_and_trim_repetition(&mut stutter));
        assert_eq!(stutter, vec![1, 2, 9]);

        let mut sentence = vec![10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        assert!(detect_and_trim_repetition(&mut sentence));
        assert_eq!(sentence, vec![10, 20, 30, 40, 50]);
    }

    #[test]
    fn adaptive_window_frames_bounds_and_alignment() {
        assert_eq!(compute_adaptive_window_frames(150), 800);
        assert_eq!(compute_adaptive_window_frames(450), 800);
        assert_eq!(compute_adaptive_window_frames(650), 1000);
        assert_eq!(compute_adaptive_window_frames(2900), 3000);
        assert_eq!(compute_adaptive_window_frames(5000), 3000);
    }
}
