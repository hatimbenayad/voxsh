use crate::config::{AudioConfig, VadConfig};
use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use rustvani_vad::{SileroVad, SAMPLES_PER_WINDOW};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// Whisper and Silero VAD both operate at 16 kHz mono PCM.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

#[derive(Debug, Clone)]
pub struct InputDeviceInfo {
    pub name: String,
    pub default_sample_rate: u32,
    pub channels: u16,
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct CaptureResult {
    pub samples_16k: Vec<f32>,
    pub duration_secs: f32,
    pub stop_reason: StopReason,
    pub speech_detected: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    VadEndOfSpeech,
    MaxDuration,
    ManualEnter,
    ManualInterrupt,
}

impl std::fmt::Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StopReason::VadEndOfSpeech => write!(f, "silence detected"),
            StopReason::MaxDuration => write!(f, "max duration reached"),
            StopReason::ManualEnter => write!(f, "stopped with Enter"),
            StopReason::ManualInterrupt => write!(f, "interrupted"),
        }
    }
}

/// Enumerate available audio input devices via `cpal`.
pub fn list_input_devices() -> Result<Vec<InputDeviceInfo>> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok())
        .map(|d| d.name().to_string());

    let mut devices = Vec::new();
    let iter = host
        .input_devices()
        .context("failed to enumerate audio input devices")?;

    for dev in iter {
        let name = dev
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "<unknown device>".to_string());
        let (rate, channels) = dev
            .default_input_config()
            .map(|cfg| (cfg.sample_rate(), cfg.channels()))
            .unwrap_or((0, 0));
        let is_default = default_name.as_deref() == Some(name.as_str());
        devices.push(InputDeviceInfo {
            name,
            default_sample_rate: rate,
            channels,
            is_default,
        });
    }

    Ok(devices)
}

/// Verify that the bundled Silero VAD v5 engine initializes cleanly.
pub fn check_vad_ready() -> Result<()> {
    let vad = SileroVad::new().map_err(|e| anyhow!("failed to initialize Silero VAD: {e}"))?;
    let silence = vec![0u8; SAMPLES_PER_WINDOW * 2];
    let _ = vad
        .infer(&silence)
        .map_err(|e| anyhow!("Silero VAD self-test failed: {e}"))?;
    Ok(())
}

/// Select the preferred input device by optional case-insensitive substring, or default mic.
fn select_input_device(device_filter: Option<&str>) -> Result<(cpal::Device, String)> {
    let host = cpal::default_host();

    if let Some(filter) = device_filter.filter(|s| !s.trim().is_empty()) {
        let needle = filter.to_ascii_lowercase();
        for dev in host
            .input_devices()
            .context("failed to enumerate audio input devices")?
        {
            if let Ok(desc) = dev.description() {
                let name = desc.name().to_string();
                if name.to_ascii_lowercase().contains(&needle) {
                    return Ok((dev, name));
                }
            }
        }
        bail!(
            "no audio input device matching '{filter}' found; run `voxsh doctor` to list available microphones"
        );
    }

    let dev = host
        .default_input_device()
        .context("no default microphone found; check OS audio permissions or run `voxsh doctor`")?;
    let name = dev
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "default microphone".to_string());
    Ok((dev, name))
}

#[derive(Debug, Clone)]
pub struct MicCalibration {
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_secs: f32,
    pub avg_rms: f32,
    pub peak_rms: f32,
    pub max_vad_prob: f32,
    pub speech_frames: usize,
    pub total_frames: usize,
    pub recommended_min_rms: f32,
}

/// Record a brief sample from the microphone and report RMS noise floor & Silero VAD stats.
pub fn calibrate_microphone(device_filter: Option<&str>, seconds: u64) -> Result<MicCalibration> {
    let secs = seconds.clamp(1, 10);
    let (device, device_name) = select_input_device(device_filter)?;
    let supported_cfg = device
        .default_input_config()
        .context("failed to query default input stream configuration")?;

    let input_rate = supported_cfg.sample_rate();
    let channels = supported_cfg.channels();
    let sample_format = supported_cfg.sample_format();

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let err_fn = |err: cpal::Error| {
        eprintln!("[voxsh] audio stream warning: {err}");
    };
    let stream_cfg: cpal::StreamConfig = supported_cfg.into();
    let stream = match sample_format {
        SampleFormat::F32 => {
            build_mono_stream::<f32>(&device, stream_cfg, channels as usize, tx, err_fn)?
        }
        SampleFormat::I16 => {
            build_mono_stream::<i16>(&device, stream_cfg, channels as usize, tx, err_fn)?
        }
        SampleFormat::I32 => {
            build_mono_stream::<i32>(&device, stream_cfg, channels as usize, tx, err_fn)?
        }
        SampleFormat::U16 => {
            build_mono_stream::<u16>(&device, stream_cfg, channels as usize, tx, err_fn)?
        }
        SampleFormat::I8 => {
            build_mono_stream::<i8>(&device, stream_cfg, channels as usize, tx, err_fn)?
        }
        SampleFormat::U8 => {
            build_mono_stream::<u8>(&device, stream_cfg, channels as usize, tx, err_fn)?
        }
        other => bail!("unsupported audio input sample format: {other:?}"),
    };

    let vad = SileroVad::new().map_err(|e| anyhow!("failed to initialize Silero VAD: {e}"))?;
    let mut resampler = StreamingResampler::new(input_rate, TARGET_SAMPLE_RATE)?;
    let mut samples_16k = Vec::with_capacity((TARGET_SAMPLE_RATE as usize) * (secs as usize + 1));

    stream.play().context("failed to start mic test stream")?;
    let start = Instant::now();
    let target = Duration::from_secs(secs);

    while start.elapsed() < target {
        if let Ok(chunk) = rx.recv_timeout(Duration::from_millis(25)) {
            samples_16k.extend(resampler.push(&chunk)?);
        }
    }
    drop(stream);
    samples_16k.extend(resampler.flush());

    let mut rms_sum = 0.0f32;
    let mut peak_rms = 0.0f32;
    let mut max_vad_prob = 0.0f32;
    let mut speech_frames = 0usize;
    let mut total_frames = 0usize;

    for win in samples_16k.as_chunks::<SAMPLES_PER_WINDOW>().0 {
        total_frames += 1;
        let rms = frame_rms(win);
        rms_sum += rms;
        if rms > peak_rms {
            peak_rms = rms;
        }
        let bytes = f32_frame_to_i16_le(win);
        let prob = vad.infer(&bytes).unwrap_or(0.0);
        if prob > max_vad_prob {
            max_vad_prob = prob;
        }
        if prob >= 0.5 {
            speech_frames += 1;
        }
    }

    let avg_rms = if total_frames > 0 {
        rms_sum / total_frames as f32
    } else {
        0.0
    };
    let recommended_min_rms = (avg_rms * 1.5).clamp(0.003, 0.05);

    Ok(MicCalibration {
        device_name,
        sample_rate: input_rate,
        channels,
        duration_secs: samples_16k.len() as f32 / TARGET_SAMPLE_RATE as f32,
        avg_rms,
        peak_rms,
        max_vad_prob,
        speech_frames,
        total_frames,
        recommended_min_rms,
    })
}

/// Capture microphone audio, downmix to mono, resample to 16 kHz `f32`, and stop on
/// Silero VAD end-of-speech, manual Enter/Ctrl+C, or `max_seconds`.
///
/// All live feedback is written strictly to `stderr`.
pub fn capture_audio(
    audio_cfg: &AudioConfig,
    vad_cfg: &VadConfig,
    device_override: Option<&str>,
    max_seconds_override: Option<u64>,
    beep_override: bool,
) -> Result<CaptureResult> {
    let filter = device_override.or(audio_cfg.device.as_deref());
    let (device, device_name) = select_input_device(filter)?;
    let supported_cfg = device
        .default_input_config()
        .context("failed to query default input stream configuration")?;

    let input_rate = supported_cfg.sample_rate();
    let channels = supported_cfg.channels() as usize;
    let sample_format = supported_cfg.sample_format();
    let max_seconds = max_seconds_override.unwrap_or(audio_cfg.max_seconds).max(1);

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let err_fn = |err: cpal::Error| {
        eprintln!("\r\x1b[2K[voxsh] audio stream warning: {err}");
    };

    let stream_cfg: cpal::StreamConfig = supported_cfg.into();
    let stream = match sample_format {
        SampleFormat::F32 => build_mono_stream::<f32>(&device, stream_cfg, channels, tx, err_fn)?,
        SampleFormat::I16 => build_mono_stream::<i16>(&device, stream_cfg, channels, tx, err_fn)?,
        SampleFormat::I32 => build_mono_stream::<i32>(&device, stream_cfg, channels, tx, err_fn)?,
        SampleFormat::U16 => build_mono_stream::<u16>(&device, stream_cfg, channels, tx, err_fn)?,
        SampleFormat::I8 => build_mono_stream::<i8>(&device, stream_cfg, channels, tx, err_fn)?,
        SampleFormat::U8 => build_mono_stream::<u8>(&device, stream_cfg, channels, tx, err_fn)?,
        other => bail!("unsupported audio input sample format: {other:?}"),
    };

    // Setup graceful stop signals (Ctrl+C and Enter when stdin is a TTY)
    let interrupt_flag = Arc::new(AtomicBool::new(false));
    let enter_flag = Arc::new(AtomicBool::new(false));

    {
        let flag = Arc::clone(&interrupt_flag);
        let _ = ctrlc::set_handler(move || {
            flag.store(true, Ordering::SeqCst);
        });
    }

    if io::stdin().is_terminal() {
        let flag = Arc::clone(&enter_flag);
        std::thread::spawn(move || {
            let mut line = String::new();
            if io::stdin().read_line(&mut line).is_ok() {
                flag.store(true, Ordering::SeqCst);
            }
        });
    }

    let vad = if vad_cfg.enabled {
        Some(SileroVad::new().map_err(|e| anyhow!("failed to initialize Silero VAD: {e}"))?)
    } else {
        None
    };

    let mut resampler = StreamingResampler::new(input_rate, TARGET_SAMPLE_RATE)?;
    let mut pending_16k: VecDeque<f32> = VecDeque::new();
    let pre_roll_samples = ((vad_cfg.pre_roll_ms as usize) * (TARGET_SAMPLE_RATE as usize)) / 1000;
    let mut pre_roll: VecDeque<f32> =
        VecDeque::with_capacity(pre_roll_samples + SAMPLES_PER_WINDOW);
    let mut recorded: Vec<f32> = Vec::with_capacity((TARGET_SAMPLE_RATE as usize) * 8);

    let window_ms = (SAMPLES_PER_WINDOW as u64 * 1000) / (TARGET_SAMPLE_RATE as u64); // 32 ms
    let mut speech_ms: u64 = 0;
    let mut trailing_silence_ms: u64 = 0;
    let mut speech_started = false;
    let mut stop_reason = StopReason::MaxDuration;

    stream
        .play()
        .context("failed to start audio capture stream")?;

    let start = Instant::now();
    let mut last_status = Instant::now() - Duration::from_secs(1);
    let emit_beep = beep_override || audio_cfg.beep;

    if emit_beep {
        eprint!("\x07");
    }
    eprint!(
        "\r\x1b[2K[voxsh] listening on '{}' (speak now; Enter/Ctrl+C to stop)...",
        truncate_label(&device_name, 36)
    );
    let _ = io::stderr().flush();

    loop {
        if interrupt_flag.load(Ordering::SeqCst) {
            stop_reason = StopReason::ManualInterrupt;
            break;
        }
        if enter_flag.load(Ordering::SeqCst) {
            stop_reason = StopReason::ManualEnter;
            break;
        }
        let elapsed = start.elapsed();
        if elapsed >= Duration::from_secs(max_seconds) {
            stop_reason = StopReason::MaxDuration;
            break;
        }

        match rx.recv_timeout(Duration::from_millis(25)) {
            Ok(mono_chunk) => {
                let resampled = resampler.push(&mono_chunk)?;
                pending_16k.extend(resampled);

                while pending_16k.len() >= SAMPLES_PER_WINDOW {
                    let mut frame = [0.0f32; SAMPLES_PER_WINDOW];
                    for slot in &mut frame {
                        *slot = pending_16k.pop_front().unwrap_or(0.0);
                    }

                    if let Some(ref silero) = vad {
                        let rms = frame_rms(&frame);
                        let prob = if rms >= vad_cfg.min_rms {
                            let bytes = f32_frame_to_i16_le(&frame);
                            silero.infer(&bytes).unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        let is_speech = prob >= vad_cfg.threshold;

                        if !speech_started {
                            for &s in &frame {
                                if pre_roll.len() >= pre_roll_samples {
                                    pre_roll.pop_front();
                                }
                                pre_roll.push_back(s);
                            }

                            if is_speech {
                                speech_ms += window_ms;
                                if speech_ms >= vad_cfg.min_speech_ms {
                                    speech_started = true;
                                    trailing_silence_ms = 0;
                                    recorded.extend(pre_roll.drain(..));
                                }
                            } else {
                                speech_ms = 0;
                            }
                        } else {
                            recorded.extend_from_slice(&frame);
                            if is_speech {
                                speech_ms += window_ms;
                                trailing_silence_ms = 0;
                            } else {
                                trailing_silence_ms += window_ms;
                                if trailing_silence_ms >= vad_cfg.silence_ms {
                                    stop_reason = StopReason::VadEndOfSpeech;
                                    break;
                                }
                            }
                        }
                    } else {
                        speech_started = true;
                        recorded.extend_from_slice(&frame);
                    }
                }

                if stop_reason == StopReason::VadEndOfSpeech {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        if last_status.elapsed() >= Duration::from_millis(120) {
            let state_label = if speech_started {
                if trailing_silence_ms > 200 {
                    "trailing silence"
                } else {
                    "speech"
                }
            } else {
                "waiting for speech"
            };
            eprint!(
                "\r\x1b[2K[voxsh] listening ({:.1}s / {}s | {})",
                elapsed.as_secs_f32(),
                max_seconds,
                state_label
            );
            let _ = io::stderr().flush();
            last_status = Instant::now();
        }
    }

    drop(stream);

    if emit_beep {
        eprint!("\x07");
        let _ = io::stderr().flush();
    }

    // Flush any remaining buffered samples if speech was captured
    if speech_started {
        let tail = resampler.flush();
        recorded.extend(pending_16k);
        recorded.extend(tail);
    } else if !vad_cfg.enabled || stop_reason == StopReason::ManualEnter {
        // User manually pressed Enter before VAD crossed min_speech_ms; keep pre-roll if non-empty
        if !pre_roll.is_empty() {
            recorded.extend(pre_roll);
            recorded.extend(pending_16k);
        }
    }

    let duration_secs = recorded.len() as f32 / TARGET_SAMPLE_RATE as f32;
    Ok(CaptureResult {
        samples_16k: recorded,
        duration_secs,
        stop_reason,
        speech_detected: speech_started,
    })
}

fn build_mono_stream<T>(
    device: &cpal::Device,
    stream_cfg: cpal::StreamConfig,
    channels: usize,
    tx: mpsc::Sender<Vec<f32>>,
    err_fn: impl FnMut(cpal::Error) + Send + 'static,
) -> Result<cpal::Stream>
where
    T: Sample + cpal::SizedSample,
    f32: FromSample<T>,
{
    let ch = channels.max(1);
    let stream = device.build_input_stream(
        stream_cfg,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let mut mono = Vec::with_capacity(data.len() / ch + 1);
            if ch == 1 {
                for &s in data {
                    mono.push(f32::from_sample(s));
                }
            } else {
                for frame in data.chunks_exact(ch) {
                    let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
                    mono.push(sum / ch as f32);
                }
            }
            let _ = tx.send(mono);
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}

/// Real-time streaming mono resampler backed by `rubato::Fft` with exact linear fallback
/// for trailing partial blocks.
pub struct StreamingResampler {
    input_rate: u32,
    output_rate: u32,
    chunk_size: usize,
    fft: Option<Fft<f32>>,
    buf: Vec<f32>,
}

impl StreamingResampler {
    pub fn new(input_rate: u32, output_rate: u32) -> Result<Self> {
        if input_rate == 0 || output_rate == 0 {
            bail!("invalid sample rate: {input_rate} -> {output_rate}");
        }
        if input_rate == output_rate {
            return Ok(Self {
                input_rate,
                output_rate,
                chunk_size: 1024,
                fft: None,
                buf: Vec::new(),
            });
        }

        let chunk_size = 1024usize;
        let fft = Fft::<f32>::new(
            input_rate as usize,
            output_rate as usize,
            chunk_size,
            1,
            FixedSync::Input,
        )
        .ok();

        Ok(Self {
            input_rate,
            output_rate,
            chunk_size,
            fft,
            buf: Vec::with_capacity(chunk_size * 2),
        })
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        if self.input_rate == self.output_rate {
            return Ok(samples.to_vec());
        }

        self.buf.extend_from_slice(samples);
        let mut out = Vec::new();

        if let Some(ref mut fft) = self.fft {
            while self.buf.len() >= fft.input_frames_next() {
                let need = fft.input_frames_next();
                let chunk: Vec<f32> = self.buf.drain(..need).collect();
                let adapter = InterleavedSlice::new(&chunk, 1, need)
                    .map_err(|e| anyhow!("resampler input adapter error: {e}"))?;
                let res = fft
                    .process(&adapter, None)
                    .map_err(|e| anyhow!("resampler error: {e}"))?;
                out.extend_from_slice(&res.take_data());
            }
        } else if self.buf.len() >= self.chunk_size {
            let chunk = std::mem::take(&mut self.buf);
            out.extend(linear_resample(&chunk, self.input_rate, self.output_rate));
        }

        Ok(out)
    }

    pub fn flush(&mut self) -> Vec<f32> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let leftover = std::mem::take(&mut self.buf);
        if self.input_rate == self.output_rate {
            leftover
        } else {
            linear_resample(&leftover, self.input_rate, self.output_rate)
        }
    }
}

/// Resample an in-memory mono `f32` buffer to 16 kHz.
pub fn resample_to_16k(samples: &[f32], input_rate: u32) -> Result<Vec<f32>> {
    if input_rate == TARGET_SAMPLE_RATE || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let mut r = StreamingResampler::new(input_rate, TARGET_SAMPLE_RATE)?;
    let mut out = r.push(samples)?;
    out.extend(r.flush());
    Ok(out)
}

fn linear_resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == to_rate {
        return samples.to_vec();
    }
    let ratio = from_rate as f64 / to_rate as f64;
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        let frac = (src_pos - idx as f64) as f32;
        let s0 = samples.get(idx).copied().unwrap_or(0.0);
        let s1 = samples.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// Load a standard RIFF/WAVE file (16-bit PCM or 32-bit IEEE float), downmix to mono,
/// and resample to 16 kHz `f32`.
pub fn load_wav_mono_16k(path: &Path) -> Result<Vec<f32>> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open WAV file at {}", path.display()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("{} is not a valid RIFF/WAVE file", path.display());
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let chunk_start = pos + 8;
        let chunk_end = (chunk_start + chunk_size).min(bytes.len());

        if chunk_id == b"fmt " && chunk_end - chunk_start >= 16 {
            let fmt = &bytes[chunk_start..chunk_end];
            audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[chunk_start..chunk_end]);
            break;
        }

        // Chunks are word-aligned (padded to even byte boundary)
        pos = chunk_start + chunk_size + (chunk_size % 2);
    }

    let data = data_slice.context("WAV file contains no 'data' chunk")?;
    if channels == 0 || sample_rate == 0 {
        bail!("WAV file missing valid 'fmt ' header");
    }

    let ch = channels as usize;
    let raw_interleaved: Vec<f32> = match (audio_format, bits_per_sample) {
        (1, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
            .collect(),
        (3, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        _ => bail!(
            "unsupported WAV encoding (format={audio_format}, bits_per_sample={bits_per_sample}); expected 16-bit PCM or 32-bit float"
        ),
    };

    let mono: Vec<f32> = if ch == 1 {
        raw_interleaved
    } else {
        raw_interleaved
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / ch as f32)
            .collect()
    };

    resample_to_16k(&mono, sample_rate)
}

pub fn frame_rms(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = frame.iter().map(|&x| x * x).sum();
    (sum_sq / frame.len() as f32).sqrt()
}

pub fn f32_frame_to_i16_le(frame: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame.len() * 2);
    for &s in frame {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_48khz_sine_to_16khz() {
        let input_rate = 48_000u32;
        let samples: Vec<f32> = (0..4800)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / input_rate as f32).sin())
            .collect();
        let out = resample_to_16k(&samples, input_rate).expect("resample must succeed");
        // 0.1s at 16kHz = ~1600 samples (allow small FFT filter latency tolerance)
        assert!(
            (out.len() as isize - 1600).abs() < 200,
            "unexpected resampled len: {}",
            out.len()
        );
    }

    #[test]
    fn silero_vad_self_test_runs_on_silence() {
        check_vad_ready().expect("bundled Silero VAD must initialize and run");
    }

    #[test]
    fn loads_16bit_pcm_wav_file() {
        let tmp = tempfile::tempdir().unwrap();
        let wav_path = tmp.path().join("tone.wav");

        let sample_rate = 16_000u32;
        let num_samples = 1600u32;
        let data_bytes = num_samples * 2;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let v = ((2.0 * std::f32::consts::PI * 440.0 * i as f32 / sample_rate as f32).sin()
                * 16000.0) as i16;
            buf.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&wav_path, &buf).unwrap();

        let loaded = load_wav_mono_16k(&wav_path).expect("WAV load must succeed");
        assert_eq!(loaded.len(), num_samples as usize);
        assert!(frame_rms(&loaded) > 0.2);
    }
}
