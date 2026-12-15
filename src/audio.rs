//! Audio decoding (symphonia) and resampling (rubato).

use std::path::Path;

use anyhow::{Context, Result};
use rubato::{FftFixedIn, Resampler};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Decode an audio file to mono f32 samples at its native sample rate.
pub fn load_audio(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .context("probing audio format")?;
    let track = format
        .default_track(TrackType::Audio)
        .context("no audio track")?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .context("no audio codec params")?;
    let sample_rate = params.sample_rate.unwrap_or(44100);
    let channels = params.channels.as_ref().map(|c| c.count()).unwrap_or(1);
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .context("creating decoder")?;
    let track_id = track.id;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut frames_per_channel = 0usize;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buf) => {
                let n = buf.samples_interleaved();
                let mut chunk = vec![0f32; n];
                buf.copy_to_slice_interleaved(&mut chunk);
                frames_per_channel += n / channels.max(1);
                interleaved.extend_from_slice(&chunk);
            }
            Err(Error::DecodeError(_)) => continue,
            Err(_) => break,
        }
    }
    let _ = frames_per_channel;

    // Downmix to mono.
    let channels = channels.max(1);
    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0f32;
        for c in 0..channels {
            acc += interleaved[f * channels + c];
        }
        mono.push(acc / channels as f32);
    }
    Ok((mono, sample_rate))
}

/// Resample mono audio with an FFT sinc resampler.
pub fn resample(input: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if from_rate == to_rate {
        return Ok(input.to_vec());
    }
    let chunk = 1024.max((from_rate as usize).min(8192));
    let mut resampler =
        FftFixedIn::<f32>::new(from_rate as usize, to_rate as usize, chunk, 2, 1)
            .context("creating resampler")?;
    let delay = resampler.output_delay();
    let mut output = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let end = (pos + chunk).min(input.len());
        let mut frame = input[pos..end].to_vec();
        if frame.len() < chunk {
            frame.resize(chunk, 0.0);
        }
        let resampled = resampler.process(&[frame], None).context("resampling")?;
        output.extend_from_slice(&resampled[0]);
        pos = end;
    }
    // Trim the resampler's initial delay and match the target length.
    let expected = (input.len() as u64 * to_rate as u64 + from_rate as u64 / 2) / from_rate as u64;
    let skip = delay.min(output.len());
    let mut result: Vec<f32> = output[skip..].to_vec();
    result.resize(expected as usize, 0.0);
    Ok(result)
}
