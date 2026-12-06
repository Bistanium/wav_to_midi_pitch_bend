use std::fs::File;
use std::path::Path;
use std::sync::LazyLock;

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::common::Tier;
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia_opus::OpusDecoder;

type AudioData = (Vec<f64>, Option<Vec<f64>>, u32);

/// symphonia標準のコーデック+Opusを登録したレジストリ。初回アクセス時に一度だけ生成される。
static CODEC_REGISTRY: LazyLock<CodecRegistry> = LazyLock::new(|| {
    let mut registry = CodecRegistry::new();
    symphonia::default::register_enabled_codecs(&mut registry);
    // Fallback: 将来symphonia本体がOpusに対応した場合は、そちらが優先される
    registry.register_audio_decoder_at_tier::<OpusDecoder>(Tier::Fallback);
    registry
});

pub fn load_audio<P: AsRef<Path>>(path: P) -> Result<AudioData, Error> {
    let path = path.as_ref();

    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    // フォーマット判定
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe().probe(
        &hint,
        mss,
        FormatOptions::default(),
        MetadataOptions::default(),
    )?;

    // 既定の音声トラックを選ぶ
    let track = format
        .default_track(TrackType::Audio)
        .ok_or(Error::Unsupported("No audio track found"))?;
    let track_id = track.id;

    // 音声用パラメータのみ得る
    let audio_params = track
        .codec_params
        .as_ref()
        .ok_or(Error::Unsupported("Codec parameters missing"))?
        .audio()
        .ok_or(Error::Unsupported("Not an audio track"))?;

    // get_codecs() ではなく、Opusを足した自前レジストリから生成する
    let mut decoder =
        CODEC_REGISTRY.make_audio_decoder(audio_params, &AudioDecoderOptions::default())?;

    // 全パケットをデコードし、インターリーブ順に得る
    let mut samples: Vec<f64> = Vec::new();
    let mut scratch: Vec<f64> = Vec::new();
    let mut format_info: Option<(u32, usize)> = None; // (sample_rate, channels)

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(Error::ResetRequired) => break,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = audio_buf.spec();
                let current = (spec.rate(), spec.channels().count());

                match format_info {
                    None => format_info = Some(current),
                    Some(prev) if prev != current => {
                        return Err(Error::Unsupported("Audio format changed mid-stream"));
                    }
                    _ => {}
                }

                scratch.resize(audio_buf.samples_interleaved(), 0.0);
                audio_buf.copy_to_slice_interleaved(&mut scratch);
                samples.extend_from_slice(&scratch);
            }
            Err(Error::DecodeError(_)) | Err(Error::IoError(_)) => continue,
            Err(e) => return Err(e),
        }
    }

    let (sample_rate, channels) =
        format_info.ok_or(Error::DecodeError("No audio frames decoded"))?;

    match channels {
        1 => Ok((samples, None, sample_rate)),
        2 => {
            let mut left = Vec::with_capacity(samples.len() / 2);
            let mut right = Vec::with_capacity(samples.len() / 2);
            for frame in samples.chunks_exact(2) {
                left.push(frame[0]);
                right.push(frame[1]);
            }
            Ok((left, Some(right), sample_rate))
        }
        _ => Err(Error::Unsupported("Only mono or stereo audio is supported")),
    }
}
