mod modules;

use crate::modules::file::{add_disable_pitch_bend, generate_output_path, select};
use crate::modules::load_audio::load_audio;
use crate::modules::math::{get_mono, normlize};
use crate::modules::midi_from_wav::midi_from_wav;
use crate::modules::settings::Settings;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 設定ファイル
    let settings = Settings::load("settings.txt");

    // ファイル選択
    let (input_path, output_path) = select()?;
    let base_path = add_disable_pitch_bend(&input_path, settings);
    let output_path = generate_output_path(&base_path, output_path.as_deref(), "mid")?;

    println!("Output path: {}", output_path.display());

    // WAV読み込み
    let (left, right, sample_rate) = load_audio(input_path)?;
    let (left, right) = normlize(left, right);
    let mono = get_mono(left, right);

    // WAVをMIDIに変換して書き出す
    midi_from_wav(mono, sample_rate, output_path, settings);

    Ok(())
}
