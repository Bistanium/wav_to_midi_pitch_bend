use std::path::Path;
use std::path::PathBuf;

use clap::{CommandFactory, FromArgMatches, Parser};
use rfd::FileDialog;

use crate::modules::settings::Settings;

const SUPPORTED_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "flac", "ogg", "opus", "m4a", "mp4", "aac", "aiff", "aif", "mkv", "webm",
];

#[derive(Parser)]
struct Args {
    #[arg(short, long, value_name = "PATH", help = "Input Audio file path")]
    input: String,

    #[arg(short, long, value_name = "PATH", help = "Output MIDI file path")]
    output: Option<String>,
}

pub fn select() -> Result<(PathBuf, Option<PathBuf>), Box<dyn std::error::Error>> {
    let arg_count = std::env::args_os().len();
    let (input_path, output_path) = if arg_count > 1 {
        let extensions = SUPPORTED_EXTENSIONS
            .iter()
            .map(|ext| format!(".{ext}"))
            .collect::<Vec<_>>()
            .join(", ");

        let mut cmd = Args::command();
        cmd = cmd.after_help(format!("Supported audio formats: {extensions}"));

        let args = Args::from_arg_matches(&cmd.get_matches())?;

        let input_path = PathBuf::from(args.input);
        let output_path = args.output.map(PathBuf::from);

        (input_path, output_path)
    } else {
        // exeをダブルクリックしたとき
        let file = FileDialog::new()
            .add_filter("Files", SUPPORTED_EXTENSIONS)
            .pick_file();

        let input_path = match file {
            Some(path) => path,
            // ウィンドウを閉じたとき
            None => std::process::exit(0),
        };

        (input_path, None)
    };

    // ファイルが存在するか
    if !input_path.exists() {
        return Err("指定されたファイルが見つかりません。".into());
    }

    let ext = input_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("<none>");
    // 大文字と小文字を区別しない
    if !SUPPORTED_EXTENSIONS
        .iter()
        .any(|e| ext.eq_ignore_ascii_case(e))
    {
        return Err(format!("{}: 対応していないファイル形式です。", ext).into());
    }

    Ok((input_path, output_path))
}

pub fn generate_output_path(
    base_path: &Path,
    output_path: Option<&Path>,
    output_ext: &str,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    // 拡張子を書き換える用
    let mut tmp_path = base_path.to_path_buf();
    tmp_path.set_extension(output_ext);

    // 出力ファイル名が指定されていればそれを使う
    let o_path = output_path.unwrap_or(tmp_path.as_path());

    let stem = o_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let ext = o_path.extension().and_then(|s| s.to_str()).unwrap_or("");

    if !ext.eq_ignore_ascii_case(output_ext) {
        return Err(format!("出力は{}形式にしてください。", output_ext).into());
    }

    let mut output_path = o_path.to_path_buf();
    // 名前に重複があれば (1),(2) のように名前を変えていく
    for i in 1..100 {
        // 同名のファイルがなければ抜ける
        if !output_path.exists() {
            break;
        }

        output_path.set_file_name(format!("{} ({}).{}", stem, i, ext));
    }

    Ok(output_path)
}

pub fn add_disable_pitch_bend(path: &Path, settings: Settings) -> PathBuf {
    // 拡張子抜きファイル名
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");

    let mut path_buf = path.to_path_buf();
    // ピッチベンドの有無
    if settings.disable_pitch_bend {
        path_buf.set_file_name(format!("{} {}.{}", stem, "[disable pitch bend]", ext));
    }

    path_buf
}
