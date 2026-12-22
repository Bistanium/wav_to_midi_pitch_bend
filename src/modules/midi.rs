use midly::{
    Format, Header, MetaMessage, MidiMessage, PitchBend, Smf, Timing, TrackEvent, TrackEventKind,
    num::{u4, u7, u15, u24, u28},
};
use std::path::Path;

use crate::modules::settings::Settings;

use super::math::get_max_value;
use super::midi_from_wav::Track;

enum Message {
    NoteOn,
    NoteOff,
    Pitchwheel,
}

#[derive(Clone, Copy)]
enum NoteState {
    Off,
    On,
}

pub struct Midi {
    tracks: Vec<Vec<TrackEvent<'static>>>,
    note_state: Vec<NoteState>,
    pitch_bend_values: Vec<i16>,
    number_of_tracks: usize,
    time: u32,
    normalize: f64,
    settings: Settings,
}

impl Midi {
    pub fn new(settings: Settings) -> Self {
        let number_of_tracks = settings.number_of_tracks;
        let mut tracks = vec![vec![]; number_of_tracks];

        // 拍子
        tracks[0].push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::TimeSignature(4, 2, 24, 8)),
        });
        // 240BPM
        // 6*10^7/BPM
        tracks[0].push(TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::new(250_000))),
        });

        // ピッチベンドの代替案
        // let fine_tuning_values = generate_fine_tuning_values(number_of_tracks);
        // for i in 0..number_of_tracks {
        //     tracks[i].extend(master_fine_tuning(i as u8, fine_tuning_values[i]));
        // }

        // 高域の値を用いて以下の式で計算可能
        // (1920.0 * hop_size as f64 / sr as f64).round() as u32
        let time = 12;

        Self {
            tracks,
            note_state: vec![NoteState::Off; 128 * number_of_tracks],
            pitch_bend_values: generate_bend_values(number_of_tracks),
            number_of_tracks,
            time,
            normalize: 1.0,
            settings,
        }
    }

    pub fn export<P: AsRef<Path>>(&mut self, path: P) -> Result<(), std::io::Error> {
        // 最後にnote_offメッセージがない可能性があるため
        self.next_time();
        for i in 0..self.number_of_tracks {
            let ch = if i < 9 { i } else { i + 1 };
            for j in 1..128 {
                self.note_off(ch, j);
            }
        }
        // MIDIトラック終了
        let event = TrackEvent {
            delta: u28::new(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        };
        for track in &mut self.tracks {
            track.push(event);
        }

        let smf = Smf {
            header: Header {
                format: Format::Parallel,
                // 時間の基準
                timing: Timing::Metrical(u15::new(480)),
            },
            tracks: self.tracks.clone(),
        };

        smf.save(path)
    }

    fn push(&mut self, message: Message, channel: usize, note: usize, velocity: u32, time: u32) {
        // 入力値チェック
        let channel = channel.clamp(0, 15);
        let note = note.clamp(0, 127) as u8;
        let velocity = velocity.clamp(0, 127) as u8;
        // 2^28-1
        let time = time.clamp(0, 268_435_455);

        // channelは10番目のチャンネル回避で10番目以降が+1されているため
        let i = if channel < 9 { channel } else { channel - 1 };
        let channel = channel as u8;

        let event = match message {
            Message::NoteOn => TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Midi {
                    channel: u4::new(channel),
                    message: MidiMessage::NoteOn {
                        key: u7::new(note),
                        vel: u7::new(velocity),
                    },
                },
            },
            Message::NoteOff => TrackEvent {
                delta: u28::new(time),
                kind: TrackEventKind::Midi {
                    channel: u4::new(channel),
                    message: MidiMessage::NoteOff {
                        key: u7::new(note),
                        vel: u7::new(0),
                    },
                },
            },
            Message::Pitchwheel => TrackEvent {
                delta: u28::new(0),
                kind: TrackEventKind::Midi {
                    channel: u4::new(channel),
                    message: MidiMessage::PitchBend {
                        bend: PitchBend::from_int(self.pitch_bend_values[i]),
                    },
                },
            },
        };

        self.tracks[i].push(event);
    }

    fn pitch_bend(&mut self) {
        if !self.settings.disable_pitch_bend {
            for i in 0..self.number_of_tracks {
                let ch = if i < 9 { i } else { i + 1 };
                self.push(Message::Pitchwheel, ch, 0, 0, 0);
            }
        }
    }

    fn next_time(&mut self) {
        for i in 0..self.number_of_tracks {
            let ch = if i < 9 { i } else { i + 1 };
            // 使わない0番目のノートで時間を進めている
            self.push(Message::NoteOff, ch, 0, 0, self.time);
        }
    }

    pub fn idx(&self, i: usize, j: usize) -> usize {
        i * 128 + j
    }

    fn note_on(&mut self, channel: usize, note: usize, velocity: u32) {
        let idx = self.idx(channel, note);
        match self.note_state[idx] {
            NoteState::On => {
                self.note_off(channel, note);
                self.push(Message::NoteOn, channel, note, velocity, 0);
                self.note_state[idx] = NoteState::On;
            }
            NoteState::Off => {
                self.push(Message::NoteOn, channel, note, velocity, 0);
                self.note_state[idx] = NoteState::On;
            }
        }
    }

    fn note_off(&mut self, channel: usize, note: usize) {
        let idx: usize = self.idx(channel, note);
        match self.note_state[idx] {
            NoteState::On => {
                self.push(Message::NoteOff, channel, note, 0, 0);
                self.note_state[idx] = NoteState::Off;
            }
            NoteState::Off => {}
        }
    }

    fn manage_notes(&mut self, track: &mut Track, frame: usize) {
        let min_velocity = self.settings.minimum_velocity as u32;
        let threshold = self.settings.similar_velocity_threshold as u32;
        let gain = self.settings.gain;

        let [start_note, end_note] = track.get_bounds();

        for i in 0..self.number_of_tracks {
            let ch = if i < 9 { i } else { i + 1 };
            for j in start_note..end_note {
                let note_idx = j - start_note;
                let prev_idx = track.idx(frame - 1, i, note_idx);
                let curr_idx = track.idx(frame, i, note_idx);

                let prev_velocity = track.get_notes_velocity()[prev_idx];
                let prev_velocity = prev_velocity.round() as u32;

                let curr_velocity = (track.get_notes_velocity()[curr_idx] * gain).sqrt();
                let curr_velocity = curr_velocity * self.normalize;
                // 次のフレームで流用するので更新しておく
                track.set_notes_velocity(curr_idx, curr_velocity);
                let curr_velocity = curr_velocity.round() as u32;

                if prev_velocity <= min_velocity {
                    if min_velocity < curr_velocity {
                        self.note_on(ch, j, curr_velocity);
                    }
                } else {
                    // 差の絶対値がしきい値以下(velocityの変化が近いかどうか)
                    let is_within_range = curr_velocity.abs_diff(prev_velocity) <= threshold;

                    if is_within_range && min_velocity < curr_velocity {
                        track.set_notes_velocity(curr_idx, track.get_notes_velocity()[prev_idx]);
                    } else {
                        self.note_off(ch, j);
                        if min_velocity < curr_velocity {
                            self.note_on(ch, j, curr_velocity);
                        }
                    }
                }
            }
        }
    }

    pub fn normalize_velocity(&mut self, tracks: &mut [Track; 4], segments_data_range: usize) {
        // それぞれから最大値を得る
        let max_velocity = get_max_velocity(&tracks[0])
            .max(get_max_velocity(&tracks[1]))
            .max(get_max_velocity(&tracks[2]))
            .max(get_max_velocity(&tracks[3]));

        // 正規化係数
        self.normalize = 127.0 / max_velocity.sqrt();

        // Velocity変化等考慮してMIDIへ書き込む
        for i in 8..segments_data_range {
            if i % 8 == 0 {
                // master fine tuningを使うと不要になる
                self.pitch_bend();
                let j = i / 8;
                self.manage_notes(&mut tracks[0], j);
            }
            if i % 4 == 0 {
                let j = i / 4;
                self.manage_notes(&mut tracks[1], j);
            }
            if i % 2 == 0 {
                let j = i / 2;
                self.manage_notes(&mut tracks[2], j);
            }
            self.manage_notes(&mut tracks[3], i);

            self.next_time();
        }
    }
}

fn get_max_velocity(track: &Track) -> f64 {
    get_max_value(track.get_notes_velocity())
}

fn generate_bend_values(nums: usize) -> Vec<i16> {
    assert!(nums > 0);

    let half = nums / 2;
    let step = 4096.0 / nums as f64;

    let positive_values = (0..half).map(|i| (i as f64 * step).round() as i16);
    let negative_values = (0..half).map(|i| (i as f64 * step).round() as i16 - 2048);

    positive_values.chain(negative_values).collect()
}

// ピッチベンドの代替案
// fn generate_fine_tuning_values(nums: usize) -> Vec<u16> {
//     assert!(nums > 0);

//     let half = nums / 2;
//     let step = 8192.0 / nums as f64;

//     let values = (0..half).map(|i| (i as f64 * step).round() as u16 + 8192);
//     let values2 = (0..half).map(|i| (i as f64 * step).round() as u16 + 4096);

//     values.chain(values2).collect()
// }

// fn master_fine_tuning(
//     channel: u8,
//     value: u16,
// ) -> Vec<TrackEvent<'static>> {
//     let cc = |controller: u8, value: u8| {
//         TrackEvent {
//             delta: u28::new(0),
//             kind: TrackEventKind::Midi {
//                 channel: u4::new(channel),
//                 message: MidiMessage::Controller {
//                     controller: u7::new(controller),
//                     value: u7::new(value),
//                 },
//             },
//         }
//     };

//     vec![
//         // RPN MSB = 0
//         cc(101, 0),

//         // RPN LSB = 1 (Master Fine Tuning)
//         cc(100, 1),

//         // Data Entry MSB
//         cc(6, (value >> 7) as u8),

//         // Data Entry LSB
//         cc(38, (value & 0x7F) as u8),

//         // RPN Null
//         cc(101, 127),
//         cc(100, 127),
//     ]
// }
