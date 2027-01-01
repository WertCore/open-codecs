//! AC-3 and E-AC-3: what a stream is, and its decoder for [`crate::sound`].

use oc_ac3::{channel_mask, Decoder, Description, Downmix, Kind, Options, Speaker};

/// What the start of a track says.
#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub unit: Description,
    /// Of what comes out, which can be a mix.
    pub speakers: Vec<Speaker>,
}

impl Info {
    fn new(unit: Description, options: Options) -> Info {
        let speakers = match options.downmix {
            Downmix::Off => unit.speakers.clone(),
            _ => vec![Speaker::Left, Speaker::Right],
        };
        Info { unit, speakers }
    }
}

/// `A_AC3`, its variants for lower sample rates, and `A_EAC3`.
pub fn is_matroska_ac3(codec_id: &str) -> bool {
    codec_id == "A_EAC3" || codec_id == "A_AC3" || codec_id.starts_with("A_AC3/")
}

/// The first units of a stream, or of a recording, may be another programme than what
/// follows. The most common description is that of the stream.
#[derive(Default)]
pub struct Describer {
    programme: u8,
    found: Vec<(Description, usize)>,
    problem: Option<oc_ac3::Error>,
}

impl Describer {
    /// So many units are enough.
    pub const UNITS: usize = 32;

    pub fn new(programme: u8) -> Describer {
        Describer {
            programme,
            ..Describer::default()
        }
    }

    pub fn add(&mut self, unit: &[u8]) {
        let unit = match Description::of_programme(unit, self.programme) {
            Ok(unit) => unit,
            Err(error) => {
                self.problem.get_or_insert(error);
                return;
            }
        };
        let key = |d: &Description| (d.header.sample_rate, d.speakers.clone());
        let same = |(other, _): &&mut (Description, usize)| key(other) == key(&unit);
        if let Some((other, count)) = self.found.iter_mut().find(same) {
            *count += 1;
            other.header.objects |= unit.header.objects;
        } else {
            self.found.push((unit, 1));
        }
    }

    pub fn finish(self) -> Result<Description, String> {
        let problem = self.problem.map(|error| error.to_string());
        // The earlier one of two that are as common.
        let common = self.found.into_iter().rev().max_by_key(|(_, count)| *count);
        let unit = common.map(|(unit, _)| unit);
        unit.ok_or_else(|| problem.unwrap_or("no AC-3 frames found".into()))
    }
}

/// Describes a stream by its first access units.
pub fn describe<'a>(units: impl Iterator<Item = &'a [u8]>) -> Result<Description, String> {
    let mut describer = Describer::default();
    let units = units.take(Describer::UNITS);
    units.for_each(|unit| describer.add(unit));
    describer.finish()
}

/// The name of a speaker as it is usually abbreviated.
fn short(speaker: &Speaker) -> &'static str {
    match speaker {
        Speaker::Left => "L",
        Speaker::Right => "R",
        Speaker::Center => "C",
        Speaker::Lfe => "LFE",
        Speaker::LeftRear => "Lrs",
        Speaker::RightRear => "Rrs",
        Speaker::LeftOfCenter => "Lc",
        Speaker::RightOfCenter => "Rc",
        Speaker::BackCenter => "Cs",
        Speaker::LeftSurround => "Ls",
        Speaker::RightSurround => "Rs",
        Speaker::Top => "Ts",
        Speaker::LeftTopFront => "Vhl",
        Speaker::CenterTopFront => "Vhc",
        Speaker::RightTopFront => "Vhr",
        Speaker::LeftTopSurround => "Lts",
        Speaker::RightTopSurround => "Rts",
        Speaker::LeftDirect => "Lsd",
        Speaker::RightDirect => "Rsd",
        Speaker::LeftWide => "Lw",
        Speaker::RightWide => "Rw",
        Speaker::SecondLfe => "LFE2",
    }
}

/// As `L R C LFE Ls Rs`.
pub fn speaker_names(speakers: &[Speaker]) -> String {
    let names: Vec<&str> = speakers.iter().map(short).collect();
    names.join(" ")
}

/// AC-3 or E-AC-3, by what its frames are.
pub fn name(unit: &Description) -> &'static str {
    match (unit.header.enhanced, unit.dependent) {
        (false, 0) => "AC-3",
        (false, _) => "AC-3 with more channels in E-AC-3",
        (true, _) => "E-AC-3",
    }
}

/// The decoder of a track, and what it has seen of it.
pub struct Ac3 {
    /// What the track starts with, and what it has now.
    pub info: Info,
    current: Info,
    options: Options,
    decoder: Decoder,
    /// Units with other channels than the track, which were mixed for its speakers.
    mixed: usize,
}

impl Ac3 {
    /// The most samples per channel of a unit, and of a packet of MP4.
    pub const LONGEST: u32 = 1536;
    /// The most of a packet with several.
    pub const PACKET: u32 = oc_ac3::MAX_SAMPLES as u32;

    /// The samples per channel of a packet that does not decode.
    pub fn length(&self) -> u32 {
        Ac3::LONGEST.min(self.current.unit.samples as u32)
    }

    pub fn new(unit: Description, options: Options) -> Ac3 {
        let info = Info::new(unit, options);
        let mut ac3 = Ac3 {
            current: info.clone(),
            info,
            options,
            decoder: Decoder::new(options),
            mixed: 0,
        };
        ac3.start();
        ac3
    }

    /// Forgets what came before.
    pub fn start(&mut self) {
        self.go_on(self.info.clone());
        self.mixed = 0;
    }

    fn go_on(&mut self, info: Info) {
        self.decoder = Decoder::new(self.options);
        self.decoder.set_speakers(&info.speakers);
        self.current = info;
    }

    /// Goes on with the sample rate and the channels of a unit, if that is a good one.
    pub fn follow(&mut self, unit: &[u8]) -> Result<(), String> {
        let text = |error: oc_ac3::Error| error.to_string();
        let new = Description::of_programme(unit, self.options.programme).map_err(text)?;
        let mut decoder = Decoder::new(self.options);
        decoder.decode(unit, &mut Vec::new()).map_err(text)?;
        self.go_on(Info::new(new, self.options));
        Ok(())
    }

    /// What the track has now.
    pub fn speakers(&self) -> &[Speaker] {
        &self.current.speakers
    }

    pub fn sample_rate(&self) -> u32 {
        self.current.unit.header.sample_rate
    }

    pub fn mask(&self) -> u32 {
        channel_mask(&self.current.speakers)
    }

    /// What a listener should know about the output.
    pub fn notes(&self) -> Vec<String> {
        let unit = &self.info.unit;
        let mut notes = Vec::new();
        if unit.header.objects {
            notes.push("only the channel bed is decoded; the stream has objects (Atmos)".into());
        }
        let others = unit.others - usize::from(self.options.associated.is_some()).min(unit.others);
        if others > 0 {
            notes.push(format!(
                "{others} other programme(s) in the stream, see --programme and --associated"
            ));
        }
        if unit.header.mode == 0 && unit.header.kind == Kind::Independent {
            notes.push("left and right are two programmes (1+1)".into());
        }
        if self.mixed > 0 {
            let count = self.mixed;
            notes.push(format!(
                "{count} access unit(s) have other channels and were mixed"
            ));
        }
        notes
    }

    /// Decodes an access unit, or several. If they have another sample rate, this adds
    /// nothing and returns that.
    pub fn decode(&mut self, unit: &[u8], out: &mut Vec<f32>) -> Result<Option<u32>, String> {
        let new = Description::of_programme(unit, self.options.programme);
        let rate = new.as_ref().map(|new| new.header.sample_rate);
        if let Some(rate) = rate.ok().filter(|&rate| rate != self.sample_rate()) {
            return Ok(Some(rate));
        }
        let sound = self.decoder.decode(unit, out);
        sound.map_err(|error| error.to_string())?;
        if let (Downmix::Off, Ok(new)) = (self.options.downmix, new) {
            self.mixed += usize::from(new.speakers != self.current.unit.speakers);
        }
        Ok(None)
    }
}
