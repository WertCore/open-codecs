//! The template of the setup's window, in the format of `DLGTEMPLATE`. Sizes
//! are in dialog units, which Windows scales with the font and the display.

use crate::Entry;

pub const ALL: u16 = 100;
pub const CHOOSE: u16 = 101;
pub const STATUS: u16 = 102;
pub const REMOVE: u16 = 103;
/// Of the first codec; the others follow.
pub const FIRST_CODEC: u16 = 200;
/// `IDOK` and `IDCANCEL`, which the Enter and Escape keys press.
pub const INSTALL: u16 = 1;
pub const CLOSE: u16 = 2;

const WIDTH: i16 = 270;
const MARGIN: i16 = 10;

const WS_CHILD: u32 = 0x4000_0000;
const WS_VISIBLE: u32 = 0x1000_0000;
const WS_TABSTOP: u32 = 0x0001_0000;
const WS_GROUP: u32 = 0x0002_0000;
const WS_POPUP: u32 = 0x8000_0000;
const WS_CAPTION: u32 = 0x00c0_0000;
const WS_SYSMENU: u32 = 0x0008_0000;
const DS_SETFONT: u32 = 0x40;
const DS_MODALFRAME: u32 = 0x80;
const DS_CENTER: u32 = 0x800;
const BS_DEFPUSHBUTTON: u32 = 1;
const BS_AUTOCHECKBOX: u32 = 3;
const BS_AUTORADIOBUTTON: u32 = 9;

const BUTTON: u16 = 0x0080;
const STATIC: u16 = 0x0082;

struct Template {
    bytes: Vec<u8>,
    controls: u16,
}

impl Template {
    fn word(&mut self, value: u16) {
        self.bytes.extend(value.to_le_bytes());
    }

    fn long(&mut self, value: u32) {
        self.bytes.extend(value.to_le_bytes());
    }

    fn text(&mut self, text: &str) {
        for unit in text.encode_utf16().chain([0]) {
            self.word(unit);
        }
    }

    fn control(&mut self, class: u16, style: u32, id: u16, [x, y, w, h]: [i16; 4], text: &str) {
        while self.bytes.len() % 4 != 0 {
            self.bytes.push(0);
        }
        self.long(style | WS_CHILD | WS_VISIBLE);
        self.long(0);
        for value in [x, y, w, h] {
            self.word(value as u16);
        }
        self.word(id);
        self.word(0xffff);
        self.word(class);
        self.text(text);
        self.word(0);
        self.controls += 1;
    }
}

/// The window for these codecs. `installed` is whether there is something to
/// change or remove already.
pub fn template(title: &str, catalogue: &[Entry], installed: bool) -> Vec<u8> {
    let mut t = Template { bytes: Vec::new(), controls: 0 };
    t.long(WS_POPUP | WS_CAPTION | WS_SYSMENU | DS_SETFONT | DS_MODALFRAME | DS_CENTER);
    t.long(0);
    t.word(0); // the number of controls, filled in below
    t.word(0);
    t.word(0);
    t.word(WIDTH as u16);
    t.word(0); // the height, filled in below
    t.word(0); // no menu
    t.word(0); // the ordinary window class
    t.text(title);
    t.word(9);
    t.text("Segoe UI");

    let wide = WIDTH - 2 * MARGIN;
    let mut y = MARGIN;
    let intro = "Installs video decoders that Windows Media Player, Media Player and other \
                 apps can use to play your files.";
    t.control(STATIC, 0, 0xffff, [MARGIN, y, wide, 18], intro);
    y += 24;
    let radio = BS_AUTORADIOBUTTON | WS_TABSTOP;
    t.control(BUTTON, radio | WS_GROUP, ALL, [MARGIN, y, wide, 10], "&All codecs (recommended)");
    y += 14;
    t.control(BUTTON, BS_AUTORADIOBUTTON, CHOOSE, [MARGIN, y, wide, 10], "&Only these codecs:");
    y += 14;
    for (index, entry) in catalogue.iter().enumerate() {
        let group = if index == 0 { WS_GROUP } else { 0 };
        let place = [MARGIN + 12, y, wide - 12, 10];
        let id = FIRST_CODEC + index as u16;
        t.control(BUTTON, BS_AUTOCHECKBOX | WS_TABSTOP | group, id, place, &entry.label());
        y += 13;
    }
    y += 4;
    t.control(STATIC, WS_GROUP, STATUS, [MARGIN, y, wide, 18], "");
    y += 22;
    if installed {
        t.control(BUTTON, WS_TABSTOP, REMOVE, [MARGIN, y, 60, 14], "&Uninstall");
    }
    let install = if installed { "&Change" } else { "&Install" };
    let place = [WIDTH - MARGIN - 124, y, 60, 14];
    t.control(BUTTON, BS_DEFPUSHBUTTON | WS_TABSTOP, INSTALL, place, install);
    t.control(BUTTON, WS_TABSTOP, CLOSE, [WIDTH - MARGIN - 60, y, 60, 14], "Close");
    y += 14 + MARGIN;

    let controls = t.controls;
    t.bytes[8..10].copy_from_slice(&controls.to_le_bytes());
    t.bytes[16..18].copy_from_slice(&(y as u16).to_le_bytes());
    t.bytes
}
