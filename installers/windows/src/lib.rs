//! What the installer knows without asking the system: the codecs it carries,
//! its command line, and the layout of its window.

pub mod dialog;

/// A codec as the setup presents it. `ocpackage` writes one line for each, so
/// that nothing here names a codec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: String,
    /// What people call the format, such as `H.265 (HEVC)`.
    pub format: String,
    /// What the decoder cannot do yet, or nothing.
    pub limits: String,
}

impl Entry {
    pub fn label(&self) -> String {
        if self.limits.is_empty() {
            self.format.clone()
        } else {
            format!("{} - {}", self.format, self.limits)
        }
    }

    pub fn to_line(&self) -> String {
        format!("{}\t{}\t{}\n", self.id, self.format, self.limits)
    }
}

/// The codecs in the text that [`Entry::to_line`] makes.
pub fn parse_catalogue(text: &str) -> Vec<Entry> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split('\t');
            Some(Entry {
                id: fields.next().filter(|id| !id.is_empty())?.to_string(),
                format: fields.next()?.to_string(),
                limits: fields.next()?.to_string(),
            })
        })
        .collect()
}

/// The ids of a comma separated list, in the order of the catalogue. `all`
/// stands for every codec.
pub fn select(catalogue: &[Entry], list: &str) -> Result<Vec<String>, String> {
    let ids: Vec<&str> = list.split(',').map(str::trim).filter(|id| !id.is_empty()).collect();
    if ids.is_empty() {
        return Err("no codec named".to_string());
    }
    if let Some(id) = ids.iter().find(|id| **id != "all" && !catalogue.iter().any(|e| e.id == **id)) {
        let known: Vec<&str> = catalogue.iter().map(|entry| entry.id.as_str()).collect();
        return Err(format!("unknown codec {id}; there are {}", known.join(", ")));
    }
    let chosen = |id: &str| ids.contains(&"all") || ids.contains(&id);
    Ok(catalogue.iter().map(|entry| entry.id.clone()).filter(|id| chosen(id)).collect())
}

pub const USAGE: &str = "\
usage: open-codecs-setup [--codecs LIST] [--quiet]
       open-codecs-setup --uninstall [--quiet]
       open-codecs-setup --list

Without --quiet a window shows the choices before anything is changed.

  --codecs LIST  comma separated ids, such as hevc,av1, or all (the default).
                 Codecs that are installed and not in the list are removed.
  --uninstall    remove everything
  --quiet        no window and no questions
  --list         the codecs in this setup, and which are installed

It ends with 0 when done, 1 when it failed, 2 for a wrong command line and 3
when only a part of the players can use the codecs.";

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    /// The codecs to have afterwards. `None` leaves the choice to the window,
    /// and to all of them when there is none.
    Install(Option<String>),
    Uninstall,
    List,
    Help,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    pub action: Action,
    pub quiet: bool,
}

pub fn parse_options(arguments: impl IntoIterator<Item = String>) -> Result<Options, String> {
    let mut quiet = false;
    let mut codecs = None;
    let mut other = None;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        let action = match argument.as_str() {
            "--quiet" => {
                quiet = true;
                continue;
            }
            "--codecs" => {
                codecs = Some(arguments.next().ok_or("--codecs needs a list")?);
                continue;
            }
            "--uninstall" => Action::Uninstall,
            "--list" => Action::List,
            "--help" | "-h" | "/?" => Action::Help,
            unknown => return Err(format!("unknown argument {unknown}")),
        };
        if other.replace(action).is_some() {
            return Err("more than one thing to do".to_string());
        }
    }
    let action = match (other, codecs) {
        (Some(_), Some(_)) => return Err("--codecs is for installing".to_string()),
        (Some(action), None) => action,
        (None, codecs) => Action::Install(codecs),
    };
    Ok(Options { action, quiet })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalogue() -> Vec<Entry> {
        let entry = |id: &str, format: &str, limits: &str| Entry {
            id: id.to_string(),
            format: format.to_string(),
            limits: limits.to_string(),
        };
        vec![entry("one", "One (1)", ""), entry("two", "Two", "a preview"), entry("three", "Three", "")]
    }

    #[test]
    fn a_catalogue_survives_the_way_into_the_setup() {
        let text: String = catalogue().iter().map(Entry::to_line).collect();
        assert_eq!(parse_catalogue(&text), catalogue());
        assert_eq!(parse_catalogue(""), []);
        assert_eq!(catalogue()[0].label(), "One (1)");
        assert_eq!(catalogue()[1].label(), "Two - a preview");
    }

    #[test]
    fn lists_select_codecs() {
        let all = catalogue();
        assert_eq!(select(&all, "all").unwrap(), ["one", "two", "three"]);
        assert_eq!(select(&all, "three, one").unwrap(), ["one", "three"]);
        assert!(select(&all, "one,four").unwrap_err().contains("unknown codec four"));
        assert!(select(&all, "").is_err());
    }

    #[test]
    fn command_lines() {
        let parse = |line: &str| parse_options(line.split_whitespace().map(str::to_string));
        let install = |codecs: Option<&str>, quiet| Options {
            action: Action::Install(codecs.map(str::to_string)),
            quiet,
        };
        assert_eq!(parse("").unwrap(), install(None, false));
        assert_eq!(parse("--quiet").unwrap(), install(None, true));
        assert_eq!(parse("--codecs a,b --quiet").unwrap(), install(Some("a,b"), true));
        assert_eq!(
            parse("--quiet --uninstall").unwrap(),
            Options { action: Action::Uninstall, quiet: true }
        );
        assert_eq!(parse("--list").unwrap().action, Action::List);
        for wrong in ["--codecs", "--uninstall --codecs a", "--list --uninstall", "--silent", "x"] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
    }
}
