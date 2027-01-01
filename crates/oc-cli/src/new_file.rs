//! Files that the tools write.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// A file that is written beside its place and gets its name when it is whole. Until
/// then, one that had the name before is as it was, and stays if this fails.
///
/// What is no file, like `/dev/stdout`, is written to directly.
pub struct NewFile {
    place: PathBuf,
    beside: Option<PathBuf>,
    replaces: bool,
    keep: bool,
    file: Option<BufWriter<File>>,
}

impl NewFile {
    pub fn create(path: &Path) -> io::Result<NewFile> {
        let before = fs::metadata(path).ok();
        let mut new = NewFile {
            // That of a link is the file it leads to.
            place: fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()),
            beside: None,
            replaces: before.is_some(),
            keep: false,
            file: None,
        };
        let is_device = before.as_ref().is_some_and(|before| !before.is_file());
        if is_device || path.starts_with("/dev") {
            new.file = Some(BufWriter::new(File::create(path)?));
            return Ok(new);
        }
        if before.is_some() {
            // Whoever may not write to it may not replace it.
            OpenOptions::new().write(true).open(path)?;
        }
        let mut number = 0;
        let (beside, file) = loop {
            let name = format!(".oc-{}-{number}.part", std::process::id());
            let beside = new.place.with_file_name(name);
            let options = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&beside);
            match options {
                Ok(file) => break (beside, file),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => number += 1,
                Err(error) => return Err(error),
            }
        };
        (new.beside, new.file) = (Some(beside), Some(BufWriter::new(file)));
        if let (Some(before), Some(beside)) = (before, &new.beside) {
            fs::set_permissions(beside, before.permissions())?;
        }
        Ok(new)
    }

    /// Keeps what was written if the rest fails, unless it would replace a file.
    pub fn keep_part(mut self) -> NewFile {
        self.keep = true;
        self
    }

    /// Gives the file its name.
    pub fn finish(mut self) -> io::Result<()> {
        let result = self.name();
        if result.is_err() {
            self.keep = false;
        }
        result
    }

    fn name(&mut self) -> io::Result<()> {
        if let Some(mut file) = self.file.take() {
            file.flush()?;
        }
        if let Some(beside) = &self.beside {
            fs::rename(beside, &self.place)?;
            self.beside = None;
        }
        Ok(())
    }

    fn file(&mut self) -> io::Result<&mut BufWriter<File>> {
        self.file
            .as_mut()
            .ok_or_else(|| io::ErrorKind::NotFound.into())
    }
}

impl Write for NewFile {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file()?.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file()?.flush()
    }
}

impl Seek for NewFile {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.file()?.seek(to)
    }
}

impl Drop for NewFile {
    fn drop(&mut self) {
        if self.keep && !self.replaces && self.name().is_ok() {
            return;
        }
        self.file = None;
        if let Some(beside) = self.beside.take() {
            let _ = fs::remove_file(beside);
        }
    }
}

/// Writes a whole file, or leaves what was there.
pub fn write(path: impl AsRef<Path>, bytes: &[u8]) -> io::Result<()> {
    let mut file = NewFile::create(path.as_ref())?;
    file.write_all(bytes)?;
    file.finish()
}

/// An error if both are the same file, whatever they are called.
pub fn check_paths(input: impl AsRef<Path>, output: impl AsRef<Path>) -> Result<(), String> {
    if is_same(input.as_ref(), output.as_ref()) {
        return Err("the output would overwrite the input".into());
    }
    Ok(())
}

#[cfg(unix)]
fn is_same(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let file = |path| fs::metadata(path).ok().filter(|file| file.is_file());
    match (file(a), file(b)) {
        (Some(a), Some(b)) => (a.dev(), a.ino()) == (b.dev(), b.ino()),
        _ => false,
    }
}

#[cfg(not(unix))]
fn is_same(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A directory of its own, and what is in it.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let name = format!("oc_new_file_{}_{name}", std::process::id());
            let path = std::env::temp_dir().join(name);
            let _ = fs::remove_dir_all(&path);
            fs::create_dir(&path).unwrap();
            Folder(path)
        }

        fn files(&self) -> Vec<(String, Vec<u8>)> {
            let files = fs::read_dir(&self.0).unwrap().map(|file| file.unwrap());
            let name = |file: &fs::DirEntry| file.file_name().into_string().unwrap();
            let mut files: Vec<_> = files
                .map(|file| (name(&file), fs::read(file.path()).unwrap()))
                .collect();
            files.sort();
            files
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn files(files: &[(&str, &[u8])]) -> Vec<(String, Vec<u8>)> {
        let owned = |(name, bytes): &(&str, &[u8])| (name.to_string(), bytes.to_vec());
        files.iter().map(owned).collect()
    }

    #[test]
    fn a_file_is_replaced_when_the_new_one_is_whole() {
        let folder = Folder::new("whole");
        let path = folder.0.join("a");
        for (old, new) in [(None, b"first"), (Some(b"first"), b"again")] {
            let mut file = NewFile::create(&path).unwrap();
            file.write_all(new).unwrap();
            file.flush().unwrap();
            assert_eq!(fs::read(&path).ok(), old.map(|old: &[u8; 5]| old.to_vec()));
            file.finish().unwrap();
            assert_eq!(folder.files(), files(&[("a", new)]));
        }
    }

    #[test]
    fn what_fails_leaves_what_was_there() {
        let folder = Folder::new("fails");
        let path = folder.0.join("a");
        let fail = |keep: bool| {
            let file = NewFile::create(&path).unwrap();
            let mut file = if keep { file.keep_part() } else { file };
            file.write_all(b"part").unwrap();
        };
        fail(false);
        assert!(folder.files().is_empty());
        fail(true);
        assert_eq!(folder.files(), files(&[("a", b"part")]));
        fs::write(&path, b"before").unwrap();
        fail(false);
        fail(true);
        assert_eq!(folder.files(), files(&[("a", b"before")]));
        assert!(NewFile::create(&folder.0.join("no/such")).is_err());
        assert!(NewFile::create(&folder.0).is_err());
    }

    #[test]
    fn a_file_is_known_by_any_name() {
        let folder = Folder::new("names");
        let [a, b, c] = ["a", "b", "c"].map(|name| folder.0.join(name));
        fs::write(&a, b"1").unwrap();
        fs::write(&b, b"1").unwrap();
        assert!(check_paths(&a, folder.0.join(".").join("a")).is_err());
        assert!(check_paths(&a, &b).is_ok() && check_paths(&a, &c).is_ok());
        #[cfg(unix)]
        {
            fs::hard_link(&a, &c).unwrap();
            assert!(check_paths(&a, &c).is_err());
            fs::remove_file(&c).unwrap();
            std::os::unix::fs::symlink(&a, &c).unwrap();
            assert!(check_paths(&a, &c).is_err());
            // A link stays one.
            write(&c, b"2").unwrap();
            assert!(fs::symlink_metadata(&c).unwrap().is_symlink());
            assert_eq!(fs::read(&a).unwrap(), b"2");
        }
    }
}
