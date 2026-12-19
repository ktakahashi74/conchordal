use same_file::Handle;
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// Keep old regular files until all writers have finished. New files stay visible
/// during the run so a stopped performance can leave its completed prefix.
#[derive(Default)]
pub(crate) struct RunOutputs {
    identities: Vec<(&'static str, Handle)>,
    new_paths: Vec<(PathBuf, usize)>,
    started: bool,
    replacements: Vec<Replacement>,
}

struct Replacement {
    target: PathBuf,
    identity: usize,
    directory: TempDir,
    data: PathBuf,
    // Keep the published file locked until every rename in this run completes.
    _staged_lock: File,
}

impl RunOutputs {
    pub(super) fn new(scenario: &Path, config: Option<&Path>) -> Result<Self, String> {
        let mut outputs = Self::default();
        for (kind, path) in [("scenario", Some(scenario)), ("config", config)] {
            if let Some(path) = path {
                let id = Handle::from_path(path)
                    .map_err(|e| format!("inspect {kind} {}: {e}", path.display()))?;
                outputs.identities.push((kind, id));
            }
        }
        Ok(outputs)
    }

    pub(super) fn open(&mut self, kind: &'static str, path: &str) -> Result<File, String> {
        self.open_file(kind, Path::new(path))
            .map_err(|e| format!("create {kind} {path}: {e}"))
    }

    fn open_file(&mut self, kind: &'static str, path: &Path) -> io::Result<File> {
        let mut target = path.to_owned();
        let (file, new) = loop {
            match File::create_new(&target) {
                Ok(file) => break (file, true),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
            match File::options().write(true).open(&target) {
                Ok(file) => break (file, false),
                // Follow a dangling output symlink without replacing the link itself.
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    let link = fs::read_link(&target)?;
                    target = target.with_file_name(link);
                }
                Err(e) => return Err(e),
            }
        };
        let id = Handle::from_file(file.try_clone()?)?;
        if let Some((other, _)) = self.identities.iter().find(|(_, seen)| *seen == id) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("{kind} and {other} paths must differ"),
            ));
        }
        let index = self.identities.len();
        self.identities.push((kind, id));
        if new {
            self.new_paths.push((target, index));
            file.try_lock().map_err(io::Error::from)?;
            return Ok(file);
        }
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Ok(file);
        }
        file.try_lock().map_err(io::Error::from)?;
        let target = target.canonicalize()?;
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o700));
        }
        let directory = builder
            .prefix(".conchordal-")
            .tempdir_in(target.parent().expect("regular file has parent"))?;
        let data = directory.path().join(match kind {
            "WAV" => "partial.wav",
            "report" => "partial.jsonl",
            _ => "partial.json",
        });
        let staged = File::create_new(&data)?;
        staged.set_permissions(meta.permissions())?;
        staged.try_lock().map_err(io::Error::from)?;
        let staged_lock = staged.try_clone()?;
        self.replacements.push(Replacement {
            target,
            identity: index,
            directory,
            data,
            _staged_lock: staged_lock,
        });
        Ok(staged)
    }

    pub(super) fn writing_path<'a>(&'a self, kind: &str, requested: &'a str) -> &'a Path {
        self.replacements
            .iter()
            .find(|r| self.identities[r.identity].0 == kind)
            .map_or_else(|| Path::new(requested), |r| r.data.as_path())
    }

    pub(super) fn started(&mut self) {
        self.started = true;
    }

    pub(crate) fn finish(mut self, result: Result<(), String>) -> Result<(), String> {
        let Err(mut error) = result.and_then(|()| self.publish()) else {
            return Ok(());
        };
        for r in self.replacements.drain(..) {
            if r.data.metadata().is_ok_and(|m| m.len() > 0)
                || r.directory.path().join("previous").exists()
            {
                let directory = r.directory.keep();
                error.push_str(&format!("; retained output in {}", directory.display()));
            }
        }
        Err(error)
    }

    fn publish(&self) -> Result<(), String> {
        for (path, index) in self
            .new_paths
            .iter()
            .map(|(p, i)| (p, *i))
            .chain(self.replacements.iter().map(|r| (&r.target, r.identity)))
        {
            if !self.still_owns(path, index) {
                return Err(format!("output changed during the run: {}", path.display()));
            }
        }
        for (i, r) in self.replacements.iter().enumerate() {
            // If a later rename fails, restore the files already published.
            if i + 1 < self.replacements.len() {
                let backup = r.directory.path().join("previous");
                fs::hard_link(&r.target, &backup)
                    .or_else(|_| fs::copy(&r.target, &backup).map(|_| ()))
                    .map_err(|e| format!("preserve {}: {e}", r.target.display()))?;
            }
        }
        for (i, r) in self.replacements.iter().enumerate() {
            if let Err(e) = fs::rename(&r.data, &r.target) {
                let mut error = format!("publish {}: {e}", r.target.display());
                for done in self.replacements[..i].iter().rev() {
                    if let Err(e) = fs::rename(done.directory.path().join("previous"), &done.target)
                    {
                        error.push_str(&format!("; restore {}: {e}", done.target.display()));
                    }
                }
                return Err(error);
            }
        }
        Ok(())
    }

    fn still_owns(&self, path: &Path, index: usize) -> bool {
        File::options()
            .write(true)
            .open(path)
            .and_then(Handle::from_file)
            .is_ok_and(|id| self.identities[index].1 == id)
    }
}

impl Drop for RunOutputs {
    fn drop(&mut self) {
        if !self.started {
            for (path, index) in &self.new_paths {
                if self.still_owns(path, *index) {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn overlapping_runs_cannot_write_the_same_output() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report");
        // The first run creates the file. The second replaces an existing file.
        for contents in [b"first".as_slice(), b"second".as_slice()] {
            let mut run = RunOutputs::default();
            let mut writer = run.open_file("report", &path).unwrap();
            run.started();
            writer.write_all(contents).unwrap();
            drop(writer);
            let mut other = RunOutputs::default();
            assert!(other.open_file("report", &path).is_err());
            drop(other);
            run.finish(Ok(())).unwrap();
            assert_eq!(fs::read(&path).unwrap(), contents);
        }
    }

    #[cfg(unix)]
    #[test]
    fn replacing_and_creating_through_relative_symlinks_preserves_the_link() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("report");
        let alias = dir.path().join("alias");
        std::os::unix::fs::symlink("report", &alias).unwrap();
        for contents in [b"created".as_slice(), b"replaced".as_slice()] {
            let mut run = RunOutputs::default();
            run.open_file("report", &alias)
                .unwrap()
                .write_all(contents)
                .unwrap();
            run.started();
            run.finish(Ok(())).unwrap();
            assert!(alias.is_symlink());
            assert_eq!(fs::read(&target).unwrap(), contents);
        }
    }

    #[test]
    fn later_publish_failure_restores_earlier_destinations() {
        let dir = tempfile::tempdir().unwrap();
        let report = dir.path().join("report");
        let wav = dir.path().join("wav");
        let mut run = RunOutputs::default();
        for (kind, path) in [("report", &report), ("WAV", &wav)] {
            fs::write(path, kind).unwrap();
            run.open_file(kind, path)
                .unwrap()
                .write_all(b"replacement")
                .unwrap();
        }
        run.started();
        fs::remove_file(run.writing_path("WAV", wav.to_str().unwrap())).unwrap();
        assert!(run.finish(Ok(())).unwrap_err().contains("publish"));
        assert_eq!(fs::read(report).unwrap(), b"report");
        assert_eq!(fs::read(wav).unwrap(), b"WAV");
    }
}
