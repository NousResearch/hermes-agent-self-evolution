//! Bounded child process execution with piped input and captured output.

use std::io::{Read, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::{CodeError, Result};

/// Maximum bytes retained from each captured output stream.
const MAX_CAPTURE_BYTES: usize = 8 * 1024 * 1024;

/// Captured result of a finished child process.
pub(crate) struct CommandOutput {
    /// Exit status code, with signal terminations reported as negative values.
    pub(crate) code: i32,
    /// Standard output bytes, truncated to the capture limit.
    pub(crate) stdout: Vec<u8>,
    /// Standard error bytes, truncated to the capture limit.
    pub(crate) stderr: Vec<u8>,
}

/// Run a command with optional standard input and a wall-clock timeout.
pub(crate) fn run_command(
    command: &mut Command,
    input: Option<&[u8]>,
    timeout: Duration,
) -> Result<CommandOutput> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn()?;
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let writer = stdin.map(|mut pipe| {
        let bytes = input.unwrap_or(&[]).to_vec();
        std::thread::spawn(move || -> std::io::Result<()> {
            match pipe.write_all(&bytes) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
                Err(error) => Err(error),
            }
        })
    });
    let stdout_reader =
        stdout.map(|pipe| std::thread::spawn(move || read_bounded(pipe, MAX_CAPTURE_BYTES)));
    let stderr_reader =
        stderr.map(|pipe| std::thread::spawn(move || read_bounded(pipe, MAX_CAPTURE_BYTES)));

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(CodeError::Subprocess("command timed out".to_owned()));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(CodeError::Io(error));
            }
        }
    };

    if let Some(handle) = writer {
        let _ = handle.join();
    }
    let stdout_bytes = join_reader(stdout_reader)?;
    let stderr_bytes = join_reader(stderr_reader)?;
    Ok(CommandOutput {
        code: exit_code(status),
        stdout: stdout_bytes,
        stderr: stderr_bytes,
    })
}

/// Read a stream while retaining at most `limit` bytes.
fn read_bounded<R: Read>(mut reader: R, limit: usize) -> std::io::Result<Vec<u8>> {
    let mut output = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        let remaining = limit.saturating_sub(output.len());
        if remaining > 0 {
            output.extend_from_slice(&buffer[..count.min(remaining)]);
        }
    }
    Ok(output)
}

/// Join a reader thread, converting thread failures into errors.
fn join_reader(
    handle: Option<std::thread::JoinHandle<std::io::Result<Vec<u8>>>>,
) -> Result<Vec<u8>> {
    match handle {
        Some(handle) => match handle.join() {
            Ok(Ok(bytes)) => Ok(bytes),
            Ok(Err(error)) => Err(CodeError::Io(error)),
            Err(_) => Err(CodeError::Subprocess(
                "output reader thread failed".to_owned(),
            )),
        },
        None => Ok(Vec::new()),
    }
}

/// Convert an exit status to a signed code, using negative signals on Unix.
fn exit_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return -signal;
        }
    }
    -1
}

/// Decode captured bytes as UTF-8 text.
pub(crate) fn decode_utf8(bytes: &[u8], label: &str) -> Result<String> {
    String::from_utf8(bytes.to_vec())
        .map_err(|error| CodeError::InvalidUtf8(format!("{label}: {}", error.utf8_error())))
}
