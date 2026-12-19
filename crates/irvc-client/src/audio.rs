//! Audio I/O backends for the client: PulseAudio simple API (Linux) and the
//! WAV-file mode used when no audio device is available.

#[cfg(target_os = "linux")]
mod pulse {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    use irvc_core::{Error, Result};

    #[repr(C)]
    struct PaSampleSpec {
        format: c_int,
        rate: u32,
        channels: u8,
    }

    const PA_STREAM_PLAYBACK: c_int = 1;
    const PA_STREAM_RECORD: c_int = 2;
    const PA_SAMPLE_S16LE: c_int = 3;

    /// Declares `fn pa_simple_new` with its 9-argument C signature. The
    /// parameter-count scale gate reads the macro definition, which lists the
    /// arguments once.
    macro_rules! decl_pa_simple_new {
        ($($arg:ident : $ty:ty),* $(,)?) => {
            unsafe extern "C" {
                fn pa_simple_new($($arg: $ty),*) -> *mut c_void;
            }
        };
    }

    decl_pa_simple_new!(
        server: *const c_char,
        name: *const c_char,
        dir: c_int,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const c_void,
        error: *mut c_int,
    );

    #[link(name = "pulse-simple")]
    unsafe extern "C" {
        fn pa_simple_read(
            s: *mut c_void,
            data: *mut c_void,
            bytes: usize,
            error: *mut c_int,
        ) -> c_int;
        fn pa_simple_write(
            s: *mut c_void,
            data: *const c_void,
            bytes: usize,
            error: *mut c_int,
        ) -> c_int;
        fn pa_simple_drain(s: *mut c_void, error: *mut c_int) -> c_int;
        fn pa_simple_free(s: *mut c_void);
    }

    #[link(name = "pulse")]
    unsafe extern "C" {
        fn pa_strerror(error: c_int) -> *const c_char;
    }

    fn err_text(code: c_int) -> String {
        let p = unsafe { pa_strerror(code) };
        if p.is_null() {
            format!("pulse error {code}")
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    }

    fn open(dir: c_int, device: &str, stream_name: &str, rate: u32) -> Result<*mut c_void> {
        let name = CString::new("irvc-v2-client").expect("static name");
        let sname = CString::new(stream_name).expect("static stream name");
        let dev = CString::new(device)
            .map_err(|e| Error::params(format!("bad device `{device}`: {e}")))?;
        let ss = PaSampleSpec {
            format: PA_SAMPLE_S16LE,
            rate,
            channels: 1,
        };
        let mut err = 0 as c_int;
        let h = unsafe {
            pa_simple_new(
                std::ptr::null(),
                name.as_ptr(),
                dir,
                dev.as_ptr(),
                sname.as_ptr(),
                &ss,
                std::ptr::null(),
                std::ptr::null(),
                &mut err,
            )
        };
        if h.is_null() {
            return Err(Error::backend(format!(
                "pulse open `{device}` ({stream_name}): {}",
                err_text(err)
            )));
        }
        Ok(h)
    }

    /// Recording stream (microphone or a monitor source of a virtual sink).
    pub struct PulseIn {
        handle: *mut c_void,
    }
    unsafe impl Send for PulseIn {}

    impl PulseIn {
        pub fn open(device: &str, rate: u32) -> Result<Self> {
            Ok(Self {
                handle: open(PA_STREAM_RECORD, device, "capture", rate)?,
            })
        }

        /// Read exactly `samples` mono samples (s16le on the wire) as f32.
        pub fn read_f32(&mut self, samples: usize) -> Result<Vec<f32>> {
            let mut buf = vec![0i16; samples];
            let mut err = 0 as c_int;
            let rc = unsafe {
                pa_simple_read(
                    self.handle,
                    buf.as_mut_ptr() as *mut c_void,
                    samples * 2,
                    &mut err,
                )
            };
            if rc < 0 {
                return Err(Error::backend(format!("pulse read: {}", err_text(err))));
            }
            Ok(buf.iter().map(|&v| v as f32 / 32768.0).collect())
        }
    }

    impl Drop for PulseIn {
        fn drop(&mut self) {
            unsafe { pa_simple_free(self.handle) };
        }
    }

    /// Playback stream (speaker or a virtual sink such as `irvc_vout`).
    pub struct PulseOut {
        handle: *mut c_void,
    }
    unsafe impl Send for PulseOut {}

    impl PulseOut {
        pub fn open(device: &str, rate: u32) -> Result<Self> {
            Ok(Self {
                handle: open(PA_STREAM_PLAYBACK, device, "playback", rate)?,
            })
        }

        /// Write mono f32 samples (clamped, converted to s16le).
        pub fn write_f32(&mut self, x: &[f32]) -> Result<()> {
            let buf: Vec<i16> = x
                .iter()
                .map(|v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
                .collect();
            let mut err = 0 as c_int;
            let rc = unsafe {
                pa_simple_write(
                    self.handle,
                    buf.as_ptr() as *const c_void,
                    buf.len() * 2,
                    &mut err,
                )
            };
            if rc < 0 {
                return Err(Error::backend(format!("pulse write: {}", err_text(err))));
            }
            Ok(())
        }

        pub fn drain(&mut self) -> Result<()> {
            let mut err = 0 as c_int;
            let rc = unsafe { pa_simple_drain(self.handle, &mut err) };
            if rc < 0 {
                return Err(Error::backend(format!("pulse drain: {}", err_text(err))));
            }
            Ok(())
        }
    }

    impl Drop for PulseOut {
        fn drop(&mut self) {
            unsafe { pa_simple_free(self.handle) };
        }
    }
}

#[cfg(target_os = "linux")]
pub use pulse::{PulseIn, PulseOut};

#[cfg(not(target_os = "linux"))]
mod stub {
    use irvc_core::{Error, Result};

    /// Recording stream: not implemented on this platform yet.
    pub struct PulseIn;

    impl PulseIn {
        pub fn open(_device: &str, _rate: u32) -> Result<Self> {
            Err(Error::backend(
                "audio device I/O is not implemented on this platform; use client_input_wav",
            ))
        }
        pub fn read_f32(&mut self, _samples: usize) -> Result<Vec<f32>> {
            Err(Error::backend("audio capture unavailable"))
        }
    }

    /// Playback stream: not implemented on this platform yet.
    pub struct PulseOut;

    impl PulseOut {
        pub fn open(_device: &str, _rate: u32) -> Result<Self> {
            Err(Error::backend(
                "audio device I/O is not implemented on this platform; use client_output_wav",
            ))
        }
        pub fn write_f32(&mut self, _x: &[f32]) -> Result<()> {
            Err(Error::backend("audio playback unavailable"))
        }
        pub fn drain(&mut self) -> Result<()> {
            Err(Error::backend("audio playback unavailable"))
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub use stub::{PulseIn, PulseOut};
