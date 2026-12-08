use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{Manager, RunEvent, State, WindowEvent};

#[cfg(target_os = "windows")]
use std::os::windows::io::AsRawHandle;
#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[cfg(target_os = "windows")]
mod win_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_info_class: u32,
            lp_job_object_info: *const c_void,
            cb_job_object_info_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct KillOnCloseJob {
        handle: *mut c_void,
    }

    // SAFETY: Win32 job handles can be transferred across threads and closed once.
    unsafe impl Send for KillOnCloseJob {}

    impl KillOnCloseJob {
        pub fn attach(process_handle: *mut c_void) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(null_mut(), null_mut());
                if job.is_null() {
                    return None;
                }
                let mut info: JobObjectExtendedLimitInformation = zeroed();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&info as *const JobObjectExtendedLimitInformation).cast(),
                    size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 || AssignProcessToJobObject(job, process_handle) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self { handle: job })
            }
        }
    }

    impl Drop for KillOnCloseJob {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }
}

const DEFAULT_PORT: u16 = 8765;

struct ManagedEngine {
    url: String,
    child: Option<Child>,
    #[cfg(target_os = "windows")]
    job: Option<win_job::KillOnCloseJob>,
}

impl ManagedEngine {
    fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            let pid = child.id();

            #[cfg(target_os = "windows")]
            {
                let mut kill_cmd = Command::new("taskkill");
                kill_cmd
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .creation_flags(CREATE_NO_WINDOW);
                let _ = kill_cmd.status();
            }

            let _ = child.kill();
            let _ = child.wait();
        }

        #[cfg(target_os = "windows")]
        {
            self.job.take();
        }
    }
}

impl Drop for ManagedEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Clone)]
struct EngineState {
    inner: Arc<Mutex<ManagedEngine>>,
}

impl EngineState {
    fn shutdown(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.shutdown();
        }
    }
}

#[tauri::command]
fn get_engine_url(state: State<'_, EngineState>) -> String {
    state
        .inner
        .lock()
        .map(|guard| guard.url.clone())
        .unwrap_or_else(|_| format!("http://127.0.0.1:{DEFAULT_PORT}"))
}

fn select_available_port() -> u16 {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", DEFAULT_PORT)) {
        drop(listener);
        return DEFAULT_PORT;
    }

    TcpListener::bind(("127.0.0.1", 0))
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .unwrap_or(DEFAULT_PORT)
}

fn has_engine_entrypoint(dir: &Path) -> bool {
    dir.join("engine").join("api").join("main.py").is_file()
}

fn resolve_project_root() -> PathBuf {
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            candidates.push(ancestor.to_path_buf());
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            candidates.push(ancestor.to_path_buf());
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for ancestor in manifest_dir.ancestors() {
        candidates.push(ancestor.to_path_buf());
    }

    for candidate in candidates {
        if has_engine_entrypoint(&candidate) {
            return candidate;
        }
    }

    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_python_executable(project_root: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    let venv_python = project_root.join(".venv").join("Scripts").join("python.exe");

    #[cfg(not(target_os = "windows"))]
    let venv_python = project_root.join(".venv").join("bin").join("python");

    if venv_python.is_file() {
        venv_python
    } else {
        PathBuf::from("python")
    }
}

fn spawn_python_engine(port: u16) -> Option<Child> {
    let project_root = resolve_project_root();
    let python_bin = resolve_python_executable(&project_root);

    let mut cmd = Command::new(python_bin);
    cmd.current_dir(&project_root)
        .env("MEETINGCORE_PORT", port.to_string())
        .args([
            "-m",
            "uvicorn",
            "engine.api.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            &port.to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    cmd.spawn().ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = select_available_port();
    let engine_url = format!("http://127.0.0.1:{port}");
    let child = spawn_python_engine(port);
    #[cfg(target_os = "windows")]
    let job = child
        .as_ref()
        .and_then(|c| win_job::KillOnCloseJob::attach(c.as_raw_handle()));

    let engine_state = EngineState {
        inner: Arc::new(Mutex::new(ManagedEngine {
            url: engine_url,
            child,
            #[cfg(target_os = "windows")]
            job,
        })),
    };

    let state_for_events = engine_state.clone();

    let app = tauri::Builder::default()
        .manage(engine_state)
        .invoke_handler(tauri::generate_handler![get_engine_url])
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::CloseRequested { .. } | WindowEvent::Destroyed) {
                let state = window.state::<EngineState>();
                state.shutdown();
            }
        })
        .build(tauri::generate_context!())
        .expect("Failed to build MeetingCore desktop application");

    app.run(move |_app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            state_for_events.shutdown();
        }
    });
}
