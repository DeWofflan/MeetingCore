use std::fs::{self, OpenOptions};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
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
const KEYCHAIN_SERVICE: &str = "org.meetingcore.desktop";

struct ManagedEngine {
    port: u16,
    url: String,
    child: Option<Child>,
    #[cfg(target_os = "windows")]
    job: Option<win_job::KillOnCloseJob>,
}

impl ManagedEngine {
    fn is_child_alive(&mut self) -> bool {
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(None) => return true,
                Ok(Some(_)) | Err(_) => {
                    self.child = None;
                    #[cfg(target_os = "windows")]
                    {
                        self.job.take();
                    }
                    return false;
                }
            }
        }
        false
    }

    fn respawn(&mut self) -> String {
        self.shutdown();
        let port = select_available_port();
        let url = format!("http://127.0.0.1:{port}");
        let child = spawn_python_engine(port);
        #[cfg(target_os = "windows")]
        let job = child
            .as_ref()
            .and_then(|c| win_job::KillOnCloseJob::attach(c.as_raw_handle()));

        self.port = port;
        self.url = url.clone();
        self.child = child;
        #[cfg(target_os = "windows")]
        {
            self.job = job;
        }
        url
    }

    fn ensure_running(&mut self) -> String {
        if self.is_child_alive() {
            return self.url.clone();
        }
        self.respawn()
    }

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

#[tauri::command]
fn ensure_engine_running(state: State<'_, EngineState>) -> String {
    state
        .inner
        .lock()
        .map(|mut guard| guard.ensure_running())
        .unwrap_or_else(|_| format!("http://127.0.0.1:{DEFAULT_PORT}"))
}

#[tauri::command]
fn restart_engine(state: State<'_, EngineState>) -> String {
    state
        .inner
        .lock()
        .map(|mut guard| guard.respawn())
        .unwrap_or_else(|_| format!("http://127.0.0.1:{DEFAULT_PORT}"))
}

#[tauri::command]
fn save_secret(key: String, value: String) -> Result<(), String> {
    let trimmed_key = key.trim();
    if trimmed_key.is_empty() {
        return Err("Anahtar adı boş olamaz.".to_string());
    }
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, trimmed_key)
        .map_err(|e| format!("OS Keychain girişi oluşturulamadı: {e}"))?;
    entry
        .set_password(&value)
        .map_err(|e| format!("Anahtar OS Keychain kasasına kaydedilemedi: {e}"))?;
    Ok(())
}

#[tauri::command]
fn get_secret(key: String) -> Result<Option<String>, String> {
    let trimmed_key = key.trim();
    if trimmed_key.is_empty() {
        return Ok(None);
    }
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, trimmed_key)
        .map_err(|e| format!("OS Keychain girişi açılamadı: {e}"))?;
    match entry.get_password() {
        Ok(secret) => Ok(Some(secret)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(format!("Anahtar OS Keychain kasasından okunamadı: {e}")),
    }
}

#[tauri::command]
fn delete_secret(key: String) -> Result<(), String> {
    let trimmed_key = key.trim();
    if trimmed_key.is_empty() {
        return Ok(());
    }
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, trimmed_key)
        .map_err(|e| format!("OS Keychain girişi açılamadı: {e}"))?;
    match entry.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(format!("Anahtar OS Keychain kasasından silinemedi: {e}")),
    }
}

fn toggle_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        if window.is_visible().unwrap_or(false) {
            let _ = window.hide();
        } else {
            let _ = window.show();
            let _ = window.unminimize();
            let _ = window.set_focus();
        }
    }
}

fn is_port_truly_free(port: u16) -> bool {
    let any_ok = TcpListener::bind(("0.0.0.0", port)).ok();
    if any_ok.is_none() {
        return false;
    }
    drop(any_ok);
    let local_ok = TcpListener::bind(("127.0.0.1", port)).ok();
    local_ok.is_some()
}

fn select_available_port() -> u16 {
    for port in DEFAULT_PORT..(DEFAULT_PORT + 35) {
        if is_port_truly_free(port) {
            return port;
        }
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

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            candidates.push(ancestor.to_path_buf());
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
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
    {
        for rel in [
            [".venv", "Scripts", "python.exe"],
            ["venv", "Scripts", "python.exe"],
        ] {
            let candidate = project_root.join(rel[0]).join(rel[1]).join(rel[2]);
            if candidate.is_file() {
                return candidate;
            }
        }
        PathBuf::from("python")
    }

    #[cfg(not(target_os = "windows"))]
    {
        for rel in [[".venv", "bin", "python"], ["venv", "bin", "python"]] {
            let candidate = project_root.join(rel[0]).join(rel[1]).join(rel[2]);
            if candidate.is_file() {
                return candidate;
            }
        }
        PathBuf::from("python3")
    }
}

fn open_sidecar_log(project_root: &Path) -> Option<fs::File> {
    let logs_dir = project_root.join("workspace_data").join("logs");
    fs::create_dir_all(&logs_dir).ok()?;
    OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(logs_dir.join("engine_sidecar.log"))
        .ok()
}

fn spawn_python_engine(port: u16) -> Option<Child> {
    let project_root = resolve_project_root();
    let python_bin = resolve_python_executable(&project_root);

    let (stdout_cfg, stderr_cfg) = match open_sidecar_log(&project_root) {
        Some(log_file) => match log_file.try_clone() {
            Ok(err_file) => (Stdio::from(log_file), Stdio::from(err_file)),
            Err(_) => (Stdio::from(log_file), Stdio::null()),
        },
        None => (Stdio::null(), Stdio::null()),
    };

    let mut cmd = Command::new(python_bin);
    cmd.current_dir(&project_root)
        .env("PYTHONPATH", &project_root)
        .env("MEETINGCORE_PORT", port.to_string())
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .args([
            "-m",
            "uvicorn",
            "engine.api.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            &port.to_string(),
        ])
        .stdout(stdout_cfg)
        .stderr(stderr_cfg);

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
            port,
            url: engine_url,
            child,
            #[cfg(target_os = "windows")]
            job,
        })),
    };

    let state_for_events = engine_state.clone();

    let app = tauri::Builder::default()
        .manage(engine_state)
        .setup(|app| {
            let toggle_item =
                MenuItem::with_id(app, "toggle", "Göster / Gizle", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Çıkış", true, None::<&str>)?;
            let tray_menu = Menu::with_items(app, &[&toggle_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::with_id("meetingcore-tray")
                .tooltip("MeetingCore")
                .menu(&tray_menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app_handle, event| match event.id.as_ref() {
                    "toggle" => toggle_main_window(app_handle),
                    "quit" => {
                        let state = app_handle.state::<EngineState>();
                        state.shutdown();
                        app_handle.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        toggle_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }

            tray_builder.build(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_engine_url,
            ensure_engine_running,
            restart_engine,
            save_secret,
            get_secret,
            delete_secret
        ])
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
