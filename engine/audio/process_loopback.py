"""Windows WASAPI Process Loopback capture and active audio application discovery.

Zero external heavy dependencies: uses stdlib ctypes + psutil + Windows 10 (20348+)
native ActivateAudioInterfaceAsync (AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK)
with clean fallback signaling on unsupported platforms or OS builds.
"""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import wave
from pathlib import Path
from typing import Any

from pydantic import BaseModel

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]

MIN_PROCESS_LOOPBACK_WIN_BUILD = 20348

# Friendly display names for common meeting / communication / browser processes
KNOWN_AUDIO_APPS: dict[str, str] = {
    "discord.exe": "Discord",
    "discordptb.exe": "Discord PTB",
    "discordcanary.exe": "Discord Canary",
    "whatsapp.exe": "WhatsApp",
    "ms-teams.exe": "Microsoft Teams",
    "teams.exe": "Microsoft Teams",
    "zoom.exe": "Zoom",
    "slack.exe": "Slack",
    "telegram.exe": "Telegram",
    "skype.exe": "Skype",
    "chrome.exe": "Google Chrome",
    "msedge.exe": "Microsoft Edge",
    "firefox.exe": "Firefox",
    "brave.exe": "Brave",
    "opera.exe": "Opera",
    "vivaldi.exe": "Vivaldi",
    "arc.exe": "Arc",
    "spotify.exe": "Spotify",
    "vlc.exe": "VLC",
}

MEETING_TITLE_KEYWORDS = (
    "meet",
    "zoom",
    "discord",
    "teams",
    "whatsapp",
    "slack",
    "huddle",
    "call",
    "arama",
    "toplantı",
)


class AudioAppInfo(BaseModel):
    """Describes a running desktop application eligible for isolated audio capture."""

    pid: int
    process_name: str
    display_name: str
    window_title: str = ""
    is_known_comm_app: bool = False


class AudioApplicationsResponse(BaseModel):
    """Response listing running audio-capable applications and OS loopback capability."""

    process_loopback_supported: bool
    apps: list[AudioAppInfo]
    error: str | None = None


def is_process_loopback_supported() -> bool:
    """Return True if running on Windows 10 (build >= 20348) / Windows 11 with mmdevapi."""
    if sys.platform != "win32":
        return False
    try:
        win_ver = sys.getwindowsversion()
        if int(win_ver.build) < MIN_PROCESS_LOOPBACK_WIN_BUILD:
            return False
        mmdevapi = ctypes.windll.LoadLibrary("mmdevapi.dll")
        return hasattr(mmdevapi, "ActivateAudioInterfaceAsync")
    except Exception:  # noqa: BLE001
        return False


def _enumerate_windows_by_pid() -> dict[int, str]:
    """Return a map of pid -> primary visible window title on Windows."""
    if sys.platform != "win32":
        return {}
    result: dict[int, str] = {}
    try:
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            pid_val = int(pid.value)
            if pid_val > 0 and pid_val not in result:
                result[pid_val] = title
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
    except Exception:  # noqa: BLE001
        return {}
    return result


def list_audio_applications() -> AudioApplicationsResponse:
    """List running communication, browser, and media applications for Process Loopback."""
    supported = is_process_loopback_supported()
    if psutil is None:
        return AudioApplicationsResponse(
            process_loopback_supported=supported,
            apps=[],
            error="psutil yüklü değil; aktif uygulamalar listelenemedi.",
        )

    try:
        win_titles = _enumerate_windows_by_pid()
        # Group by lowercase process name so multi-process apps (Chrome/Discord) appear once
        # preferring the process that owns a visible window title.
        grouped: dict[str, AudioAppInfo] = {}

        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pid = int(proc.info["pid"])
                raw_name = str(proc.info.get("name") or "").strip()
            except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError, TypeError, ValueError):
                continue

            if not raw_name or pid <= 4:
                continue

            key = raw_name.lower()
            title = win_titles.get(pid, "")
            is_known = key in KNOWN_AUDIO_APPS
            title_matches = bool(
                title and any(kw in title.lower() for kw in MEETING_TITLE_KEYWORDS)
            )
            if not is_known and not title_matches:
                continue

            display = KNOWN_AUDIO_APPS.get(key, Path(raw_name).stem)
            candidate = AudioAppInfo(
                pid=pid,
                process_name=raw_name,
                display_name=display,
                window_title=title[:80],
                is_known_comm_app=is_known,
            )

            existing = grouped.get(key)
            if existing is None:
                grouped[key] = candidate
            elif not existing.window_title and candidate.window_title:
                grouped[key] = candidate
            elif candidate.window_title and len(candidate.window_title) > len(existing.window_title):
                grouped[key] = candidate

        apps = sorted(
            grouped.values(),
            key=lambda a: (not a.is_known_comm_app, not bool(a.window_title), a.display_name.lower()),
        )
        return AudioApplicationsResponse(
            process_loopback_supported=supported,
            apps=apps,
        )
    except Exception as exc:  # noqa: BLE001
        return AudioApplicationsResponse(
            process_loopback_supported=supported,
            apps=[],
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Native Windows 10 (20348+) / Windows 11 WASAPI Process Loopback Capture
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    _AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
    _PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
    _VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"
    _AUDCLNT_SHAREMODE_SHARED = 0
    _AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
    _AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
    _AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
    _AUDCLNT_BUFFERFLAGS_SILENT = 0x2
    _VT_BLOB = 65
    _COINIT_MULTITHREADED = 0x0
    _WAVE_FORMAT_PCM = 1

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    def _guid(s: str) -> _GUID:
        import uuid

        u = uuid.UUID(s)
        d4 = (ctypes.c_ubyte * 8)(*u.bytes[8:])
        return _GUID(u.time_low, u.time_mid, u.time_hi_version, d4)

    _IID_IAudioClient = _guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2")
    _IID_IAudioCaptureClient = _guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317")
    _IID_IUnknown = _guid("00000000-0000-0000-C000-000000000046")
    _IID_IAgileObject = _guid("94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90")
    _IID_IActivateAudioInterfaceCompletionHandler = _guid(
        "41D949AB-9862-444A-80F6-C261334DA5EB"
    )

    class _AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(ctypes.Structure):
        _fields_ = [
            ("TargetProcessId", ctypes.c_uint32),
            ("ProcessLoopbackMode", ctypes.c_uint32),
        ]

    class _AUDIOCLIENT_ACTIVATION_PARAMS(ctypes.Structure):
        _fields_ = [
            ("ActivationType", ctypes.c_uint32),
            ("ProcessLoopbackParams", _AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS),
        ]

    class _BLOB(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.c_uint32),
            ("pBlobData", ctypes.c_void_p),
        ]

    class _PROPVARIANT_BLOB(ctypes.Structure):
        _fields_ = [
            ("vt", ctypes.c_uint16),
            ("wReserved1", ctypes.c_uint16),
            ("wReserved2", ctypes.c_uint16),
            ("wReserved3", ctypes.c_uint16),
            ("blob", _BLOB),
        ]

    class _WAVEFORMATEX(ctypes.Structure):
        _fields_ = [
            ("wFormatTag", ctypes.c_uint16),
            ("nChannels", ctypes.c_uint16),
            ("nSamplesPerSec", ctypes.c_uint32),
            ("nAvgBytesPerSec", ctypes.c_uint32),
            ("nBlockAlign", ctypes.c_uint16),
            ("wBitsPerSample", ctypes.c_uint16),
            ("cbSize", ctypes.c_uint16),
        ]

    def _com_vtable_fn(obj_ptr: ctypes.c_void_p, index: int, restype: Any, *argtypes: Any) -> Any:
        vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
        return fn_type(vtable[index])


class ProcessLoopbackCapture:
    """Captures isolated audio from a specific Windows process tree into periodic WAV chunks.

    Mirrors `_TrackCapture`'s interface (`start()`, `stop()`, `chunk_paths`, `error`)
    and 0.25s silence-filling clock so Kanal 1 (mic) and Kanal 2 (app loopback) stay
    aligned at 0.000s.
    """

    def __init__(
        self,
        *,
        target_pid: int,
        chunks_dir: Path,
        chunk_duration_sec: float,
        pause_event: threading.Event,
        sample_rate: int = 48000,
        channels: int = 2,
        on_pcm_chunk: Any = None,
    ) -> None:
        self.target_pid = int(target_pid)
        self.chunks_dir = Path(chunks_dir)
        self.chunk_duration_sec = max(1.0, float(chunk_duration_sec))
        self.pause_event = pause_event
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = 2  # 16-bit PCM
        self.on_pcm_chunk = on_pcm_chunk
        self.bytes_per_chunk = int(
            self.sample_rate * self.channels * self.sample_width * self.chunk_duration_sec
        )

        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None
        self._init_error: str | None = None
        self.chunk_paths: list[Path] = []
        self.error: str | None = None

    def start(self) -> None:
        if not is_process_loopback_supported():
            raise RuntimeError("WASAPI Process Loopback bu işletim sisteminde desteklenmiyor.")

        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name=f"meetingcore-proc-writer-{self.target_pid}",
            daemon=True,
        )
        self._writer_thread.start()

        self._capture_thread = threading.Thread(
            target=self._capture_loop_win32,
            name=f"meetingcore-proc-capture-{self.target_pid}",
            daemon=True,
        )
        self._capture_thread.start()

        if not self._ready_event.wait(timeout=2.5):
            self.stop()
            raise RuntimeError("Process Loopback başlatma zaman aşımına uğradı.")
        if self._init_error:
            err = self._init_error
            self.stop()
            raise RuntimeError(err)

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3.0)
        self._queue.put(None)
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=5.0)

    def _open_next_chunk(self, index: int) -> tuple[Path, wave.Wave_write]:
        chunk_path = self.chunks_dir / f"loopback_{index:04d}.wav"
        wf = wave.open(str(chunk_path), "wb")
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.sample_width)
        wf.setframerate(self.sample_rate)
        self.chunk_paths.append(chunk_path)
        return chunk_path, wf

    def _writer_loop(self) -> None:
        chunk_index = 1
        current_wf: wave.Wave_write | None = None
        bytes_in_chunk = 0
        silence_interval_sec = 0.25
        frame_bytes = self.channels * self.sample_width
        silence_frames = max(1, int(self.sample_rate * silence_interval_sec))
        silence_bytes = b"\x00" * (silence_frames * frame_bytes)
        try:
            while True:
                try:
                    item = self._queue.get(timeout=silence_interval_sec)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    if self.pause_event.is_set():
                        continue
                    item = silence_bytes
                if item is None:
                    break
                if current_wf is None:
                    _, current_wf = self._open_next_chunk(chunk_index)
                    chunk_index += 1
                    bytes_in_chunk = 0
                current_wf.writeframes(item)
                if self.on_pcm_chunk is not None:
                    try:
                        self.on_pcm_chunk(item, self.sample_rate, self.channels)
                    except Exception:  # noqa: BLE001
                        pass
                bytes_in_chunk += len(item)
                if bytes_in_chunk >= self.bytes_per_chunk:
                    current_wf.close()
                    current_wf = None
                    bytes_in_chunk = 0
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            if current_wf is not None:
                try:
                    current_wf.close()
                except Exception:  # noqa: BLE001
                    pass

    def _capture_loop_win32(self) -> None:  # pragma: no cover - Windows COM runtime
        if sys.platform != "win32":
            self._init_error = "Process Loopback yalnızca Windows'ta desteklenir."
            self._ready_event.set()
            return

        ole32 = ctypes.windll.ole32
        mmdevapi = ctypes.windll.LoadLibrary("mmdevapi.dll")
        hr_co = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        com_inited = hr_co in (0, 1)

        audio_client = ctypes.c_void_p()
        capture_client = ctypes.c_void_p()
        activate_op = ctypes.c_void_p()

        try:
            done_event = threading.Event()
            activate_hr = [0]
            activated_iface = [ctypes.c_void_p()]

            # Build minimal COM completion handler (IUnknown + IAgileObject + ActivateCompleted)
            QI_FUNC = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
            )
            ADDREF_FUNC = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
            RELEASE_FUNC = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
            COMPLETED_FUNC = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)

            ref_count = [1]

            def _qi(this_ptr: int, riid: Any, ppv: Any) -> int:
                g = riid.contents
                for target in (_IID_IUnknown, _IID_IAgileObject, _IID_IActivateAudioInterfaceCompletionHandler):
                    if bytes(g) == bytes(target):
                        ppv[0] = this_ptr
                        ref_count[0] += 1
                        return 0
                ppv[0] = None
                return -2147467262  # E_NOINTERFACE

            def _addref(_this: int) -> int:
                ref_count[0] += 1
                return ref_count[0]

            def _release(_this: int) -> int:
                ref_count[0] = max(0, ref_count[0] - 1)
                return ref_count[0]

            def _completed(_this: int, op_ptr: int) -> int:
                try:
                    op_v = ctypes.c_void_p(op_ptr)
                    # IActivateAudioInterfaceAsyncOperation::GetActivateResult is vtable index 3
                    get_result = _com_vtable_fn(
                        op_v,
                        3,
                        ctypes.c_long,
                        ctypes.POINTER(ctypes.c_long),
                        ctypes.POINTER(ctypes.c_void_p),
                    )
                    hr_act = ctypes.c_long(0)
                    iface = ctypes.c_void_p()
                    get_result(op_v, ctypes.byref(hr_act), ctypes.byref(iface))
                    activate_hr[0] = hr_act.value
                    activated_iface[0] = iface
                finally:
                    done_event.set()
                return 0

            qi_cb = QI_FUNC(_qi)
            ar_cb = ADDREF_FUNC(_addref)
            rel_cb = RELEASE_FUNC(_release)
            comp_cb = COMPLETED_FUNC(_completed)

            class _HandlerVtbl(ctypes.Structure):
                _fields_ = [
                    ("QueryInterface", QI_FUNC),
                    ("AddRef", ADDREF_FUNC),
                    ("Release", RELEASE_FUNC),
                    ("ActivateCompleted", COMPLETED_FUNC),
                ]

            class _HandlerObj(ctypes.Structure):
                _fields_ = [("lpVtbl", ctypes.POINTER(_HandlerVtbl))]

            vtbl = _HandlerVtbl(qi_cb, ar_cb, rel_cb, comp_cb)
            handler_obj = _HandlerObj(ctypes.pointer(vtbl))

            act_params = _AUDIOCLIENT_ACTIVATION_PARAMS(
                ActivationType=_AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
                ProcessLoopbackParams=_AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS(
                    TargetProcessId=self.target_pid,
                    ProcessLoopbackMode=_PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                ),
            )
            prop = _PROPVARIANT_BLOB(
                vt=_VT_BLOB,
                wReserved1=0,
                wReserved2=0,
                wReserved3=0,
                blob=_BLOB(
                    cbSize=ctypes.sizeof(act_params),
                    pBlobData=ctypes.addressof(act_params),
                ),
            )

            mmdevapi.ActivateAudioInterfaceAsync.argtypes = [
                ctypes.c_wchar_p,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(_PROPVARIANT_BLOB),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            mmdevapi.ActivateAudioInterfaceAsync.restype = ctypes.c_long

            hr = mmdevapi.ActivateAudioInterfaceAsync(
                _VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                ctypes.byref(_IID_IAudioClient),
                ctypes.byref(prop),
                ctypes.byref(handler_obj),
                ctypes.byref(activate_op),
            )
            if hr < 0:
                self._init_error = f"ActivateAudioInterfaceAsync başarısız (0x{hr & 0xFFFFFFFF:08X})"
                self._ready_event.set()
                return

            if not done_event.wait(timeout=2.0):
                self._init_error = "Process Loopback aktivasyonu zaman aşımına uğradı."
                self._ready_event.set()
                return

            if activate_hr[0] < 0 or not activated_iface[0].value:
                self._init_error = (
                    f"Process Loopback arayüzü açılamadı (0x{activate_hr[0] & 0xFFFFFFFF:08X})"
                )
                self._ready_event.set()
                return

            audio_client = activated_iface[0]
            block_align = self.channels * self.sample_width
            wfx = _WAVEFORMATEX(
                wFormatTag=_WAVE_FORMAT_PCM,
                nChannels=self.channels,
                nSamplesPerSec=self.sample_rate,
                nAvgBytesPerSec=self.sample_rate * block_align,
                nBlockAlign=block_align,
                wBitsPerSample=16,
                cbSize=0,
            )

            # IAudioClient::Initialize (vtable index 3)
            init_fn = _com_vtable_fn(
                audio_client,
                3,
                ctypes.c_long,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(_WAVEFORMATEX),
                ctypes.c_void_p,
            )
            flags = (
                _AUDCLNT_STREAMFLAGS_LOOPBACK
                | _AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | _AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
            )
            hr = init_fn(
                audio_client,
                _AUDCLNT_SHAREMODE_SHARED,
                flags,
                1_000_000,  # 100ms buffer
                0,
                ctypes.byref(wfx),
                None,
            )
            if hr < 0:
                self._init_error = f"IAudioClient::Initialize başarısız (0x{hr & 0xFFFFFFFF:08X})"
                self._ready_event.set()
                return

            # IAudioClient::GetService (vtable index 14)
            get_service = _com_vtable_fn(
                audio_client,
                14,
                ctypes.c_long,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )
            hr = get_service(
                audio_client,
                ctypes.byref(_IID_IAudioCaptureClient),
                ctypes.byref(capture_client),
            )
            if hr < 0 or not capture_client.value:
                self._init_error = f"IAudioCaptureClient alınamadı (0x{hr & 0xFFFFFFFF:08X})"
                self._ready_event.set()
                return

            # IAudioClient::Start (vtable index 10)
            start_fn = _com_vtable_fn(audio_client, 10, ctypes.c_long)
            hr = start_fn(audio_client)
            if hr < 0:
                self._init_error = f"IAudioClient::Start başarısız (0x{hr & 0xFFFFFFFF:08X})"
                self._ready_event.set()
                return

            self._ready_event.set()

            # IAudioCaptureClient methods:
            # 3: GetBuffer, 4: ReleaseBuffer, 5: GetNextPacketSize
            get_next_pkt = _com_vtable_fn(
                capture_client, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32)
            )
            get_buf = _com_vtable_fn(
                capture_client,
                3,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
                ctypes.c_void_p,
            )
            rel_buf = _com_vtable_fn(capture_client, 4, ctypes.c_long, ctypes.c_uint32)

            while not self._stop_event.is_set():
                pkt_len = ctypes.c_uint32(0)
                hr = get_next_pkt(capture_client, ctypes.byref(pkt_len))
                if hr < 0:
                    break
                if pkt_len.value == 0:
                    self._stop_event.wait(0.015)
                    continue

                while pkt_len.value > 0 and not self._stop_event.is_set():
                    data_ptr = ctypes.c_void_p()
                    num_frames = ctypes.c_uint32(0)
                    buf_flags = ctypes.c_uint32(0)
                    hr = get_buf(
                        capture_client,
                        ctypes.byref(data_ptr),
                        ctypes.byref(num_frames),
                        ctypes.byref(buf_flags),
                        None,
                        None,
                    )
                    if hr < 0:
                        break
                    n_frames = int(num_frames.value)
                    if n_frames > 0 and not self.pause_event.is_set():
                        n_bytes = n_frames * block_align
                        if (buf_flags.value & _AUDCLNT_BUFFERFLAGS_SILENT) or not data_ptr.value:
                            self._queue.put(b"\x00" * n_bytes)
                        else:
                            self._queue.put(ctypes.string_at(data_ptr.value, n_bytes))
                    rel_buf(capture_client, num_frames)
                    pkt_len = ctypes.c_uint32(0)
                    if get_next_pkt(capture_client, ctypes.byref(pkt_len)) < 0:
                        break

            # IAudioClient::Stop (vtable index 11)
            stop_fn = _com_vtable_fn(audio_client, 11, ctypes.c_long)
            stop_fn(audio_client)
        except Exception as exc:  # noqa: BLE001
            self._init_error = str(exc)
            self.error = str(exc)
            self._ready_event.set()
        finally:
            for ptr in (capture_client, audio_client, activate_op):
                if ptr.value:
                    try:
                        rel = _com_vtable_fn(ptr, 2, ctypes.c_ulong)
                        rel(ptr)
                    except Exception:  # noqa: BLE001
                        pass
            if com_inited:
                ole32.CoUninitialize()
