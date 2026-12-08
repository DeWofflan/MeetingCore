(function () {
  "use strict";

  const PIN_KEY = "mc_remote_pin";
  let currentPin = sessionStorage.getItem(PIN_KEY) || "";
  let ws = null;
  let reconnectTimer = null;
  let toastTimer = null;

  const pinView = document.getElementById("pin-view");
  const remoteView = document.getElementById("remote-view");
  const pinForm = document.getElementById("pin-form");
  const pinInput = document.getElementById("pin-input");
  const pinError = document.getElementById("pin-error");
  const wsPill = document.getElementById("ws-pill");
  const btnLogout = document.getElementById("btn-logout");
  const toastEl = document.getElementById("toast");

  const recDot = document.getElementById("rec-dot");
  const recStateLabel = document.getElementById("rec-state-label");
  const recTimer = document.getElementById("rec-timer");
  const recTitleActive = document.getElementById("rec-title-active");
  const idleTitleWrap = document.getElementById("idle-title-wrap");
  const meetingTitleInput = document.getElementById("meeting-title");
  const controlsGrid = document.querySelector(".controls-grid");
  const btnStart = document.getElementById("btn-start");
  const btnPause = document.getElementById("btn-pause");
  const btnResume = document.getElementById("btn-resume");
  const btnStop = document.getElementById("btn-stop");

  const bmCount = document.getElementById("bm-count");
  const bmHint = document.getElementById("bm-hint");
  const bmButtons = Array.from(document.querySelectorAll(".quick-bm"));
  const bmForm = document.getElementById("bm-form");
  const bmNoteInput = document.getElementById("bm-note");
  const bmSubmit = document.getElementById("bm-submit");
  const bmList = document.getElementById("bm-list");

  const uploadForm = document.getElementById("upload-form");
  const uploadTitleInput = document.getElementById("upload-title");
  const uploadFileInput = document.getElementById("upload-file");
  const btnUpload = document.getElementById("btn-upload");

  const jobsCount = document.getElementById("jobs-count");
  const jobsList = document.getElementById("jobs-list");

  function showToast(message, isError) {
    toastEl.textContent = message;
    toastEl.className = "toast " + (isError ? "toast-error" : "toast-info");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      toastEl.classList.add("hidden");
    }, 4000);
  }

  function formatDuration(totalSec) {
    const safe = Math.max(0, Math.floor(Number(totalSec) || 0));
    const hrs = Math.floor(safe / 3600);
    const mins = Math.floor((safe % 3600) / 60);
    const secs = safe % 60;
    const pad = function (n) {
      return String(n).padStart(2, "0");
    };
    return hrs > 0 ? pad(hrs) + ":" + pad(mins) + ":" + pad(secs) : pad(mins) + ":" + pad(secs);
  }

  function statusMeta(status) {
    const map = {
      RECORDING: ["KAYITTA", "badge-info"],
      PAUSED: ["DURAKLATILDI", "badge-warn"],
      QUEUED: ["KUYRUKTA", "badge-warn"],
      PROCESSING_AUDIO: ["İŞLENİYOR", "badge-info"],
      READY_FOR_AGENT: ["ANALİZE HAZIR", "badge-ok"],
      ANALYZING: ["ANALİZ EDİLİYOR", "badge-info"],
      STAGING_READY: ["TASLAK HAZIR", "badge-ok"],
      CANCELLED: ["İPTAL", "badge-muted"],
      FAILED: ["HATA", "badge-error"],
    };
    return map[status] || [status, "badge-muted"];
  }

  function setWsBadge(text, cls) {
    wsPill.textContent = text;
    wsPill.className = "pill " + cls;
  }

  function clearSession(reason) {
    currentPin = "";
    sessionStorage.removeItem(PIN_KEY);
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (ws) {
      ws.close();
      ws = null;
    }
    remoteView.classList.add("hidden");
    btnLogout.classList.add("hidden");
    pinView.classList.remove("hidden");
    setWsBadge("Bağlı Değil", "pill-muted");
    if (reason) {
      pinError.textContent = reason;
      pinError.classList.remove("hidden");
    } else {
      pinError.classList.add("hidden");
    }
  }

  async function apiFetch(path, options) {
    const opts = options || {};
    const headers = Object.assign({}, opts.headers || {}, {
      "X-Remote-Pin": currentPin,
    });
    const res = await fetch(path, Object.assign({}, opts, { headers: headers }));
    if (res.status === 401) {
      clearSession("PIN geçersiz veya yenilendi. Lütfen yeni PIN girin.");
      throw new Error("Yetkisiz (401)");
    }
    if (!res.ok) {
      let detail = "HTTP " + res.status;
      try {
        const data = await res.json();
        if (data && data.detail) detail = data.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  function renderSnapshot(snapshot) {
    const rec = snapshot.recorder || { state: "idle", elapsed_sec: 0 };
    const bookmarks = snapshot.bookmarks || [];
    const jobs = snapshot.jobs || [];

    recTimer.textContent = formatDuration(rec.elapsed_sec);

    if (rec.state === "recording") {
      recDot.className = "rec-dot live";
      recStateLabel.textContent = "KAYITTA";
      recTitleActive.textContent = rec.title || rec.job_id || "Aktif Kayıt";
      idleTitleWrap.classList.add("hidden");
      controlsGrid.classList.add("two-col");
      btnStart.classList.add("hidden");
      btnPause.classList.remove("hidden");
      btnResume.classList.add("hidden");
      btnStop.classList.remove("hidden");
    } else if (rec.state === "paused") {
      recDot.className = "rec-dot paused";
      recStateLabel.textContent = "DURAKLATILDI";
      recTitleActive.textContent = rec.title || rec.job_id || "Duraklatılmış Kayıt";
      idleTitleWrap.classList.add("hidden");
      controlsGrid.classList.add("two-col");
      btnStart.classList.add("hidden");
      btnPause.classList.add("hidden");
      btnResume.classList.remove("hidden");
      btnStop.classList.remove("hidden");
    } else {
      recDot.className = "rec-dot";
      recStateLabel.textContent = "HAZIR";
      recTitleActive.textContent = "Aktif toplantı kaydı yok";
      idleTitleWrap.classList.remove("hidden");
      controlsGrid.classList.remove("two-col");
      btnStart.classList.remove("hidden");
      btnPause.classList.add("hidden");
      btnResume.classList.add("hidden");
      btnStop.classList.add("hidden");
    }

    const canBookmark = rec.state === "recording" || rec.state === "paused";
    bmButtons.forEach(function (btn) {
      btn.disabled = !canBookmark;
    });
    bmNoteInput.disabled = !canBookmark;
    bmSubmit.disabled = !canBookmark;
    bmHint.textContent = canBookmark
      ? "Tek dokunuşla aktif kayda zaman damgası ekleyin."
      : "Yer imi eklemek için önce kaydı başlatın.";

    bmCount.textContent = bookmarks.length + " işaret";
    bmList.innerHTML = "";
    bookmarks.slice().reverse().forEach(function (bm) {
      const li = document.createElement("li");
      li.className = "item-row";
      const top = document.createElement("div");
      top.className = "item-top";

      const ts = document.createElement("span");
      ts.className = "ts-chip";
      ts.textContent = bm.timestamp_str;

      const label = document.createElement("span");
      label.className = "badge badge-info";
      label.textContent = bm.label;

      top.appendChild(ts);
      top.appendChild(label);
      li.appendChild(top);

      if (bm.note) {
        const note = document.createElement("div");
        note.className = "muted";
        note.style.margin = "0";
        note.textContent = bm.note;
        li.appendChild(note);
      }
      bmList.appendChild(li);
    });

    jobsCount.textContent = jobs.length + " iş";
    jobsList.innerHTML = "";
    if (jobs.length === 0) {
      const empty = document.createElement("li");
      empty.className = "muted";
      empty.textContent = "Henüz kuyrukta iş yok.";
      jobsList.appendChild(empty);
    } else {
      jobs.slice(0, 10).forEach(function (job) {
        const li = document.createElement("li");
        li.className = "item-row";
        const top = document.createElement("div");
        top.className = "item-top";

        const title = document.createElement("strong");
        title.style.fontSize = "13px";
        title.textContent = job.title || job.id;

        const meta = statusMeta(job.status);
        const badge = document.createElement("span");
        badge.className = "badge " + meta[1];
        badge.textContent = meta[0];

        top.appendChild(title);
        top.appendChild(badge);
        li.appendChild(top);

        const track = document.createElement("div");
        track.className = "progress-track";
        const fill = document.createElement("div");
        fill.className = "progress-fill";
        fill.style.width = Math.max(0, Math.min(100, Number(job.progress) || 0)) + "%";
        track.appendChild(fill);
        li.appendChild(track);

        jobsList.appendChild(li);
      });
    }
  }

  function connectWebSocket() {
    if (!currentPin) return;
    if (ws) {
      ws.close();
      ws = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = proto + "//" + window.location.host + "/ws/status?pin=" + encodeURIComponent(currentPin);
    setWsBadge("Bağlanıyor...", "pill-warn");

    ws = new WebSocket(wsUrl);
    ws.onopen = function () {
      setWsBadge("Canlı", "pill-ok");
    };
    ws.onmessage = function (ev) {
      try {
        const payload = JSON.parse(ev.data);
        if (payload && payload.type === "status") {
          renderSnapshot(payload);
        }
      } catch (_) {}
    };
    ws.onclose = function (ev) {
      if (ev.code === 4401) {
        clearSession("Oturum PIN'i geçersiz veya yenilendi.");
        return;
      }
      setWsBadge("Yeniden Bağlanıyor", "pill-warn");
      if (currentPin) {
        reconnectTimer = setTimeout(connectWebSocket, 2500);
      }
    };
    ws.onerror = function () {
      setWsBadge("Bağlantı Hatası", "pill-warn");
    };
  }

  async function enterRemote(pin) {
    currentPin = pin;
    try {
      await apiFetch("/api/remote/verify-pin", { method: "POST" });
      sessionStorage.setItem(PIN_KEY, pin);
      pinError.classList.add("hidden");
      pinView.classList.add("hidden");
      remoteView.classList.remove("hidden");
      btnLogout.classList.remove("hidden");

      const initial = await apiFetch("/api/remote/status", { method: "GET" });
      renderSnapshot(initial);
      connectWebSocket();
    } catch (err) {
      clearSession(err instanceof Error ? err.message : "PIN doğrulanamadı.");
    }
  }

  pinForm.addEventListener("submit", function (ev) {
    ev.preventDefault();
    const cleaned = (pinInput.value || "").replace(/\D/g, "").slice(0, 6);
    if (cleaned.length !== 6) {
      pinError.textContent = "Lütfen 6 haneli sayısal PIN girin.";
      pinError.classList.remove("hidden");
      return;
    }
    void enterRemote(cleaned);
  });

  btnLogout.addEventListener("click", function () {
    clearSession("");
    pinInput.value = "";
  });

  btnStart.addEventListener("click", async function () {
    btnStart.disabled = true;
    try {
      const title = (meetingTitleInput.value || "").trim() || null;
      await apiFetch("/api/remote/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: title }),
      });
      meetingTitleInput.value = "";
      showToast("Kayıt başlatıldı.", false);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Kayıt başlatılamadı.", true);
    } finally {
      btnStart.disabled = false;
    }
  });

  btnPause.addEventListener("click", async function () {
    try {
      await apiFetch("/api/remote/pause", { method: "POST" });
      showToast("Kayıt duraklatıldı.", false);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Duraklatılamadı.", true);
    }
  });

  btnResume.addEventListener("click", async function () {
    try {
      await apiFetch("/api/remote/resume", { method: "POST" });
      showToast("Kayıt devam ediyor.", false);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Devam ettirilemedi.", true);
    }
  });

  btnStop.addEventListener("click", async function () {
    btnStop.disabled = true;
    try {
      await apiFetch("/api/remote/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_enqueue: true }),
      });
      showToast("Kayıt sonlandırıldı ve kuyruğa eklendi.", false);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Kayıt durdurulamadı.", true);
    } finally {
      btnStop.disabled = false;
    }
  });

  async function submitBookmark(label, note) {
    try {
      const bm = await apiFetch("/api/remote/bookmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: label, note: note || "" }),
      });
      showToast(bm.timestamp_str + " " + bm.label + " eklendi.", false);
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send("refresh");
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Yer imi eklenemedi.", true);
    }
  }

  bmButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const label = btn.getAttribute("data-label") || "Önemli An";
      void submitBookmark(label, (bmNoteInput.value || "").trim());
      bmNoteInput.value = "";
    });
  });

  bmForm.addEventListener("submit", function (ev) {
    ev.preventDefault();
    const note = (bmNoteInput.value || "").trim();
    if (!note) return;
    void submitBookmark("Not", note);
    bmNoteInput.value = "";
  });

  uploadForm.addEventListener("submit", async function (ev) {
    ev.preventDefault();
    const file = uploadFileInput.files && uploadFileInput.files[0];
    if (!file) {
      showToast("Lütfen bir ses dosyası seçin.", true);
      return;
    }
    btnUpload.disabled = true;
    btnUpload.textContent = "Gönderiliyor...";
    try {
      const formData = new FormData();
      formData.append("file", file);
      const title = (uploadTitleInput.value || "").trim();
      if (title) formData.append("title", title);
      formData.append("auto_enqueue", "true");

      const job = await apiFetch("/api/remote/upload", {
        method: "POST",
        body: formData,
      });
      uploadFileInput.value = "";
      uploadTitleInput.value = "";
      showToast("Kuyruğa eklendi: " + (job.title || job.id), false);
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send("refresh");
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Dosya yüklenemedi.", true);
    } finally {
      btnUpload.disabled = false;
      btnUpload.textContent = "PC Kuyruğuna Gönder";
    }
  });

  // Auto-reconnect if PIN is already stored in sessionStorage
  if (currentPin && /^\d{6}$/.test(currentPin)) {
    void enterRemote(currentPin);
  }
})();
