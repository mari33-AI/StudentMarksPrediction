document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  const errorBox = document.getElementById("form-error");
  const submitBtn = form.querySelector(".btn-predict");
  const btnLabel = submitBtn.querySelector(".btn-label");
  const btnSpinner = submitBtn.querySelector(".btn-spinner");

  const resultWrap = document.getElementById("result-wrap");
  const navResult = document.getElementById("nav-result");

  const SUBJECT_LABELS = {
    maths: "Mathematics",
    science: "Science",
    english: "English",
    computer_science: "Computer Science",
    social_studies: "Social Studies",
  };

  let currentRecordId = null;

  // ---------- Predict ----------
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    hideError();
    setLoading(true);

    const payload = {
      student_name: document.getElementById("student_name").value.trim(),
      roll_number: document.getElementById("roll_number").value.trim(),
      semester: document.getElementById("semester").value,
      attendance: document.getElementById("attendance").value,
      study_hours: document.getElementById("study_hours").value,
      maths: document.getElementById("maths").value,
      science: document.getElementById("science").value,
      english: document.getElementById("english").value,
      computer_science: document.getElementById("computer_science").value,
      social_studies: document.getElementById("social_studies").value,
    };

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();

      if (!res.ok) {
        throw new Error(data.error || "Something went wrong while predicting.");
      }

      renderResult(data);
      await loadHistory();
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    btnSpinner.hidden = !isLoading;
    btnLabel.textContent = isLoading ? "Predicting..." : "Predict Result";
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = false;
  }
  function hideError() {
    errorBox.hidden = true;
  }

  function renderResult(data) {
    currentRecordId = data.id;

    document.getElementById("res-name").textContent = data.student_name;
    document.getElementById("res-roll").textContent = data.roll_number;
    document.getElementById("res-sem").textContent = data.semester;
    document.getElementById("res-date").textContent = data.timestamp;

    const subjBody = document.getElementById("res-subjects");
    subjBody.innerHTML = "";
    Object.entries(data.subject_marks).forEach(([key, val]) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${SUBJECT_LABELS[key] || key}</td><td>${Number(val).toFixed(1)}</td>`;
      subjBody.appendChild(tr);
    });

    document.getElementById("res-attendance").textContent = `${data.attendance}%`;
    document.getElementById("res-studyhours").textContent = data.study_hours;

    document.getElementById("res-grade").textContent = data.grade;
    document.getElementById("res-pct").textContent = `${data.predicted_percentage}%`;

    const statusEl = document.getElementById("res-status");
    statusEl.textContent = data.status;
    statusEl.className = "status-badge " + (data.status === "Pass" ? "pass" : "fail");

    document.getElementById("res-remarks").textContent = data.remarks;

    resultWrap.hidden = false;
    navResult.classList.remove("disabled");
    resultWrap.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------- PDF download ----------
  document.getElementById("download-pdf-btn").addEventListener("click", () => {
    if (!currentRecordId) return;
    window.location.href = `/download_pdf/${currentRecordId}`;
  });

  // ---------- New prediction ----------
  document.getElementById("new-prediction-btn").addEventListener("click", () => {
    form.reset();
    resultWrap.hidden = true;
    document.getElementById("predict-section").scrollIntoView({ behavior: "smooth" });
  });

  // ---------- History ----------
  const historyBody = document.getElementById("history-body");
  const searchInput = document.getElementById("history-search");
  let historyCache = [];

  async function loadHistory() {
    try {
      const res = await fetch("/history");
      const data = await res.json();
      historyCache = data;
      renderHistory(data);
    } catch (err) {
      console.error("Failed to load history", err);
    }
  }

  function renderHistory(rows) {
    historyBody.innerHTML = "";
    if (!rows || rows.length === 0) {
      historyBody.innerHTML = `<tr class="empty-row"><td colspan="8">No predictions yet. Run one above to see it here.</td></tr>`;
      return;
    }

    rows.forEach((r) => {
      const tr = document.createElement("tr");
      const statusClass = r.status === "Pass" ? "pass" : "fail";
      tr.innerHTML = `
        <td>${escapeHtml(r.student_name)}</td>
        <td class="mono">${escapeHtml(String(r.roll_number))}</td>
        <td>${escapeHtml(String(r.semester))}</td>
        <td class="mono">${Number(r.predicted_percentage).toFixed(2)}%</td>
        <td><span class="badge-grade">${escapeHtml(r.grade)}</span></td>
        <td><span class="badge-status ${statusClass}">${escapeHtml(r.status)}</span></td>
        <td>${escapeHtml(r.timestamp)}</td>
        <td><a class="pdf-link" href="/download_pdf/${r.id}">Download</a></td>
      `;
      historyBody.appendChild(tr);
    });
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  searchInput.addEventListener("input", () => {
    const q = searchInput.value.trim().toLowerCase();
    if (!q) {
      renderHistory(historyCache);
      return;
    }
    const filtered = historyCache.filter(
      (r) =>
        String(r.student_name).toLowerCase().includes(q) ||
        String(r.roll_number).toLowerCase().includes(q)
    );
    renderHistory(filtered);
  });

  document.getElementById("clear-history-btn").addEventListener("click", async () => {
    if (!confirm("Clear all prediction history? This cannot be undone.")) return;
    try {
      await fetch("/clear_history", { method: "POST" });
      await loadHistory();
    } catch (err) {
      console.error("Failed to clear history", err);
    }
  });

  // initial load
  loadHistory();
});
