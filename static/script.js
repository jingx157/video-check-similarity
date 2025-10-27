// Load directory
document.getElementById("loadBtn").onclick = async () => {
  const path = document.getElementById("videoDir").value.trim();
  const s = document.getElementById("dirStatus");
  if (!path) return alert("Please enter directory path");
  s.innerHTML = "⏳ Loading...";
  const res = await fetch("/load_dir", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  const data = await res.json();
  if (data.status === "done") {
    s.innerHTML = data.videos.map(v => `${v.file} → ${v.status}`).join("<br>");
  } else s.innerHTML = `⚠️ ${data.message}`;
};

// Check videos
document.getElementById("checkBtn").onclick = async () => {
  const files = document.getElementById("videoFile").files;
  const div = document.getElementById("uploadStatus");
  div.innerHTML = "";

  for (let file of files) {
    const form = new FormData();
    form.append("video", file);
    const s = document.createElement("div");
    s.textContent = `⏳ Checking ${file.name}...`;
    div.appendChild(s);

    const r = await fetch("/check_video", { method: "POST", body: form });
    const d = await r.json();
    s.textContent = `${file.name} → ${d.message}`;

    // Add "Open" button for duplicates
    if (d.status === "duplicate" && d.match_path) {
      const btn = document.createElement("button");
      btn.textContent = "📂 Open Matched File";
      btn.className = "btn btn-sm btn-outline-secondary ms-2";
      btn.onclick = async () => {
        await fetch(`/open_local?path=${encodeURIComponent(d.match_path)}`);
      };
      s.appendChild(btn);
    }
  }
};

// Add videos to DB
document.getElementById("addBtn").onclick = async () => {
  const files = document.getElementById("videoFile").files;
  const div = document.getElementById("uploadStatus");
  for (let file of files) {
    const form = new FormData();
    form.append("video", file);
    const s = document.createElement("div");
    s.textContent = `⬆️ Adding ${file.name}...`;
    div.appendChild(s);
    const r = await fetch("/add_checked", { method: "POST", body: form });
    const d = await r.json();
    s.textContent = `${file.name} → ${d.message}`;
  }
};
