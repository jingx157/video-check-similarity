const resEl = document.getElementById('result');

async function refreshVideos() {
  const r = await fetch('/videos');
  const data = await r.json();
  const wrap = document.getElementById('videos');
  if (!data.videos.length) {
    wrap.innerHTML = '<p class="text-muted">No videos indexed yet.</p>';
    return;
  }
  wrap.innerHTML = '<ul class="list-group">' +
    data.videos.map(v => `
      <li class="list-group-item d-flex justify-content-between align-items-center">
        <span>${v.id}. ${v.name}</span>
        <span class="badge bg-secondary">${v.scenes} scenes</span>
      </li>`).join('') +
    '</ul>';
}

// 🧩 Multi-upload logic
document.getElementById("uploadBtn").onclick = async () => {
  const files = document.getElementById("videoFile").files;
  const checkDuplicate = document.getElementById("checkDuplicate").checked;
  const statusDiv = document.getElementById("uploadStatus");

  if (!files.length) return alert("Select one or more videos first.");
  statusDiv.innerHTML = "";

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const formData = new FormData();
    formData.append("video", file);
    formData.append("check_duplicate", checkDuplicate);

    const status = document.createElement("div");
    status.textContent = `⏳ Uploading ${file.name}...`;
    statusDiv.appendChild(status);

    try {
      const res = await fetch("/upload", { method: "POST", body: formData });
      const data = await res.json();

      // Update result text
      status.textContent = `${file.name} → ${data.message}`;

      // ✅ Add clickable link if provided
      if (data.file_path) {
        const link = document.createElement("a");
        link.href = data.file_path;
        link.textContent = " [Open file]";
        link.target = "_blank";
        status.appendChild(link);
      }
    } catch (err) {
      status.textContent = `${file.name} → ❌ Upload failed`;
      console.error(err);
    }
  }

  refreshVideos();
};

refreshVideos();
