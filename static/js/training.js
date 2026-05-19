// training.js - AI Model Training Console
let logPollingTimer = null;

document.addEventListener("DOMContentLoaded", () => {
    loadJobs();
    
    document.querySelectorAll(".btn-train-large").forEach(btn => {
        btn.addEventListener("click", async () => {
            const modelType = btn.getAttribute("data-model");
            await startTraining(modelType);
        });
    });
});

async function startTraining(modelType) {
    if (logPollingTimer) clearInterval(logPollingTimer);
    
    const terminal = document.getElementById("trainingLog");
    const progress = document.getElementById("trainingProgress");
    const badge = document.getElementById("trainingStatusBadge");
    
    terminal.innerHTML = `<div class="log-line info">&gt; Initializing protocol for module: ${modelType}</div>`;
    progress.style.display = "block";
    badge.className = "status-badge active";
    badge.innerText = "TRAINING";
    window.scrollTo({top: 0, behavior: 'smooth'});
    
    try {
        const formData = new FormData();
        formData.append("model", modelType);
        
        const res = await fetch("/api/train/start", {
            method: "POST",
            body: formData
        });
        
        const data = await res.json();
        if (data.status === "started" || data.status === "already_running") {
            if (window.showToast) window.showToast(`Training ${modelType} started`, "info");
            logPollingTimer = setInterval(pollLogs, 1000);
        } else {
            terminal.innerHTML += `<div class="log-line err">&gt; Error: ${data.message}</div>`;
            cleanupTrainingState();
        }
    } catch (e) {
        terminal.innerHTML += `<div class="log-line err">&gt; Connection error: ${e.message}</div>`;
        cleanupTrainingState();
    }
}

async function pollLogs() {
    try {
        const res = await fetch("/api/train/logs");
        if (!res.ok) return;
        const data = await res.json();
        
        const terminal = document.getElementById("trainingLog");
        if (data.logs.length > 0) {
            terminal.innerHTML = "";
            data.logs.forEach(line => {
                const div = document.createElement("div");
                div.className = line.includes("ERR") ? "log-line err" : "log-line";
                div.innerText = line;
                terminal.appendChild(div);
            });
            terminal.scrollTop = terminal.scrollHeight;
        }
        
        if (!data.is_running) {
            clearInterval(logPollingTimer);
            logPollingTimer = null;
            if (window.showToast) window.showToast("Training Completed", "success");
            cleanupTrainingState();
            loadJobs();
            
            terminal.innerHTML += `<div class="log-line info" style="color:var(--success);">&gt; Pipeline execution finalized automatically. [DONE]</div>`;
        }
        
    } catch (e) {
        console.error("Log fetch error", e);
    }
}

function cleanupTrainingState() {
    document.getElementById("trainingProgress").style.display = "none";
    const badge = document.getElementById("trainingStatusBadge");
    badge.className = "status-badge idle";
    badge.innerText = "IDLE";
}

async function loadJobs() {
    try {
        const res = await fetch("/api/train/status");
        if (!res.ok) return;
        const data = await res.json();
        
        // This relies on having a database of training jobs, but our backend doesn't serve a specific /api/train/history right now.
        // For visual sake, let's parse the current running state. In a real update we'd expose DB fetch.
        const tbody = document.getElementById("jobsList");
        if (!data.is_running) {
            tbody.innerHTML = '<tr><td colspan="5" class="history-placeholder text-center">No active or historical jobs found. (Refresh pending)</td></tr>';
        } else {
            tbody.innerHTML = `
                <tr>
                    <td style="font-family: var(--font-mono);">JOB-${Math.floor(Math.random()*1000)}</td>
                    <td>Currently Executing</td>
                    <td><span class="status-dot status-danger pulse-dot"></span> In Progress</td>
                    <td>Just now</td>
                    <td>-</td>
                </tr>
            `;
        }
    } catch (e) {
         console.error("Job load error", e);
    }
}
