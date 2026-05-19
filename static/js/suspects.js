// suspects.js - Database and Capture Logic
document.addEventListener("DOMContentLoaded", () => {
    loadSuspects();
    
    document.getElementById("addSuspectForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        
        const uid = document.getElementById("suspectInputId").value.trim();
        const name = document.getElementById("suspectInputName").value.trim();
        const role = document.getElementById("suspectInputRole").value;
        const btn = document.getElementById("btnAddSuspect");
        const progress = document.getElementById("captureProgress");
        const feedback = document.getElementById("formFeedback");
        
        if (!uid || !name) return;
        
        btn.disabled = true;
        btn.innerHTML = "<i class='bx bx-loader-alt bx-spin'></i> Capturing...";
        progress.style.display = "block";
        feedback.className = "form-feedback";
        feedback.innerText = "";
        
        try {
            const res = await fetch("/api/suspects/add", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ unique_id: uid, name: name, role: role })
            });
            const data = await res.json();
            
            if (data.success) {
                feedback.className = "form-feedback feedback-success";
                feedback.innerText = data.message || "Successfully captured and registered!";
                document.getElementById("addSuspectForm").reset();
                if (window.showToast) window.showToast("Person Added Successfully", "success");
                loadSuspects();
            } else {
                feedback.className = "form-feedback feedback-error";
                feedback.innerText = data.error || "Failed to capture face.";
                if (window.showToast) window.showToast(data.error || "Capture Failed", "error");
            }
        } catch (err) {
            feedback.className = "form-feedback feedback-error";
            feedback.innerText = "Network error during capture.";
            console.error(err);
        } finally {
            btn.disabled = false;
            btn.innerHTML = "<i class='bx bx-camera'></i> Start Face Capture";
            progress.style.display = "none";
        }
    });
});

async function loadSuspects() {
    try {
        const res = await fetch("/api/suspects");
        const data = await res.json();
        
        const tbody = document.getElementById("suspectDbList");
        tbody.innerHTML = "";
        document.getElementById("dbCount").innerText = `${data.length} persons`;
        
        if (data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="history-placeholder text-center">No suspects registered yet.</td></tr>';
            return;
        }
        
        data.forEach(s => {
            const statusClass = s.role === 'Suspect' ? 'status-danger' : 'status-safe';
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td style="font-family: var(--font-mono);">${s.unique_id}</td>
                <td style="font-weight: 500;">${s.name}</td>
                <td><span class="role-badge ${s.role === 'Suspect' ? 'danger' : 'info'}">${s.role}</span></td>
                <td>${s.face_samples} images</td>
                <td><span class="status-dot ${statusClass}"></span> Active</td>
                <td><button class="btn btn-ghost btn-sm" onclick="deleteSuspect('${s.unique_id}')"><i class='bx bx-trash'></i></button></td>
            `;
            tbody.appendChild(tr);
        });
    } catch (e) {
        console.error("Failed to load suspects", e);
    }
}

async function deleteSuspect(uid) {
    if (!confirm(`Are you sure you want to delete ${uid}?`)) return;
    try {
        const res = await fetch(`/api/suspects/delete/${uid}`, { method: "DELETE" });
        const data = await res.json();
        if (data.success) {
            if (window.showToast) window.showToast("Deleted successfully", "success");
            loadSuspects();
        }
    } catch (e) {
        console.error("Delete failed", e);
    }
}
