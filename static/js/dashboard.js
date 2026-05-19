// dashboard.js - Live Feed and RT Alerts Logic
document.addEventListener("DOMContentLoaded", () => {
    setInterval(pollDashboardStatus, 800);
});

async function pollDashboardStatus() {
    try {
        const res = await fetch("/api/status");
        if (!res.ok) return;
        const data = await res.json();
        if (!data.ready) return;
        
        // Update FPS & Feed Type
        const fps = document.getElementById("fpsDisplay");
        if (fps) fps.innerText = `${data.fps.toFixed(1)} FPS`;
        const feedType = document.getElementById("feedType");
        if (feedType) {
            feedType.innerText = data.using_fallback ? "SYNTHETIC" : "LIVE";
            feedType.className = data.using_fallback ? "tag tag-warning" : "tag tag-live";
        }
        
        // Update Real-Time Detections
        const weaponCount = document.getElementById("weaponCount");
        if (weaponCount) weaponCount.innerText = data.weapon_count;
        
        const violenceConf = document.getElementById("violenceConf");
        if (violenceConf) {
            violenceConf.innerText = `${(data.violence_conf * 100).toFixed(0)}%`;
            if (data.is_violent) {
                document.getElementById("statViolence").className = "stat-item alert-bg-danger";
            } else {
                document.getElementById("statViolence").className = "stat-item";
            }
        }
        
        const faceCount = document.getElementById("faceCount");
        if (faceCount) faceCount.innerText = data.face_count;
        
        // Update Threat Level Card
        const alertBadge = document.getElementById("alertBadge");
        if (alertBadge && data.alert) {
            const level = data.alert.level || "Observe";
            alertBadge.innerText = level.toUpperCase();
            alertBadge.className = `alert-level-badge alert-${level.toLowerCase()}`;
            document.getElementById("alertDesc").innerText = data.alert.description || "No threat detected.";
            
            // Flags
            const flagsDiv = document.getElementById("alertFlags");
            if (flagsDiv) {
                flagsDiv.innerHTML = "";
                const conditions = data.alert.conditions || [];
                conditions.forEach(c => {
                    const sp = document.createElement("span");
                    sp.className = "alert-flag";
                    sp.innerText = c;
                    flagsDiv.appendChild(sp);
                });
            }
        }
        
    } catch (e) {
        console.error("Dashboard poll failed", e);
    }
}
