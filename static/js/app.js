// app.js - Global Logic & Network Sync
document.addEventListener("DOMContentLoaded", () => {
    startClock();
    checkConnectionLoop();
    
    // Fullscreen Toggle
    const btnFs = document.getElementById("btnFullscreen");
    if (btnFs) {
        btnFs.addEventListener("click", () => {
            if (!document.fullscreenElement) {
                document.documentElement.requestFullscreen().catch(err => {
                    showToast(`Error attempting fullscreen: ${err.message}`, "error");
                });
            } else {
                document.exitFullscreen();
            }
        });
    }
});

function startClock() {
    const timeEl = document.getElementById("clock");
    const dateEl = document.getElementById("date");
    if (!timeEl || !dateEl) return;
    setInterval(() => {
        const now = new Date();
        timeEl.innerText = now.toLocaleTimeString('en-US', { hour12: false });
        dateEl.innerText = now.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' });
    }, 1000);
}

// Ensure MNC-level front-to-back resilience
let connectionFailing = false;
async function checkConnectionLoop() {
    const sysDot = document.querySelector("#systemStatus .pulse-dot");
    const sysText = document.querySelector("#systemStatus");
    
    setInterval(async () => {
        try {
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 2000);
            const res = await fetch("/api/status", { signal: controller.signal });
            clearTimeout(timeoutId);
            
            if (res.ok) {
                if (connectionFailing) {
                    connectionFailing = false;
                    showToast("Connection Restored.", "success");
                    if (sysDot) {
                        sysDot.className = "pulse-dot";
                        sysText.innerHTML = '<span class="pulse-dot"></span> LIVE';
                    }
                }
            } else {
                throw new Error("Bad status");
            }
        } catch (e) {
            handleDisconnect(sysDot, sysText);
        }
    }, 3000);
}

function handleDisconnect(sysDot, sysText) {
    if (!connectionFailing) {
        connectionFailing = true;
        showToast("System Disconnected! Attempting to reconnect...", "error");
        if (sysDot) {
            sysText.innerHTML = '<span class="pulse-dot" style="background:#ff3333; animation:none;"></span> OFFLINE';
        }
    }
}

window.showToast = function(msg, type = 'info') {
    const container = document.getElementById('toastContainer');
    if (!container) return;
    
    const div = document.createElement('div');
    div.className = `toast toast-${type}`;
    let icon = "bx-info-circle";
    if (type === "success") icon = "bx-check-circle";
    if (type === "error") icon = "bx-error-circle";
    
    div.innerHTML = `<i class='bx ${icon}'></i> <span>${msg}</span>`;
    container.appendChild(div);
    
    setTimeout(() => {
        div.style.opacity = 0;
        div.style.transform = "translateX(100%)";
        setTimeout(() => div.remove(), 300);
    }, 3000);
};
