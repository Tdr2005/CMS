// history.js - Alert History Pagination and Filtering
document.addEventListener("DOMContentLoaded", () => {
    loadHistory();
    
    document.getElementById("btnRefreshHistory").addEventListener("click", loadHistory);
    document.getElementById("filterLevel").addEventListener("change", loadHistory);
});

async function loadHistory() {
    try {
        const res = await fetch("/api/alerts");
        if (!res.ok) throw new Error("Network response was not ok");
        const data = await res.json();
        
        const filterVal = document.getElementById("filterLevel").value;
        const tbody = document.getElementById("historyList");
        tbody.innerHTML = "";
        
        const filtered = filterVal === "ALL" 
            ? data 
            : data.filter(a => a.level === filterVal);
            
        if (filtered.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="history-placeholder text-center">No alert records found.</td></tr>';
            return;
        }
        
        filtered.forEach(a => {
            const tr = document.createElement("tr");
            let badgeClass = "badge-observe";
            if (a.level === "Warning") badgeClass = "badge-warning";
            if (a.level === "Caution") badgeClass = "badge-caution";
            if (a.level === "Danger")  badgeClass = "badge-danger";
            
            const timeStr = new Date(a.timestamp).toLocaleString('en-US', { hour12: false });
            
            tr.innerHTML = `
                <td style="font-family: var(--font-mono); font-size: 13px; color: var(--text-muted);">#${a.id.toString().padStart(4, '0')}</td>
                <td style="font-family: var(--font-mono); font-size: 13px;">${timeStr}</td>
                <td><span class="role-badge ${badgeClass}">${a.level.toUpperCase()}</span></td>
                <td>${a.description}</td>
                <td>${a.suspect_id ? `<i class='bx bx-user-check' style="color:var(--primary)"></i> Identified` : `<i class='bx bx-user-x' style="color:var(--text-muted)"></i> Unknown`}</td>
                <td class="text-center" style="font-size: 18px;">
                    ${a.flags.includes('WD') ? `<i class='bx bx-target-lock' style='color:#ff3333' title='Weapon'></i>` : ''}
                    ${a.flags.includes('Fl') ? `<i class='bx bx-bolt-circle' style='color:#ff9900' title='Violence'></i>` : ''}
                    ${a.flags.includes('FD') ? `<i class='bx bx-face' style='color:#00e5ff' title='Face'></i>` : ''}
                </td>
            `;
            tbody.appendChild(tr);
        });
        
    } catch (e) {
        console.error("Failed to load history", e);
        if (window.showToast) window.showToast("Failed to sync database logs", "error");
    }
}
