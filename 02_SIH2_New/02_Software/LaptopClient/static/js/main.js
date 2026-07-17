const socket = io();

// Variables for global scope
let map, robotMarker, spectralChart;

// --- Initialize Map ONLY if the map div exists (Map Page) ---
if (document.getElementById('map')) {
    map = L.map('map').setView([26.9530, 75.8460], 18);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 19,
        attribution: '© OpenStreetMap'
    }).addTo(map);
    robotMarker = L.marker([26.9530, 75.8460]).addTo(map);
}

// --- Initialize Chart ONLY if the canvas exists (Dashboard Page) ---
if (document.getElementById('spectralChart')) {
    const ctx = document.getElementById('spectralChart').getContext('2d');
    spectralChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R'],
            datasets: [{
                label: 'Optical Intensity',
                data: new Array(18).fill(0),
                backgroundColor: '#58a6ff' // Updated color to match theme
            }]
        },
        options: {
            responsive: true,
            animation: false, 
            scales: { y: { beginAtZero: true, max: 120 } }
        }
    });
}

// --- Handle Incoming Real-Time Data ---
// --- Handle Incoming Real-Time Data ---
socket.on('update_data', function(msg) {
    // Dashboard Data Update
    if (document.getElementById('sys-status')) {
        document.getElementById('sys-status').innerText = msg.telemetry.status;
        document.getElementById('sys-bat').innerText = msg.telemetry.battery;
        document.getElementById('sys-lat').innerText = msg.telemetry.latitude;
        document.getElementById('sys-lon').innerText = msg.telemetry.longitude;
        
        // AI Updates
        const aiText = document.getElementById('ai-class');
        const aiConfText = document.getElementById('ai-conf-text');
        const aiConfBar = document.getElementById('ai-conf-bar');
        
        aiText.innerText = msg.ai_prediction.class;
        aiConfText.innerText = msg.ai_prediction.confidence + '%';
        aiConfBar.style.width = msg.ai_prediction.confidence + '%';

        // Color coding AI results based on Tailwind colors
        if(msg.ai_prediction.class === "Clean Water") {
            aiText.className = "text-2xl font-bold tracking-wide transition-colors duration-300 text-[#39FF14]"; // cyber-green
        } else if(msg.ai_prediction.class === "Plastic Detected") {
            aiText.className = "text-2xl font-bold tracking-wide transition-colors duration-300 text-[#FF003C]"; // cyber-alert
        } else {
            aiText.className = "text-2xl font-bold tracking-wide transition-colors duration-300 text-[#f59e0b]"; // amber
        }

        // Chart Update
        spectralChart.data.datasets[0].data = msg.spectral_bands;
        spectralChart.update();
    }

    // Map Update
    if (document.getElementById('map')) {
        const newLatLng = new L.LatLng(msg.telemetry.latitude, msg.telemetry.longitude);
        robotMarker.setLatLng(newLatLng);
        map.panTo(newLatLng, {animate: true});
    }
});
// --- Send Commands ---
function sendCommand(commandStr) {
    socket.emit('robot_command', {cmd: commandStr});
    console.log("Sent: " + commandStr);
}