/* ============================================
   SCRIPT JAVASCRIPT - FRONTEND
   ============================================ */

// Mise à jour du label omega en temps réel
document.getElementById('omega').addEventListener('change', function() {
    document.getElementById('omega_value').textContent = this.value;
});

// Fonction pour afficher les messages de statut
function showStatus(message, type = 'info') {
    const status = document.getElementById('status');
    status.textContent = message;
    status.className = `status ${type}`;
    
    // Auto-hide après 5 secondes si c'est un succès
    if (type === 'success') {
        setTimeout(() => {
            status.className = 'status';
        }, 5000);
    }
}

// Fonction pour ajouter un loader
function showLoader(element) {
    const loader = document.createElement('div');
    loader.className = 'loading';
    element.appendChild(loader);
    return loader;
}

// Fonction pour basculer entre les tabs
function switchTab(tabName) {
    // Masquer tous les onglets
    const tabs = document.querySelectorAll('.tab-content');
    tabs.forEach(tab => tab.classList.remove('active'));
    
    // Désactiver tous les boutons
    const buttons = document.querySelectorAll('.tab-button');
    buttons.forEach(btn => btn.classList.remove('active'));
    
    // Afficher l'onglet sélectionné
    document.getElementById(tabName).classList.add('active');
    
    // Activer le bouton correspondant (trouver le bouton correkt)
    const activeButton = document.querySelector(`.tab-button[onclick*="${tabName}"]`);
    if (activeButton) {
        activeButton.classList.add('active');
    }
}

// API: Générer les données
async function generateData() {
    const nb_days = parseInt(document.getElementById('nb_days').value);
    const initial_price = parseFloat(document.getElementById('initial_price').value);
    const volatility = parseFloat(document.getElementById('volatility').value);
    
    const container = document.getElementById('overview_chart');
    container.innerHTML = '';
    const loader = showLoader(container);
    
    showStatus('Génération des données...', 'info');
    
    try {
        const response = await fetch('/api/generate-data', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({nb_days, initial_price, volatility})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        
        // Afficher le graphique
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        // Afficher les statistiques
        const statsContainer = document.getElementById('overview_stats');
        statsContainer.innerHTML = '';
        
        Object.entries(data.stats).forEach(([key, value]) => {
            const card = document.createElement('div');
            card.className = 'stat-card';
            
            let label = key.replace(/_/g, ' ').toUpperCase();
            let formatted_value = typeof value === 'number' 
                ? (value > 1000 ? value.toLocaleString() : value.toFixed(4))
                : value;
            
            card.innerHTML = `
                <h3>${label}</h3>
                <div class="value">${formatted_value}</div>
            `;
            statsContainer.appendChild(card);
        });
        
        switchTab('overview');
        showStatus('✅ Données générées avec succès!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}

// API: Construire le système
async function constructSystem() {
    const container = document.getElementById('system_chart');
    container.innerHTML = '';
    const loader = showLoader(container);
    
    showStatus('Construction du système linéaire...', 'info');
    
    try {
        const response = await fetch('/api/construct-system', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        switchTab('system');
        showStatus('✅ Système construit!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}

// API: Appliquer les moindres carrés
async function applyLeastSquares() {
    const container = document.getElementById('least_squares_chart');
    container.style.display = 'block';
    container.innerHTML = '';
    const loader = showLoader(container);
    
    showStatus('Application des moindres carrés...', 'info');
    
    try {
        const response = await fetch('/api/least-squares', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        switchTab('system');
        showStatus('✅ Système réduit par moindres carrés!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}

// API: Jacobi
async function solveJacobi() {
    const max_iterations = parseInt(document.getElementById('max_iterations').value);
    const tolerance = parseFloat(document.getElementById('tolerance').value);
    
    const container = document.getElementById('jacobi_chart');
    const infoBox = document.getElementById('jacobi_info');
    
    container.innerHTML = '';
    infoBox.innerHTML = '';
    
    const loader = showLoader(container);
    
    showStatus('Résolution par Jacobi...', 'info');
    
    try {
        const response = await fetch('/api/solve-jacobi', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({max_iterations, tolerance})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        
        // Afficher l'image
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        // Afficher les infos
        const converged = data.converged ? '✅ OUI' : '❌ NON';
        infoBox.innerHTML = `
            <h3>Résultats - Méthode de Jacobi</h3>
            <p><strong>Convergence:</strong> ${converged}</p>
            <p><strong>Itérations:</strong> ${data.iterations}</p>
            <p><strong>Message:</strong> ${data.message}</p>
            <div class="solution">
                <strong>Solution:</strong><br>
                x₁ (Intercept) = ${data.solution[0].toExponential(4)}<br>
                x₂ (Niveau) = ${data.solution[1].toExponential(4)}<br>
                x₃ (Inflation) = ${data.solution[2].toExponential(4)}<br>
                x₄ (Taux) = ${data.solution[3].toExponential(4)}
            </div>
        `;
        
        switchTab('jacobi');
        showStatus('✅ Jacobi résolu!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}

// API: Gauss-Seidel
async function solveGaussSeidel() {
    const max_iterations = parseInt(document.getElementById('max_iterations').value);
    const tolerance = parseFloat(document.getElementById('tolerance').value);
    
    const container = document.getElementById('gauss-seidel_chart');
    const infoBox = document.getElementById('gauss-seidel_info');
    
    container.innerHTML = '';
    infoBox.innerHTML = '';
    
    const loader = showLoader(container);
    
    showStatus('Résolution par Gauss-Seidel...', 'info');
    
    try {
        const response = await fetch('/api/solve-gauss-seidel', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({max_iterations, tolerance})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        
        // Afficher l'image
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        // Afficher les infos
        const converged = data.converged ? '✅ OUI' : '❌ NON';
        infoBox.innerHTML = `
            <h3>Résultats - Méthode de Gauss-Seidel</h3>
            <p><strong>Convergence:</strong> ${converged}</p>
            <p><strong>Itérations:</strong> ${data.iterations}</p>
            <p><strong>Message:</strong> ${data.message}</p>
            <div class="solution">
                <strong>Solution:</strong><br>
                x₁ (Intercept) = ${data.solution[0].toExponential(4)}<br>
                x₂ (Niveau) = ${data.solution[1].toExponential(4)}<br>
                x₃ (Inflation) = ${data.solution[2].toExponential(4)}<br>
                x₄ (Taux) = ${data.solution[3].toExponential(4)}
            </div>
        `;
        
        switchTab('gauss-seidel');
        showStatus('✅ Gauss-Seidel résolu!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}

// API: SOR
async function solveSOR() {
    const max_iterations = parseInt(document.getElementById('max_iterations').value);
    const tolerance = parseFloat(document.getElementById('tolerance').value);
    const omega = parseFloat(document.getElementById('omega').value);
    
    const container = document.getElementById('sor_chart');
    const infoBox = document.getElementById('sor_info');
    
    container.innerHTML = '';
    infoBox.innerHTML = '';
    
    const loader = showLoader(container);
    
    showStatus(`Résolution par SOR (ω=${omega})...`, 'info');
    
    try {
        const response = await fetch('/api/solve-sor', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({max_iterations, tolerance, omega})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        
        // Afficher l'image
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        // Afficher les infos
        const converged = data.converged ? '✅ OUI' : '❌ NON';
        infoBox.innerHTML = `
            <h3>Résultats - Méthode SOR</h3>
            <p><strong>Paramètre (ω):</strong> ${data.omega}</p>
            <p><strong>Convergence:</strong> ${converged}</p>
            <p><strong>Itérations:</strong> ${data.iterations}</p>
            <p><strong>Message:</strong> ${data.message}</p>
            <div class="solution">
                <strong>Solution:</strong><br>
                x₁ (Intercept) = ${data.solution[0].toExponential(4)}<br>
                x₂ (Niveau) = ${data.solution[1].toExponential(4)}<br>
                x₃ (Inflation) = ${data.solution[2].toExponential(4)}<br>
                x₄ (Taux) = ${data.solution[3].toExponential(4)}
            </div>
        `;
        
        switchTab('sor');
        showStatus('✅ SOR résolu!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}

// API: Comparer les méthodes
async function compareMethods() {
    const container = document.getElementById('comparison_chart');
    container.innerHTML = '';
    
    const loader = showLoader(container);
    
    showStatus('Comparaison des méthodes...', 'info');
    
    try {
        const response = await fetch('/api/compare-methods', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({})
        });
        
        const data = await response.json();
        
        if (!response.ok) throw new Error(data.error);
        
        container.innerHTML = '';
        
        // Afficher l'image
        const img = document.createElement('img');
        img.src = data.chart;
        container.appendChild(img);
        
        switchTab('comparison');
        showStatus('✅ Comparaison effectuée!', 'success');
    } catch (error) {
        container.innerHTML = '';
        showStatus(`❌ Erreur: ${error.message}`, 'error');
    }
}
