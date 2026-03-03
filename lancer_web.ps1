# Script PowerShell de lancement du serveur web

Write-Host ""
Write-Host "========================================"
Write-Host "   LANCEMENT DU SERVEUR WEB" -ForegroundColor Cyan
Write-Host "========================================"
Write-Host ""

# Vérifier si l'environnement virtuel existe
if (-not (Test-Path ".venv")) {
    Write-Host "Erreur: L'environnement virtuel n'existe pas!" -ForegroundColor Red
    Write-Host "Veuillez d'abord créer l'environnement et installer les dépendances." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Commandes à lancer:" -ForegroundColor Green
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\Activate.ps1"
    Write-Host "  pip install -r requirements.txt"
    Write-Host ""
    Read-Host "Appuyez sur Entrée pour continuer"
    exit 1
}

# Activer l'environnement virtuel
& ".\.venv\Scripts\Activate.ps1"

# Vérifier que Flask est installé
try {
    python -c "import flask" 2>$null
} catch {
    Write-Host "Flask n'est pas installé. Installation en cours..." -ForegroundColor Yellow
    pip install -r requirements.txt
}

# Lancer l'application web
Write-Host ""
Write-Host "Démarrage du serveur Flask..." -ForegroundColor Green
Write-Host ""
Write-Host "L'application sera accessible à: http://localhost:5000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Appuyez sur CTRL+C pour arrêter le serveur." -ForegroundColor Yellow
Write-Host ""

python app_web.py

Read-Host "Appuyez sur Entrée pour continuer"
