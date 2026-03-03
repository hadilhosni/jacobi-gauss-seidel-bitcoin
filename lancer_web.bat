@echo off
REM Script de lancement du serveur web

echo.
echo ========================================
echo   LANCEMENT DU SERVEUR WEB
echo ========================================
echo.

REM Vérifier si l'environnement virtuel existe
if not exist ".venv" (
    echo Erreur: L'environnement virtuel n'existe pas!
    echo Veuillez d'abord créer l'environnement et installer les dépendances.
    echo.
    echo Commandes à lancer:
    echo   python -m venv .venv
    echo   .venv\Scripts\activate
    echo   pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

REM Activer l'environnement virtuel
call .venv\Scripts\activate.bat

REM Vérifier que Flask est installé
python -c "import flask" 2>nul
if errorlevel 1 (
    echo Flask n'est pas installé. Installation en cours...
    pip install -r requirements.txt
)

REM Lancer l'application web
echo.
echo Démarrage du serveur Flask...
echo.
echo L'application sera accessible à: http://localhost:5000
echo.
echo Appuyez sur CTRL+C pour arrêter le serveur.
echo.

python app_web.py

pause
