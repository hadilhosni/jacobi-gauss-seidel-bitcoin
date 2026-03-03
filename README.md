# 🪙 Bitcoin Trading & Analysis Platform

Application d'analyse Bitcoin avec méthodes numériques (Jacobi, Gauss-Seidel, SOR) pour résoudre des systèmes linéaires.

---

## 📦 Prérequis

**Python 3.7+** - [Télécharger ici](https://www.python.org/)

Installer les dépendances (ouvrir CMD ou PowerShell ou Terminal) :
```bash
pip install -r requirements.txt
```

**💡 Si `pip` ne fonctionne pas, essayez :**
```bash
python -m pip install -r requirements.txt
```
ou
```bash
py -m pip install -r requirements.txt
```

---

## 🚀 Lancement

### ⚡ Méthode Rapide (Windows)

**Interface Web :**
```
Double-clic sur : lancer_web.bat
```
→ Ouvrir http://localhost:5000

**Interface Desktop :**
```
Double-clic sur : lancer.bat
```

### 💻 Méthode Terminal

**🌐 Interface Web :**
```bash
python app_web.py
```
→ Ouvrir http://localhost:5000

**🖥️ Interface Desktop :**
```bash
python main.py
```

---

## 📖 Utilisation

1. Générer les données Bitcoin (30-365 jours)
2. Cliquer sur "Résoudre" → Lance 3 méthodes itératives
3. Explorer les résultats (graphiques, matrices, convergence)

---

## 🎯 Fonctionnalités

- 📊 Graphiques : Prix Bitcoin, rendements, volume
- 🔢 Matrices : A (nb_jours × 4), A^T·A (4×4)
- 🔄 Méthodes : Jacobi, Gauss-Seidel, SOR (ω ajustable)
- 📈 Comparaison : Performance et convergence
- ⚙️ Configuration : Paramètres économiques modifiables

**Système résolu :** A^T·A·x = A^T·b (moindres carrés)

---

## 🔧 Dépannage

| Problème | Solution |
|----------|----------|
| Python non reconnu | Installer depuis [python.org](https://www.python.org/) ou essayer `py` |
| Dépendances manquantes | `pip install -r requirements.txt` |
| Port 5000 occupé | `netstat -ano \| findstr :5000` puis `taskkill /PID [num] /F` |
| Tkinter erreur | Linux: `sudo apt-get install python3-tk` ou **utiliser version Web** |

---

## 👨‍💻 Auteur

Projet d'Analyse Numérique - 1ING 2025/2026  
Honsi Hadil • Sebai Arij • Hanafi Balkis
---
