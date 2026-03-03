"""
Application d'Analyse Numérique - Résolution de Systèmes Linéaires par Méthodes Itératives
Interface Pédagogique - Bitcoin & Facteurs Économiques
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd
from iterative_methods import solve_jacobi, solve_gauss_seidel, solve_sor
from data_generator import generate_bitcoin_data, generate_economic_factors


class AnalysisApp:
    def __init__(self, root):
        self.root = root
        self.root.title("📊 Analyse Numérique - Méthodes Itératives | Système Linéaire Ax = b")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.nb_days = tk.IntVar(value=100)
        self.max_iterations = tk.IntVar(value=100)
        self.tolerance = tk.DoubleVar(value=1e-6)
        self.omega = tk.DoubleVar(value=1.5)
        
        # Données
        self.bitcoin_data = None
        self.economic_data = None
        self.matrix_A = None
        self.vector_b = None
        self.matrix_A_square = None
        self.vector_b_adjusted = None
        self.methods_results = {}
        
        self.setup_styles()
        self.create_ui()
        
    def setup_styles(self):
        """Configure les styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Couleurs
        bg_main = '#f0f0f0'
        bg_frame = '#ffffff'
        fg_text = '#333333'
        
        style.configure('TFrame', background=bg_main)
        style.configure('TLabel', background=bg_main, foreground=fg_text)
        style.configure('Title.TLabel', font=('Arial', 14, 'bold'), foreground='#1f77b4')
        style.configure('Subtitle.TLabel', font=('Arial', 11, 'bold'), foreground='#ff7f0e')
        style.configure('TButton', font=('Arial', 10))
        
    def create_ui(self):
        """Crée l'interface principale"""
        # Frame principal
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header
        self.create_header(main_frame)
        
        # Notebook avec onglets
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Onglets
        self.create_tab_01_donnees()
        self.create_tab_02_matrice()
        self.create_tab_03_jacobi()
        self.create_tab_04_gauss_seidel()
        self.create_tab_05_sor()
        self.create_tab_06_comparaison()
        self.create_tab_07_parametres()
        
    def create_header(self, parent):
        """En-tête avec contrôles principaux"""
        header = ttk.LabelFrame(parent, text="⚙️ Paramètres & Contrôle", padding=10)
        header.pack(fill=tk.X, pady=(0, 10))
        
        # Première ligne
        row1 = ttk.Frame(header)
        row1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row1, text="Nombre de jours:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        ttk.Spinbox(row1, from_=30, to=365, textvariable=self.nb_days, width=8).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(row1, text="Max itérations:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        ttk.Spinbox(row1, from_=10, to=1000, textvariable=self.max_iterations, width=8).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(row1, text="Tolérance:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        ttk.Entry(row1, textvariable=self.tolerance, width=10).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(row1, text="Omega (SOR):", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        ttk.Scale(row1, from_=0.1, to=2.0, orient=tk.HORIZONTAL, variable=self.omega, 
                 length=100).pack(side=tk.LEFT, padx=5)
        ttk.Label(row1, textvariable=self.omega, width=5).pack(side=tk.LEFT, padx=2)
        
        # Deuxième ligne - Boutons
        row2 = ttk.Frame(header)
        row2.pack(fill=tk.X, pady=5)
        
        ttk.Button(row2, text="1️⃣ Générer Données", 
                  command=self.generate_data).pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="2️⃣ Construire A et b", 
                  command=self.construct_system).pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="3️⃣ Moindres Carrés", 
                  command=self.apply_least_squares).pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="4️⃣ Résoudre Jacobi", 
                  command=self.solve_jacobi).pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="5️⃣ Résoudre Gauss-Seidel", 
                  command=self.solve_gauss_seidel).pack(side=tk.LEFT, padx=5)
        ttk.Button(row2, text="6️⃣ Résoudre SOR", 
                  command=self.solve_sor).pack(side=tk.LEFT, padx=5)
        
    def create_tab_01_donnees(self):
        """Onglet 1: Données Bitcoin"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='📊 1. Données Bitcoin')
        
        canvas_frame = ttk.Frame(frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.data_canvas_frame = canvas_frame
        
    def create_tab_02_matrice(self):
        """Onglet 2: Matrice A et Moindres Carrés"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='🔢 2. Matrices A & A^T·A')
        
        # Split en deux
        left = ttk.LabelFrame(frame, text="Matrice A (n × 4)", padding=5)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.matrix_a_text = scrolledtext.ScrolledText(left, height=25, width=50, 
                                                       font=('Courier', 8))
        self.matrix_a_text.pack(fill=tk.BOTH, expand=True)
        
        right = ttk.LabelFrame(frame, text="Matrice A^T·A (4 × 4)", padding=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.matrix_ata_text = scrolledtext.ScrolledText(right, height=25, width=40, 
                                                        font=('Courier', 9))
        self.matrix_ata_text.pack(fill=tk.BOTH, expand=True)
        
    def create_tab_03_jacobi(self):
        """Onglet 3: Méthode Jacobi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='🔵 3. Jacobi')
        
        self.create_method_tab(frame, 'jacobi')
        
    def create_tab_04_gauss_seidel(self):
        """Onglet 4: Méthode Gauss-Seidel"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='🟢 4. Gauss-Seidel')
        
        self.create_method_tab(frame, 'gauss_seidel')
        
    def create_tab_05_sor(self):
        """Onglet 5: Méthode SOR"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='🟡 5. SOR')
        
        self.create_method_tab(frame, 'sor')
        
    def create_method_tab(self, parent, method):
        """Crée un onglet pour une méthode itérative"""
        # Split vertical
        top = ttk.Frame(parent)
        top.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Gauche: Résultats
        left = ttk.LabelFrame(top, text="📊 Résultats & Solution", padding=5)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        result_text = scrolledtext.ScrolledText(left, height=15, width=40, font=('Courier', 9))
        result_text.pack(fill=tk.BOTH, expand=True)
        setattr(self, f'{method}_result_text', result_text)
        
        # Droite: Historique
        right = ttk.LabelFrame(top, text="🔄 Historique Itérations", padding=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        iter_text = scrolledtext.ScrolledText(right, height=15, width=40, font=('Courier', 8))
        iter_text.pack(fill=tk.BOTH, expand=True)
        setattr(self, f'{method}_iter_text', iter_text)
        
        # Graphiques
        bottom = ttk.Frame(parent)
        bottom.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        setattr(self, f'{method}_graph_frame', bottom)
        
    def create_tab_06_comparaison(self):
        """Onglet 6: Comparaison des méthodes"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='📈 6. Comparaison')
        
        # Tableau comparatif
        top = ttk.LabelFrame(frame, text="📊 Tableau Comparatif", padding=10)
        top.pack(fill=tk.X, padx=10, pady=10)
        
        self.comparison_text = scrolledtext.ScrolledText(top, height=8, font=('Courier', 10))
        self.comparison_text.pack(fill=tk.BOTH, expand=True)
        
        # Graphiques
        bottom = ttk.Frame(frame)
        bottom.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.comparison_graph_frame = bottom
        
    def create_tab_07_parametres(self):
        """Onglet 7: Paramètres personnalisés"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text='⚙️ 7. Paramètres')
        
        info = ttk.Label(frame, text="Modifier les paramètres de génération", 
                        font=('Arial', 11, 'bold'))
        info.pack(pady=10)
        
        # Paramètres
        params_frame = ttk.LabelFrame(frame, text="Paramètres Bitcoin", padding=10)
        params_frame.pack(fill=tk.X, padx=20, pady=10)
        
        self.custom_params = {}
        params = [
            ('Nombre de jours', 'nb_days', 100),
            ('Prix initial (USD)', 'init_price', 45000),
            ('Volatilité (%)', 'volatility', 2),
        ]
        
        for label, key, default in params:
            ttk.Label(params_frame, text=label).grid(row=len(params), column=0, sticky='e', padx=5)
            var = tk.DoubleVar(value=default)
            self.custom_params[key] = var
            ttk.Entry(params_frame, textvariable=var, width=20).grid(row=len(params), column=1, padx=5)
        
        # Facteurs économiques
        eco_frame = ttk.LabelFrame(frame, text="Facteurs Économiques", padding=10)
        eco_frame.pack(fill=tk.X, padx=20, pady=10)
        
        eco_params = [
            ('Inflation (%)', 'inflation', 2.5),
            ('Taux directeur (%)', 'interest', 1.5),
            ('Croissance PIB (%)', 'gdp', 3.0),
        ]
        
        for label, key, default in eco_params:
            ttk.Label(eco_frame, text=label).grid(row=len(eco_params), column=0, sticky='e', padx=5)
            var = tk.DoubleVar(value=default)
            self.custom_params[key] = var
            ttk.Entry(eco_frame, textvariable=var, width=20).grid(row=len(eco_params), column=1, padx=5)
        
        ttk.Button(frame, text="Appliquer", command=self.apply_custom_params).pack(pady=20)
        
    # Méthodes de calcul
    def generate_data(self):
        """Génère les données Bitcoin"""
        try:
            nb_days = self.nb_days.get()
            self.bitcoin_data = generate_bitcoin_data(nb_days)
            self.economic_data = generate_economic_factors(nb_days)
            
            self.display_bitcoin_data()
            messagebox.showinfo("✅ Succès", f"Données générées pour {nb_days} jours")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))
            
    def display_bitcoin_data(self):
        """Affiche les graphiques Bitcoin"""
        for widget in self.data_canvas_frame.winfo_children():
            widget.destroy()
            
        fig = Figure(figsize=(13, 6), dpi=100)
        
        # Prix
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(self.bitcoin_data.index, self.bitcoin_data['close'], 'b-', label='Close')
        ax1.fill_between(self.bitcoin_data.index, self.bitcoin_data['low'], 
                        self.bitcoin_data['high'], alpha=0.3)
        ax1.set_title('💰 Prix Bitcoin')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Rendements
        ax2 = fig.add_subplot(2, 2, 2)
        colors = ['g' if x > 0 else 'r' for x in self.bitcoin_data['returns']]
        ax2.bar(range(len(self.bitcoin_data)), self.bitcoin_data['returns'], color=colors, alpha=0.7)
        ax2.set_title('📈 Rendements quotidiens')
        ax2.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax2.grid(True, alpha=0.3)
        
        # Volume
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.bar(range(len(self.bitcoin_data)), self.bitcoin_data['volume'], color='c', alpha=0.7)
        ax3.set_title('💹 Volume')
        ax3.grid(True, alpha=0.3)
        
        # Prix moyen
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(self.bitcoin_data.index, self.bitcoin_data['avg_price'], 'orange', linewidth=2)
        ax4.set_title('📊 Prix moyen')
        ax4.grid(True, alpha=0.3)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.data_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def construct_system(self):
        """Construit la matrice A et le vecteur b"""
        try:
            if self.bitcoin_data is None:
                messagebox.showerror("❌ Erreur", "Générez d'abord les données!")
                return
                
            nb_days = len(self.bitcoin_data)
            
            # Matrice A
            self.matrix_A = np.column_stack([
                np.ones(nb_days),
                self.bitcoin_data['avg_price'].values / 10000,
                self.economic_data['inflation'].values,
                self.economic_data['interest_rate'].values,
            ])
            
            # Vecteur b
            self.vector_b = self.bitcoin_data['returns'].values
            
            self.display_matrices()
            messagebox.showinfo("✅ Succès", f"Système A ({self.matrix_A.shape[0]}×{self.matrix_A.shape[1]}) construit")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))
            
    def display_matrices(self):
        """Affiche les matrices A et b"""
        # Matrice A
        self.matrix_a_text.delete(1.0, tk.END)
        self.matrix_a_text.insert(1.0, "Matrice A (premières et dernières lignes):\n")
        self.matrix_a_text.insert(tk.END, "="*48 + "\n")
        
        for i in range(min(5, len(self.matrix_A))):
            row = " ".join([f"{v:10.4f}" for v in self.matrix_A[i]])
            self.matrix_a_text.insert(tk.END, f"{row}\n")
            
        if len(self.matrix_A) > 10:
            self.matrix_a_text.insert(tk.END, " ..." + " "*40 + "\n")
            for i in range(len(self.matrix_A)-5, len(self.matrix_A)):
                row = " ".join([f"{v:10.4f}" for v in self.matrix_A[i]])
                self.matrix_a_text.insert(tk.END, f"{row}\n")
        
        self.matrix_a_text.insert(tk.END, "\nVecteur b (rendements) - premiers éléments:\n")
        for i in range(min(10, len(self.vector_b))):
            self.matrix_a_text.insert(tk.END, f"b[{i}] = {self.vector_b[i]:10.6f}\n")
            
    def apply_least_squares(self):
        """Applique les moindres carrés"""
        try:
            if self.matrix_A is None:
                messagebox.showerror("❌ Erreur", "Construisez d'abord le système!")
                return
                
            self.matrix_A_square = self.matrix_A.T @ self.matrix_A
            self.vector_b_adjusted = self.matrix_A.T @ self.vector_b
            
            # Afficher A^T·A
            self.matrix_ata_text.delete(1.0, tk.END)
            self.matrix_ata_text.insert(1.0, "Matrice A^T·A (4×4):\n")
            self.matrix_ata_text.insert(tk.END, "="*38 + "\n")
            
            for i in range(len(self.matrix_A_square)):
                row = " ".join([f"{v:12.4e}" for v in self.matrix_A_square[i]])
                self.matrix_ata_text.insert(tk.END, f"{row}\n")
                
            self.matrix_ata_text.insert(tk.END, "\nVecteur A^T·b:\n")
            for i in range(len(self.vector_b_adjusted)):
                self.matrix_ata_text.insert(tk.END, f"{self.vector_b_adjusted[i]:12.4e}\n")
                
            messagebox.showinfo("✅ Succès", "Moindres carrés appliqués: A^T·A·x = A^T·b")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))
            
    def solve_jacobi(self):
        """Résout par Jacobi"""
        try:
            if self.matrix_A_square is None:
                messagebox.showerror("❌ Erreur", "Appliquez d'abord les moindres carrés!")
                return
                
            x, hist, conv, n_iter = solve_jacobi(
                self.matrix_A_square, self.vector_b_adjusted,
                max_iter=self.max_iterations.get(),
                tol=self.tolerance.get()
            )
            
            self.methods_results['jacobi'] = {
                'solution': x, 'history': hist, 'converged': conv, 'iterations': n_iter
            }
            
            self.display_method_results('jacobi')
            messagebox.showinfo("✅ Jacobi", f"Convergé en {n_iter} itérations" if conv else "Pas de convergence")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))
            
    def solve_gauss_seidel(self):
        """Résout par Gauss-Seidel"""
        try:
            if self.matrix_A_square is None:
                messagebox.showerror("❌ Erreur", "Appliquez d'abord les moindres carrés!")
                return
                
            x, hist, conv, n_iter = solve_gauss_seidel(
                self.matrix_A_square, self.vector_b_adjusted,
                max_iter=self.max_iterations.get(),
                tol=self.tolerance.get()
            )
            
            self.methods_results['gauss_seidel'] = {
                'solution': x, 'history': hist, 'converged': conv, 'iterations': n_iter
            }
            
            self.display_method_results('gauss_seidel')
            messagebox.showinfo("✅ Gauss-Seidel", f"Convergé en {n_iter} itérations" if conv else "Pas de convergence")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))
            
    def solve_sor(self):
        """Résout par SOR"""
        try:
            if self.matrix_A_square is None:
                messagebox.showerror("❌ Erreur", "Appliquez d'abord les moindres carrés!")
                return
                
            x, hist, conv, n_iter = solve_sor(
                self.matrix_A_square, self.vector_b_adjusted,
                omega=self.omega.get(),
                max_iter=self.max_iterations.get(),
                tol=self.tolerance.get()
            )
            
            self.methods_results['sor'] = {
                'solution': x, 'history': hist, 'converged': conv, 'iterations': n_iter
            }
            
            self.display_method_results('sor')
            messagebox.showinfo("✅ SOR", f"Convergé en {n_iter} itérations" if conv else "Pas de convergence")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))
            
    def display_method_results(self, method):
        """Affiche les résultats d'une méthode"""
        data = self.methods_results[method]
        result_text = getattr(self, f'{method}_result_text')
        iter_text = getattr(self, f'{method}_iter_text')
        graph_frame = getattr(self, f'{method}_graph_frame')
        
        # Résultats
        result_text.delete(1.0, tk.END)
        result_text.insert(1.0, f"MÉTHODE: {method.upper()}\n")
        result_text.insert(tk.END, "="*35 + "\n\n")
        result_text.insert(tk.END, f"Convergence: {'✅ OUI' if data['converged'] else '❌ NON'}\n")
        result_text.insert(tk.END, f"Itérations: {data['iterations']}\n\n")
        result_text.insert(tk.END, "Solution x:\n")
        result_text.insert(tk.END, "-"*35 + "\n")
        
        for i, val in enumerate(data['solution']):
            result_text.insert(tk.END, f"x[{i+1}] = {val:12.8f}\n")
        
        # Historique
        iter_text.delete(1.0, tk.END)
        iter_text.insert(1.0, "HISTORIQUE ITÉRATIONS\n")
        iter_text.insert(tk.END, "="*35 + "\n\n")
        
        hist = data['history']
        for idx, x_iter in enumerate(hist[:15]):  # Afficher les 15 premières
            iter_text.insert(tk.END, f"Iter {idx}: ")
            vals = ", ".join([f"{v:.4f}" for v in x_iter])
            iter_text.insert(tk.END, f"{vals}\n")
        
        if len(hist) > 15:
            iter_text.insert(tk.END, f"\n... ({len(hist)-15} itérations de plus) ...\n\n")
        
        # Graphiques
        self.plot_convergence(graph_frame, method, hist)
        
    def plot_convergence(self, parent, method, history):
        """Trace les graphes de convergence"""
        for widget in parent.winfo_children():
            widget.destroy()
            
        history = np.array(history)
        
        fig = Figure(figsize=(12, 4), dpi=100)
        
        # Évolution des composantes
        ax1 = fig.add_subplot(1, 2, 1)
        for i in range(history.shape[1]):
            ax1.plot(range(len(history)), history[:, i], marker='o', markersize=3, label=f'x[{i+1}]')
        ax1.set_title(f'Évolution des composantes - {method}')
        ax1.set_xlabel('Itération')
        ax1.set_ylabel('Valeur')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Erreur
        ax2 = fig.add_subplot(1, 2, 2)
        errors = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
        ax2.semilogy(range(1, len(history)), errors, 'r-', marker='o', markersize=3)
        ax2.set_title(f'Convergence - {method}')
        ax2.set_xlabel('Itération')
        ax2.set_ylabel('Erreur ||x_k - x_k-1||')
        ax2.grid(True, alpha=0.3, which='both')
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def apply_custom_params(self):
        """Applique les paramètres personnalisés"""
        try:
            nb_days = int(self.custom_params['nb_days'].get())
            self.nb_days.set(nb_days)
            
            self.generate_data()
            self.construct_system()
            self.apply_least_squares()
            
            messagebox.showinfo("✅ Succès", "Paramètres appliqués et système recalculé")
        except Exception as e:
            messagebox.showerror("❌ Erreur", str(e))


def main():
    root = tk.Tk()
    app = AnalysisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
