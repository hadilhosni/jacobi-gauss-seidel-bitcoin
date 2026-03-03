#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyse Numerique - Methodes Iteratives (Jacobi, Gauss-Seidel, SOR)
Interface graou pedagogique avec visualisations detaillees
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
    """Interface principale pour l'analyse numerique"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Analyse Numerique - Methodes Iteratives")
        self.root.geometry("1600x1000")
        
        # Variables
        self.nb_days = tk.IntVar(value=100)
        self.max_iterations = tk.IntVar(value=100)
        self.tolerance = tk.DoubleVar(value=1e-6)
        self.omega = tk.DoubleVar(value=1.5)
        
        # Donnees
        self.bitcoin_data = None
        self.economic_data = None
        self.matrix_A = None
        self.vector_b = None
        self.matrix_A_square = None
        self.vector_b_adjusted = None
        self.methods_results = {}
        
        # Interface
        self.create_ui()
    
    def create_ui(self):
        """Crée l'interface utilisateur"""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # En-tete avec contrles
        self.create_header(main_frame)
        
        # Notebook avec onglets
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Creer les onglets pédagogiques
        self.create_tab_donnees()
        self.create_tab_matrices()
        self.create_tab_jacobi()
        self.create_tab_gauss_seidel()
        self.create_tab_sor()
        self.create_tab_comparaison()
    
    def create_header(self, parent):
        """Crée l'en-tete avec boutons de controle"""
        header = ttk.LabelFrame(parent, text="CONTROLE", padding=10)
        header.pack(fill=tk.X, pady=(0, 10))
        
        # Ligne 1: Parametres
        row1 = ttk.Frame(header)
        row1.pack(fill=tk.X, pady=5)
        
        ttk.Label(row1, text="Jours:").pack(side=tk.LEFT, padx=2)
        ttk.Spinbox(row1, from_=30, to=365, textvariable=self.nb_days, width=6).pack(side=tk.LEFT, padx=2)
        
        ttk.Label(row1, text="Max iterations:").pack(side=tk.LEFT, padx=2)
        ttk.Spinbox(row1, from_=10, to=1000, textvariable=self.max_iterations, width=6).pack(side=tk.LEFT, padx=2)
        
        ttk.Label(row1, text="Tolerance:").pack(side=tk.LEFT, padx=2)
        ttk.Entry(row1, textvariable=self.tolerance, width=10).pack(side=tk.LEFT, padx=2)
        
        ttk.Label(row1, text="Omega (SOR):").pack(side=tk.LEFT, padx=2)
        ttk.Scale(row1, from_=0.1, to=2.0, orient=tk.HORIZONTAL, variable=self.omega, 
                 length=100).pack(side=tk.LEFT, padx=2)
        ttk.Label(row1, textvariable=self.omega, width=4).pack(side=tk.LEFT, padx=2)
        
        # Ligne 2: Boutons d'action sequencés
        row2 = ttk.Frame(header)
        row2.pack(fill=tk.X, pady=5)
        
        buttons_info = [
            ("1. Generer Donnees", self.generate_data),
            ("2. Construire A,b", self.construct_system),
            ("3. Moindres Carres", self.apply_least_squares),
            ("4. Jacobi", self.solve_jacobi),
            ("5. Gauss-Seidel", self.solve_gauss_seidel),
            ("6. SOR", self.solve_sor),
        ]
        
        for label, cmd in buttons_info:
            ttk.Button(row2, text=label, command=cmd).pack(side=tk.LEFT, padx=3)
    
    def create_tab_donnees(self):
        """Onglet 1: Donnees Bitcoin"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="1. Donnees Bitcoin")
        
        self.data_canvas_frame = ttk.Frame(frame)
        self.data_canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    
    def create_tab_matrices(self):
        """Onglet 2: Matrices A et A^T*A"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="2. Matrices A & A^T*A")
        
        # Gauche: Matrice A
        left = ttk.LabelFrame(frame, text="Matrice A", padding=5)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.text_matrix_a = scrolledtext.ScrolledText(left, height=25, width=50, font=('Courier', 8))
        self.text_matrix_a.pack(fill=tk.BOTH, expand=True)
        
        # Droite: Matrice A^T*A
        right = ttk.LabelFrame(frame, text="Matrice A^T*A & Vecteurs", padding=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.text_matrix_ata = scrolledtext.ScrolledText(right, height=25, width=40, font=('Courier', 8))
        self.text_matrix_ata.pack(fill=tk.BOTH, expand=True)
    
    def create_tab_jacobi(self):
        """Onglet 3: Jacobi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="3. Jacobi")
        self.create_method_tab(frame, 'jacobi')
    
    def create_tab_gauss_seidel(self):
        """Onglet 4: Gauss-Seidel"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="4. Gauss-Seidel")
        self.create_method_tab(frame, 'gauss_seidel')
    
    def create_tab_sor(self):
        """Onglet 5: SOR"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="5. SOR")
        self.create_method_tab(frame, 'sor')
    
    def create_tab_comparaison(self):
        """Onglet 6: Comparaison"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="6. Comparaison")
        
        # Tableau
        top = ttk.LabelFrame(frame, text="Tableau Comparatif", padding=10)
        top.pack(fill=tk.X, padx=10, pady=10)
        
        self.text_comparison = scrolledtext.ScrolledText(top, height=8, font=('Courier', 10))
        self.text_comparison.pack(fill=tk.BOTH, expand=True)
        
        # Graphiques
        bottom = ttk.Frame(frame)
        bottom.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas_comparison = bottom
    
    def create_method_tab(self, parent, method):
        """Template pour onglet methode"""
        top = ttk.Frame(parent)
        top.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Resultats
        left = ttk.LabelFrame(top, text="Resultats", padding=5)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        result_text = scrolledtext.ScrolledText(left, height=15, width=40, font=('Courier', 9))
        result_text.pack(fill=tk.BOTH, expand=True)
        setattr(self, f'text_{method}_result', result_text)
        
        # Historique
        right = ttk.LabelFrame(top, text="Historique Iterations", padding=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=2)
        
        iter_text = scrolledtext.ScrolledText(right, height=15, width=40, font=('Courier', 8))
        iter_text.pack(fill=tk.BOTH, expand=True)
        setattr(self, f'text_{method}_iterations', iter_text)
        
        # Graphiques
        bottom = ttk.Frame(parent)
        bottom.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        setattr(self, f'canvas_{method}', bottom)
    
    # ===== METHODES DE CALCUL =====
    
    def generate_data(self):
        """Etape 1: Genere les donnees Bitcoin"""
        try:
            nb_days = self.nb_days.get()
            self.bitcoin_data = generate_bitcoin_data(nb_days)
            self.economic_data = generate_economic_factors(nb_days)
            
            self.display_bitcoin_graphs()
            messagebox.showinfo("Succes", "Donnees generees pour %d jours" % nb_days)
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
    
    def display_bitcoin_graphs(self):
        """Affiche les graphiques Bitcoin"""
        for w in self.data_canvas_frame.winfo_children():
            w.destroy()
        
        fig = Figure(figsize=(13, 6), dpi=100)
        
        # Prix
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(self.bitcoin_data.index, self.bitcoin_data['close'], 'b-', label='Close')
        ax1.fill_between(self.bitcoin_data.index, self.bitcoin_data['low'], 
                        self.bitcoin_data['high'], alpha=0.3)
        ax1.set_title('Prix Bitcoin')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Rendements
        ax2 = fig.add_subplot(2, 2, 2)
        colors = ['g' if x > 0 else 'r' for x in self.bitcoin_data['returns']]
        ax2.bar(range(len(self.bitcoin_data)), self.bitcoin_data['returns'], color=colors, alpha=0.7)
        ax2.set_title('Rendements quotidiens')
        ax2.axhline(0, color='black', linestyle='-', linewidth=0.5)
        ax2.grid(True, alpha=0.3)
        
        # Volume
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.bar(range(len(self.bitcoin_data)), self.bitcoin_data['volume'], color='c', alpha=0.7)
        ax3.set_title('Volume')
        ax3.grid(True, alpha=0.3)
        
        # Prix moyen
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(self.bitcoin_data.index, self.bitcoin_data['avg_price'], 'orange', linewidth=2)
        ax4.set_title('Prix moyen')
        ax4.grid(True, alpha=0.3)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.data_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def construct_system(self):
        """Etape 2: Construit la matrice A et le vecteur b"""
        try:
            if self.bitcoin_data is None:
                messagebox.showerror("Erreur", "Generez d'abord les donnees!")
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
            messagebox.showinfo("Succes", "Systeme A construit (%d x %d)" % self.matrix_A.shape)
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
    
    def display_matrices(self):
        """Affiche les matrices dans l'onglet Matrices"""
        self.text_matrix_a.delete(1.0, tk.END)
        self.text_matrix_a.insert(1.0, "Matrice A:\n" + "="*48 + "\n")
        
        for i in range(min(5, len(self.matrix_A))):
            row = " ".join(["%10.4f" % v for v in self.matrix_A[i]])
            self.text_matrix_a.insert(tk.END, row + "\n")
        
        if len(self.matrix_A) > 10:
            self.text_matrix_a.insert(tk.END, " ...\n")
            for i in range(len(self.matrix_A)-5, len(self.matrix_A)):
                row = " ".join(["%10.4f" % v for v in self.matrix_A[i]])
                self.text_matrix_a.insert(tk.END, row + "\n")
        
        self.text_matrix_a.insert(tk.END, "\nVecteur b (premiers elements):\n")
        for i in range(min(10, len(self.vector_b))):
            self.text_matrix_a.insert(tk.END, "b[%d] = %10.6f\n" % (i+1, self.vector_b[i]))
    
    def apply_least_squares(self):
        """Etape 3: Applique les moindres carres A^T*A*x = A^T*b"""
        try:
            if self.matrix_A is None:
                messagebox.showerror("Erreur", "Construisez d'abord le systeme!")
                return
            
            self.matrix_A_square = self.matrix_A.T @ self.matrix_A
            self.vector_b_adjusted = self.matrix_A.T @ self.vector_b
            
            self.text_matrix_ata.delete(1.0, tk.END)
            self.text_matrix_ata.insert(1.0, "Matrice A^T*A (4x4):\n" + "="*36 + "\n")
            
            for i in range(len(self.matrix_A_square)):
                row = " ".join(["%12.4e" % v for v in self.matrix_A_square[i]])
                self.text_matrix_ata.insert(tk.END, row + "\n")
            
            self.text_matrix_ata.insert(tk.END, "\nVecteur A^T*b:\n")
            for i in range(len(self.vector_b_adjusted)):
                self.text_matrix_ata.insert(tk.END, "%12.4e\n" % self.vector_b_adjusted[i])
            
            messagebox.showinfo("Succes", "Moindres carres appliques")
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
    
    def solve_jacobi(self):
        """Etape 4: Resout par Jacobi"""
        try:
            if self.matrix_A_square is None:
                messagebox.showerror("Erreur", "Appliquez d'abord les moindres carres!")
                return
            
            x, hist, conv, n_iter = solve_jacobi(
                self.matrix_A_square, self.vector_b_adjusted,
                max_iter=self.max_iterations.get(),
                tol=self.tolerance.get()
            )
            
            self.methods_results['jacobi'] = {
                'solution': x, 'history': hist, 'converged': conv, 'iterations': n_iter
            }
            
            self.display_results('jacobi')
            status = "Converge en %d iterations" % n_iter if conv else "Pas de convergence"
            messagebox.showinfo("Jacobi", status)
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
    
    def solve_gauss_seidel(self):
        """Etape 5: Resout par Gauss-Seidel"""
        try:
            if self.matrix_A_square is None:
                messagebox.showerror("Erreur", "Appliquez d'abord les moindres carres!")
                return
            
            x, hist, conv, n_iter = solve_gauss_seidel(
                self.matrix_A_square, self.vector_b_adjusted,
                max_iter=self.max_iterations.get(),
                tol=self.tolerance.get()
            )
            
            self.methods_results['gauss_seidel'] = {
                'solution': x, 'history': hist, 'converged': conv, 'iterations': n_iter
            }
            
            self.display_results('gauss_seidel')
            status = "Converge en %d iterations" % n_iter if conv else "Pas de convergence"
            messagebox.showinfo("Gauss-Seidel", status)
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
    
    def solve_sor(self):
        """Etape 6: Resout par SOR"""
        try:
            if self.matrix_A_square is None:
                messagebox.showerror("Erreur", "Appliquez d'abord les moindres carres!")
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
            
            self.display_results('sor')
            status = "Converge en %d iterations" % n_iter if conv else "Pas de convergence"
            messagebox.showinfo("SOR", status)
        except Exception as e:
            messagebox.showerror("Erreur", str(e))
    
    def display_results(self, method):
        """Affiche les resultats d'une methode"""
        if method not in self.methods_results:
            return
        
        data = self.methods_results[method]
        result_widget = getattr(self, f'text_{method}_result', None)
        iter_widget = getattr(self, f'text_{method}_iterations', None)
        canvas_widget = getattr(self, f'canvas_{method}', None)
        
        if result_widget is None:
            return
        
        # Resultats
        result_widget.delete(1.0, tk.END)
        result_widget.insert(1.0, "METHODE: %s\n" % method.upper())
        result_widget.insert(tk.END, "="*35 + "\n\n")
        result_widget.insert(tk.END, "Convergence: %s\n" % ("OUI" if data['converged'] else "NON"))
        result_widget.insert(tk.END, "Iterations: %d\n\n" % data['iterations'])
        result_widget.insert(tk.END, "Solution x:\n")
        result_widget.insert(tk.END, "-"*35 + "\n")
        
        for i, val in enumerate(data['solution']):
            result_widget.insert(tk.END, "x[%d] = %12.8f\n" % (i+1, val))
        
        # Historique
        if iter_widget:
            iter_widget.delete(1.0, tk.END)
            iter_widget.insert(1.0, "HISTORIQUE ITERATIONS\n" + "="*35 + "\n\n")
            
            hist = data['history']
            for idx, x_iter in enumerate(hist[:15]):
                vals = ", ".join(["%.4f" % v for v in x_iter])
                iter_widget.insert(tk.END, "Iter %d: %s\n" % (idx, vals))
            
            if len(hist) > 15:
                iter_widget.insert(tk.END, "\n... (%d plus) ...\n" % (len(hist)-15))
        
        # Graphiques
        if canvas_widget:
            self.plot_convergence(canvas_widget, method, np.array(data['history']))
        
        # Mettre a jour la comparaison si les 3 methodes sont resolues
        if all(k in self.methods_results for k in ['jacobi', 'gauss_seidel', 'sor']):
            self.update_comparison()
    
    def plot_convergence(self, parent, method, history):
        """Affiche les graphiques de convergence"""
        for w in parent.winfo_children():
            w.destroy()
        
        fig = Figure(figsize=(12, 4), dpi=100)
        
        # Composantes
        ax1 = fig.add_subplot(1, 2, 1)
        for i in range(history.shape[1]):
            ax1.plot(range(len(history)), history[:, i], marker='o', markersize=2, label='x[%d]' % (i+1))
        ax1.set_title("Evolution - %s" % method)
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Valeur")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Erreur
        ax2 = fig.add_subplot(1, 2, 2)
        errors = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
        ax2.semilogy(range(1, len(history)), errors, 'r-', marker='o', markersize=2)
        ax2.set_title("Convergence - %s" % method)
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Erreur ||x_k - x_k-1||")
        ax2.grid(True, alpha=0.3, which='both')
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def update_comparison(self):
        """Met a jour le tableau comparatif"""
        self.text_comparison.delete(1.0, tk.END)
        self.text_comparison.insert(1.0, "COMPARAISON DES METHODES\n" + "="*45 + "\n\n")
        
        self.text_comparison.insert(tk.END, "%-20s %-15s %-15s\n" % ("Methode", "Iterations", "Convergence"))
        self.text_comparison.insert(tk.END, "-"*45 + "\n")
        
        for method in ['jacobi', 'gauss_seidel', 'sor']:
            if method in self.methods_results:
                data = self.methods_results[method]
                conv_text = "OUI" if data['converged'] else "NON"
                self.text_comparison.insert(tk.END, "%-20s %-15d %-15s\n" % 
                    (method, data['iterations'], conv_text))
        
        # Afficher les graphiques de comparaison
        self.plot_comparison()
    
    def plot_comparison(self):
        """Affiche les graphiques de comparaison"""
        for w in self.canvas_comparison.winfo_children():
            w.destroy()
        
        fig = Figure(figsize=(12, 5), dpi=100)
        
        # Convergence comparee
        ax1 = fig.add_subplot(1, 2, 1)
        colors = {'jacobi': 'b', 'gauss_seidel': 'g', 'sor': 'r'}
        
        for method, color in colors.items():
            if method in self.methods_results:
                history = np.array(self.methods_results[method]['history'])
                errors = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
                ax1.semilogy(range(1, len(history)), errors, color=color, linewidth=2, 
                           label=method, marker='o', markersize=3)
        
        ax1.set_title("Comparaison Convergence")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Erreur")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Iterations
        ax2 = fig.add_subplot(1, 2, 2)
        methods = list(colors.keys())
        iterations = [self.methods_results[m]['iterations'] for m in methods if m in self.methods_results]
        colors_list = [colors[m] for m in methods if m in self.methods_results]
        
        ax2.bar(range(len(iterations)), iterations, color=colors_list, alpha=0.7)
        ax2.set_title("Nombre d'Iterations")
        ax2.set_xticks(range(len(methods)))
        ax2.set_xticklabels(methods)
        ax2.grid(True, alpha=0.3, axis='y')
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_comparison)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


def main():
    root = tk.Tk()
    app = AnalysisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
