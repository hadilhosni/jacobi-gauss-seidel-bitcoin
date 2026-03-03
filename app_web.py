#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Application Web - Interface Tkinter vers Web avec Flask
Serveur Web pour l'analyse numérique des méthodes itératives
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import json
import base64
import time
from io import BytesIO
import matplotlib
matplotlib.use('Agg')  # Utiliser backend non-GUI pour éviter les problèmes de threading
import matplotlib.pyplot as plt
import pandas as pd

from iterative_methods import solve_jacobi, solve_gauss_seidel, solve_sor
from data_generator import generate_bitcoin_data, generate_economic_factors, create_linear_system, apply_least_squares

app = Flask(__name__)

# Encoder personnalisé pour numpy arrays
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            val = float(obj)
            if np.isnan(val) or np.isinf(val):
                return None  # Convertir NaN et Inf en null
            return val
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

def clean_solution(solution):
    """Nettoie une solution en remplaçant NaN et Inf par None"""
    cleaned = []
    for val in solution:
        if isinstance(val, (float, np.floating)):
            if np.isnan(val) or np.isinf(val):
                cleaned.append(None)
            else:
                cleaned.append(float(val))
        else:
            cleaned.append(val)
    return cleaned

# Configuration de l'app pour utiliser le NumpyEncoder
app.json_encoder = NumpyEncoder

def json_response(data, status_code=200):
    """Helper pour retourner une réponse JSON avec numpy support"""
    return app.response_class(
        response=json.dumps(data, cls=NumpyEncoder, allow_nan=False),
        status=status_code,
        mimetype='application/json'
    )

# Variables globales pour stocker les données
app_state = {
    'bitcoin_data': None,
    'economic_data': None,
    'matrix_A': None,
    'vector_b': None,
    'matrix_A_square': None,
    'vector_b_adjusted': None,
    'methods_results': {}
}


def fig_to_base64(fig):
    """Convertit une figure matplotlib en base64 pour affichage en HTML"""
    buffer = BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight', dpi=100)
    buffer.seek(0)
    image_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{image_base64}"


def safe_matmul(A, x, b):
    """Effectue une multiplication matricielle sûre A·x - b"""
    try:
        # Assurer que A est 2D et x est 1D ou 2D
        A = np.atleast_2d(A)
        x = np.atleast_1d(x).flatten()
        b = np.atleast_1d(b).flatten()
        
        # Effectuer la multiplication
        result = A @ x
        
        # Retourner la norme
        return np.linalg.norm(result - b)
    except Exception as e:
        print(f"Error in safe_matmul: {e}")
        return 0.0


@app.route('/')
def index():
    """Page principale"""
    return render_template('index.html')


@app.route('/api/test', methods=['GET'])
def api_test():
    """Endpoint de test pour vérifier la connectivité"""
    return json_response({'success': True, 'message': 'Serveur Flask fonctionne correctement'})


@app.route('/api/generate-data', methods=['POST'])
def api_generate_data():
    """API: Génère les données Bitcoin et facteurs économiques"""
    try:
        data = request.get_json()
        nb_days = data.get('nb_days', 100)
        initial_price = data.get('initial_price', 45000)
        volatility = data.get('volatility', 0.02)
        
        # Générer les données
        bitcoin_data = generate_bitcoin_data(nb_days, initial_price, volatility)
        economic_data = generate_economic_factors(nb_days)
        
        # Stocker globalement
        app_state['bitcoin_data'] = bitcoin_data
        app_state['economic_data'] = economic_data
        
        # Créer les visualisations
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        
        # Prix Bitcoin
        axes[0, 0].plot(bitcoin_data['close'], 'b-', linewidth=2, label='Close Price')
        axes[0, 0].fill_between(range(len(bitcoin_data)), bitcoin_data['low'], bitcoin_data['high'], alpha=0.2)
        axes[0, 0].set_title('Bitcoin Price', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Days')
        axes[0, 0].set_ylabel('Price (USD)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Rendements
        axes[0, 1].bar(range(len(bitcoin_data['returns'])), bitcoin_data['returns'], 
                       color=['green' if x > 0 else 'red' for x in bitcoin_data['returns']], 
                       alpha=0.7)
        axes[0, 1].set_title('Daily Returns', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Days')
        axes[0, 1].set_ylabel('Returns')
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Volume
        axes[1, 0].bar(range(len(bitcoin_data['volume'])), bitcoin_data['volume'], alpha=0.7, color='purple')
        axes[1, 0].set_title('Trading Volume', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Days')
        axes[1, 0].set_ylabel('Volume (BTC)')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Facteurs économiques
        axes[1, 1].plot(economic_data['inflation'], label='Inflation', marker='o', alpha=0.7)
        axes[1, 1].plot(economic_data['interest_rate'], label='Interest Rate', marker='s', alpha=0.7)
        axes[1, 1].plot(economic_data['gdp'], label='GDP Growth', marker='^', alpha=0.7)
        axes[1, 1].set_title('Economic Factors', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Days')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        # Statistiques
        stats = {
            'nb_days': int(nb_days),
            'initial_price': float(initial_price),
            'final_price': float(bitcoin_data['close'].iloc[-1]),
            'max_price': float(bitcoin_data['high'].max()),
            'min_price': float(bitcoin_data['low'].min()),
            'avg_return': float(bitcoin_data['returns'].mean()),
            'volatility': float(bitcoin_data['returns'].std()),
            'total_volume': float(bitcoin_data['volume'].sum())
        }
        
        return json_response({
            'success': True,
            'message': f'Données générées pour {nb_days} jours',
            'chart': chart_img,
            'stats': stats
        })
    
    except Exception as e:
        import traceback
        print(f"Error in generate-data: {traceback.format_exc()}")
        return json_response({'success': False, 'error': str(e)}, 400)


@app.route('/api/construct-system', methods=['POST'])
def api_construct_system():
    """API: Construit le système linéaire Ax=b"""
    try:
        if app_state['bitcoin_data'] is None:
            return jsonify({'success': False, 'error': 'Générez d\'abord les données'}), 400
        
        # Créer le système linéaire
        A, b = create_linear_system(app_state['bitcoin_data'], app_state['economic_data'])
        
        app_state['matrix_A'] = A
        app_state['vector_b'] = b
        
        # Visualiser les matrices
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Matrice A
        im1 = axes[0].imshow(A, cmap='RdBu', aspect='auto')
        axes[0].set_title(f'Matrice A ({A.shape[0]}×{A.shape[1]})', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Colonnes')
        axes[0].set_ylabel('Jours')
        plt.colorbar(im1, ax=axes[0])
        
        # Vecteur b
        axes[1].barh(range(min(50, len(b))), b[:min(50, len(b))])
        axes[1].set_title(f'Vecteur b (rendements) - Premiers 50 jours', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Valeur')
        axes[1].set_ylabel('Jour')
        axes[1].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        return jsonify({
            'success': True,
            'message': f'Système créé: A({A.shape[0]}×{A.shape[1]}), b({len(b)},)',
            'chart': chart_img,
            'A_shape': list(A.shape),
            'b_shape': [len(b)]
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/least-squares', methods=['POST'])
def api_least_squares():
    """API: Applique la méthode des moindres carrés"""
    try:
        if app_state['matrix_A'] is None:
            return jsonify({'success': False, 'error': 'Construisez d\'abord le système'}), 400
        
        # Appliquer les moindres carrés
        A_square, b_adjusted = apply_least_squares(app_state['matrix_A'], app_state['vector_b'])
        
        app_state['matrix_A_square'] = A_square
        app_state['vector_b_adjusted'] = b_adjusted
        
        # Visualiser
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Matrice A^T·A
        im1 = axes[0].imshow(A_square, cmap='RdBu')
        axes[0].set_title('Matrice A^T·A (4×4)', fontsize=12, fontweight='bold')
        axes[0].set_xticks(range(4))
        axes[0].set_yticks(range(4))
        axes[0].set_xticklabels(['Intercept', 'Niveau', 'Inflation', 'Taux'])
        axes[0].set_yticklabels(['Intercept', 'Niveau', 'Inflation', 'Taux'])
        plt.colorbar(im1, ax=axes[0])
        
        # Ajouter les valeurs
        for i in range(4):
            for j in range(4):
                axes[0].text(j, i, f'{A_square[i, j]:.2e}', ha='center', va='center', 
                           color='white' if abs(A_square[i, j]) > abs(A_square).max()/2 else 'black', 
                           fontsize=9)
        
        # Vecteur A^T·b
        labels = ['Intercept', 'Niveau', 'Inflation', 'Taux']
        axes[1].bar(labels, b_adjusted, color=['#00ff41', '#ff0051', '#00d4ff', '#ffd700'], alpha=0.7)
        axes[1].set_title('Vecteur A^T·b', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Valeur')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        return jsonify({
            'success': True,
            'message': 'Système réduit par moindres carrés',
            'chart': chart_img,
            'matrix_shape': list(A_square.shape)
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/solve-jacobi', methods=['POST'])
def api_solve_jacobi():
    """API: Résout avec la méthode de Jacobi"""
    try:
        if app_state['matrix_A_square'] is None:
            return jsonify({'success': False, 'error': 'Appliquez les moindres carrés d\'abord'}), 400
        
        data = request.get_json()
        max_iter = data.get('max_iterations', 100)
        tolerance = data.get('tolerance', 1e-6)
        
        # Résoudre avec chronométrage
        start_time = time.time()
        x, history, converged, n_iter = solve_jacobi(
            app_state['matrix_A_square'],
            app_state['vector_b_adjusted'],
            max_iter=max_iter,
            tol=tolerance
        )
        exec_time = time.time() - start_time
        
        app_state['methods_results']['jacobi'] = {
            'x': x,
            'history': history,
            'converged': converged,
            'n_iter': n_iter,
            'exec_time': exec_time
        }
        
        # Visualiser la convergence
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Convergence globale
        residuals = []
        for h in history:
            try:
                # Extraire le vecteur x de l'historique
                if isinstance(h, (list, tuple)) and len(h) > 0:
                    x_val = np.array(h[-1] if isinstance(h[-1], (list, tuple)) else h)
                else:
                    x_val = np.array(h)
                
                # Utiliser la fonction safe_matmul
                residual = safe_matmul(app_state['matrix_A_square'], x_val, app_state['vector_b_adjusted'])
                residuals.append(residual)
            except Exception as e:
                print(f"Error computing residual: {e}")
                residuals.append(0)
        
        axes[0].semilogy(residuals, 'b-', linewidth=2, marker='o', markersize=4)
        axes[0].set_title(f'Convergence de Jacobi ({"Converged" if converged else "Non-converged"} - {n_iter} it.)', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Itération')
        axes[0].set_ylabel('Résidu (log scale)')
        axes[0].grid(True, alpha=0.3)
        
        # Évolution des composantes
        history_array = np.array(history)
        if history_array.ndim == 1:
            history_array = history_array.reshape(-1, 1)
        
        N = history_array.shape[1] if history_array.ndim > 1 else 1
        if N >= 1:
            axes[1].plot(history_array[:, 0], 'o-', label='x₁ (Intercept)', alpha=0.7)
        if N >= 2:
            axes[1].plot(history_array[:, 1], 's-', label='x₂ (Niveau)', alpha=0.7)
        if N >= 3:
            axes[1].plot(history_array[:, 2], '^-', label='x₃ (Inflation)', alpha=0.7)
        if N >= 4:
            axes[1].plot(history_array[:, 3], 'd-', label='x₄ (Taux)', alpha=0.7)
        axes[1].set_title('Évolution des Composantes', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Itération')
        axes[1].set_ylabel('Valeur')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        # Vérifier si la solution contient des NaN ou Inf
        has_invalid = np.any(np.isnan(x)) or np.any(np.isinf(x))
        solution_cleaned = clean_solution(x)
        
        return json_response({
            'success': True,
            'converged': bool(converged) and not has_invalid,
            'iterations': int(n_iter),
            'execution_time': float(exec_time),
            'solution': solution_cleaned,
            'chart': chart_img,
            'message': f'Divergence détectée - valeurs invalides' if has_invalid else (f'Convergence atteinte en {n_iter} itérations ({exec_time*1000:.2f}ms)' if converged else f'Non convergent après {n_iter} itérations ({exec_time*1000:.2f}ms)')
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({'success': False, 'error': str(e)}), 400


@app.route('/api/solve-gauss-seidel', methods=['POST'])
def api_solve_gauss_seidel():
    """API: Résout avec la méthode de Gauss-Seidel"""
    try:
        if app_state['matrix_A_square'] is None:
            return jsonify({'success': False, 'error': 'Appliquez les moindres carrés d\'abord'}), 400
        
        data = request.get_json()
        max_iter = data.get('max_iterations', 100)
        tolerance = data.get('tolerance', 1e-6)
        
        # Résoudre avec chronomètrage
        start_time = time.time()
        x, history, converged, n_iter = solve_gauss_seidel(
            app_state['matrix_A_square'],
            app_state['vector_b_adjusted'],
            max_iter=max_iter,
            tol=tolerance
        )
        exec_time = time.time() - start_time
        
        app_state['methods_results']['gauss_seidel'] = {
            'x': x,
            'history': history,
            'converged': converged,
            'n_iter': n_iter,
            'exec_time': exec_time
        }
        
        # Visualiser
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Convergence
        residuals = []
        for h in history:
            try:
                if isinstance(h, (list, tuple)) and len(h) > 0:
                    x_val = np.array(h[-1] if isinstance(h[-1], (list, tuple)) else h)
                else:
                    x_val = np.array(h)
                residual = safe_matmul(app_state['matrix_A_square'], x_val, app_state['vector_b_adjusted'])
                residuals.append(residual)
            except Exception as e:
                print(f"Error computing residual: {e}")
                residuals.append(0)
        axes[0].semilogy(residuals, 'g-', linewidth=2, marker='s', markersize=4)
        axes[0].set_title(f'Convergence de Gauss-Seidel ({"Converged" if converged else "Non-converged"} - {n_iter} it.)', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Itération')
        axes[0].set_ylabel('Résidu (log scale)')
        axes[0].grid(True, alpha=0.3)
        
        # Évolution des composantes
        history_array = np.array(history)
        if history_array.ndim == 1:
            history_array = history_array.reshape(-1, 1)
        
        N = history_array.shape[1] if history_array.ndim > 1 else 1
        if N >= 1:
            axes[1].plot(history_array[:, 0], 'o-', label='x₁ (Intercept)', alpha=0.7)
        if N >= 2:
            axes[1].plot(history_array[:, 1], 's-', label='x₂ (Niveau)', alpha=0.7)
        if N >= 3:
            axes[1].plot(history_array[:, 2], '^-', label='x₃ (Inflation)', alpha=0.7)
        if N >= 4:
            axes[1].plot(history_array[:, 3], 'd-', label='x₄ (Taux)', alpha=0.7)
        axes[1].set_title('Évolution des Composantes', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Itération')
        axes[1].set_ylabel('Valeur')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        # Vérifier si la solution contient des NaN ou Inf
        has_invalid = np.any(np.isnan(x)) or np.any(np.isinf(x))
        solution_cleaned = clean_solution(x)
        
        return json_response({
            'success': True,
            'converged': bool(converged) and not has_invalid,
            'iterations': int(n_iter),
            'execution_time': float(exec_time),
            'solution': solution_cleaned,
            'chart': chart_img,
            'message': f'Divergence détectée - valeurs invalides' if has_invalid else (f'Convergence atteinte en {n_iter} itérations ({exec_time*1000:.2f}ms)' if converged else f'Non convergent après {n_iter} itérations ({exec_time*1000:.2f}ms)')
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({'success': False, 'error': str(e)}), 400


@app.route('/api/solve-sor', methods=['POST'])
def api_solve_sor():
    """API: Résout avec la méthode SOR"""
    try:
        if app_state['matrix_A_square'] is None:
            return jsonify({'success': False, 'error': 'Appliquez les moindres carrés d\'abord'}), 400
        
        data = request.get_json()
        max_iter = data.get('max_iterations', 100)
        tolerance = data.get('tolerance', 1e-6)
        omega = data.get('omega', 1.5)
        
        # Résoudre avec chronomètrage
        start_time = time.time()
        x, history, converged, n_iter = solve_sor(
            app_state['matrix_A_square'],
            app_state['vector_b_adjusted'],
            omega=omega,
            max_iter=max_iter,
            tol=tolerance
        )
        exec_time = time.time() - start_time
        
        app_state['methods_results']['sor'] = {
            'x': x,
            'history': history,
            'converged': converged,
            'n_iter': n_iter,
            'omega': omega,
            'exec_time': exec_time
        }
        
        # Visualiser
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Convergence
        residuals = []
        for h in history:
            try:
                if isinstance(h, (list, tuple)) and len(h) > 0:
                    x_val = np.array(h[-1] if isinstance(h[-1], (list, tuple)) else h)
                else:
                    x_val = np.array(h)
                residual = safe_matmul(app_state['matrix_A_square'], x_val, app_state['vector_b_adjusted'])
                residuals.append(residual)
            except Exception as e:
                print(f"Error computing residual: {e}")
                residuals.append(0)
        color = '#ff9900' if omega > 1 else '#0099ff'
        axes[0].semilogy(residuals, color=color, linewidth=2, marker='^', markersize=4)
        axes[0].set_title(f'Convergence SOR ({"Converged" if converged else "Non-converged"} - {n_iter} it., ω={omega})', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Itération')
        axes[0].set_ylabel('Résidu (log scale)')
        axes[0].grid(True, alpha=0.3)
        
        # Évolution des composantes
        history_list = []
        for h in history:
            if isinstance(h, (list, tuple)) and len(h) > 0:
                history_list.append(h[-1] if isinstance(h[-1], (list, tuple)) else h)
            else:
                history_list.append(h)
        history_array = np.array(history_list)
        if history_array.ndim == 1:
            history_array = history_array.reshape(-1, 1)
        
        # Plot conditionally based on array shape
        N = history_array.shape[1] if history_array.ndim > 1 else 1
        if N >= 1:
            axes[1].plot(history_array[:, 0], 'o-', label='x₁ (Intercept)', alpha=0.7)
        if N >= 2:
            axes[1].plot(history_array[:, 1], 's-', label='x₂ (Niveau)', alpha=0.7)
        if N >= 3:
            axes[1].plot(history_array[:, 2], '^-', label='x₃ (Inflation)', alpha=0.7)
        if N >= 4:
            axes[1].plot(history_array[:, 3], 'd-', label='x₄ (Taux)', alpha=0.7)
        axes[1].set_title('Évolution des Composantes', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Itération')
        axes[1].set_ylabel('Valeur')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        # Vérifier si la solution contient des NaN ou Inf
        has_invalid = np.any(np.isnan(x)) or np.any(np.isinf(x))
        solution_cleaned = clean_solution(x)
        
        return json_response({
            'success': True,
            'converged': bool(converged) and not has_invalid,
            'iterations': int(n_iter),
            'execution_time': float(exec_time),
            'omega': float(omega),
            'solution': solution_cleaned,
            'chart': chart_img,
            'message': f'Divergence détectée - valeurs invalides' if has_invalid else (f'Convergence atteinte en {n_iter} itérations ({exec_time*1000:.2f}ms)' if converged else f'Non convergent après {n_iter} itérations ({exec_time*1000:.2f}ms)')
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({'success': False, 'error': str(e)}), 400


@app.route('/api/compare-methods', methods=['POST'])
def api_compare_methods():
    """API: Compare les trois méthodes"""
    try:
        results = app_state['methods_results']
        if len(results) < 3:
            return json_response({'success': False, 'error': 'Résolvez d\'abord les trois méthodes'}), 400
        
        # Créer un tableau comparatif
        comparison_data = {
            'Jacobi': {
                'iterations': int(results['jacobi']['n_iter']),
                'converged': bool(results['jacobi']['converged']),
                'exec_time': float(results['jacobi']['exec_time']),
                'solution': clean_solution(results['jacobi']['x'])
            },
            'Gauss-Seidel': {
                'iterations': int(results['gauss_seidel']['n_iter']),
                'converged': bool(results['gauss_seidel']['converged']),
                'exec_time': float(results['gauss_seidel']['exec_time']),
                'solution': clean_solution(results['gauss_seidel']['x'])
            },
            'SOR': {
                'iterations': int(results['sor']['n_iter']),
                'converged': bool(results['sor']['converged']),
                'exec_time': float(results['sor']['exec_time']),
                'omega': float(results['sor']['omega']),
                'solution': clean_solution(results['sor']['x'])
            }
        }
        
        # Visualiser la comparaison
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 2)
        
        # Nombre d'itérations
        ax1 = fig.add_subplot(gs[0, 0])
        methods = list(comparison_data.keys())
        iterations = [comparison_data[m]['iterations'] for m in methods]
        colors = ['#00ff41', '#00d4ff', '#ff9900']
        bars = ax1.bar(methods, iterations, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        ax1.set_title('Nombre d\'Itérations', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Itérations')
        ax1.grid(True, alpha=0.3, axis='y')
        for bar, it in zip(bars, iterations):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), str(it), 
                    ha='center', va='bottom', fontweight='bold')
        
        # Solutions comparées
        ax2 = fig.add_subplot(gs[0, 1])
        x_pos = np.arange(4)
        width = 0.25
        labels = ['x₁', 'x₂', 'x₃', 'x₄']
        for i, method in enumerate(methods):
            # Convertir None en 0 pour l'affichage
            solution_for_plot = [0 if x is None else x for x in comparison_data[method]['solution']]
            ax2.bar(x_pos + i*width, solution_for_plot, width, 
                   label=method, alpha=0.7)
        ax2.set_title('Solutions Comparées', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Composantes')
        ax2.set_ylabel('Valeur')
        ax2.set_xticks(x_pos + width)
        ax2.set_xticklabels(labels)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Convergence status
        ax3 = fig.add_subplot(gs[1, :])
        ax3.axis('off')
        
        table_data = []
        table_data.append(['Méthode', 'Itérations', 'Temps (ms)', 'Convergence', 'Solution (arrondis)'])
        for method in methods:
            conv_status = '✓ Oui' if comparison_data[method]['converged'] else '✗ Non'
            exec_time_ms = comparison_data[method]['exec_time'] * 1000
            sol_str = ', '.join([f'{x:.4e}' if x is not None else 'NaN' for x in comparison_data[method]['solution']])
            table_data.append([
                method,
                str(comparison_data[method]['iterations']),
                f'{exec_time_ms:.2f}',
                conv_status,
                sol_str
            ])
        
        table = ax3.table(cellText=table_data, loc='center', cellLoc='center',
                         colWidths=[0.12, 0.12, 0.12, 0.14, 0.5])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Colorer l'en-tête
        for i in range(5):
            table[(0, i)].set_facecolor('#00d4ff')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        plt.tight_layout()
        chart_img = fig_to_base64(fig)
        
        return json_response({
            'success': True,
            'chart': chart_img,
            'comparison': comparison_data
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    app.run(debug=False, host='0.0.0.0', port=5000)
