"""
Exemple d'utilisation autonome (sans interface graphique)
Démontre l'utilisation des modules pour résoudre un système linéaire
"""

import sys
import os

# Fix pour l'encodage Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

import numpy as np
from data_generator import (
    generate_bitcoin_data, 
    generate_economic_factors,
    create_linear_system,
    apply_least_squares
)
from iterative_methods import (
    solve_jacobi,
    solve_gauss_seidel,
    solve_sor,
    check_convergence_conditions,
    optimal_omega_estimation,
    compare_methods
)


def print_header(title):
    """Affiche un en-tête formaté"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)


def main():
    """Exemple complet d'utilisation"""
    
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 15 + "BITCOIN ANALYSIS - MÉTHODES ITÉRATIVES" + " " * 24 + "║")
    print("╚" + "=" * 78 + "╝")
    
    # Paramètres
    nb_days = 100
    max_iter = 1000
    tol = 1e-6
    
    print_header("ÉTAPE 1: Génération des données Bitcoin et facteurs économiques")
    
    print(f"\n📊 Génération de {nb_days} jours de données...")
    btc_data = generate_bitcoin_data(nb_days, initial_price=45000, volatility=0.02)
    eco_data = generate_economic_factors(nb_days)
    
    print(f"\n✅ Données générées:")
    print(f"   • Bitcoin: {len(btc_data)} jours")
    print(f"   • Prix moyen: ${btc_data['close'].mean():,.2f}")
    print(f"   • Prix min: ${btc_data['low'].min():,.2f}")
    print(f"   • Prix max: ${btc_data['high'].max():,.2f}")
    print(f"   • Volatilité (std rendements): {btc_data['returns'].std():.4f}")
    
    print(f"\n   • Facteurs économiques:")
    print(f"     - Inflation moyenne: {eco_data['inflation'].mean():.2f}%")
    print(f"     - Taux directeur moyen: {eco_data['interest_rate'].mean():.2f}%")
    print(f"     - PIB moyen: {eco_data['gdp'].mean():.2f}%")
    
    print_header("ÉTAPE 2: Construction du système linéaire Ax = b")
    
    print("\n🔢 Construction de la matrice A et du vecteur b...")
    A, b = create_linear_system(btc_data, eco_data)
    
    print(f"\n✅ Système construit:")
    print(f"   • Dimension de A: {A.shape[0]} × {A.shape[1]}")
    print(f"   • Dimension de b: {b.shape[0]}")
    print(f"   • Rang de A: {np.linalg.matrix_rank(A)}")
    
    print("\n📋 Structure de A:")
    print("   Colonnes: [Intercept, Niveau_Moyen_BTC, Inflation, Taux_Directeur]")
    print(f"\n   Premières lignes de A:")
    for i in range(min(5, len(A))):
        print(f"   A[{i}] = {A[i]}")
    
    print(f"\n   Premiers éléments de b (rendements):")
    print(f"   b[:5] = {b[:5]}")
    
    print_header("ÉTAPE 3: Application de la méthode des moindres carrés")
    
    print("\n📐 Transformation: A^T·A·x = A^T·b")
    A_square, b_adj = apply_least_squares(A, b)
    
    print(f"\n✅ Système carré obtenu:")
    print(f"   • Dimension de A^T·A: {A_square.shape[0]} × {A_square.shape[1]}")
    print(f"   • Dimension de A^T·b: {b_adj.shape[0]}")
    print(f"   • Rang de A^T·A: {np.linalg.matrix_rank(A_square)}")
    print(f"   • Nombre de condition: {np.linalg.cond(A_square):.2e}")
    
    print(f"\n   Matrice A^T·A:")
    for i in range(len(A_square)):
        print(f"   [{' '.join([f'{val:12.6f}' for val in A_square[i]])}]")
    
    print(f"\n   Vecteur A^T·b:")
    print(f"   {b_adj}")
    
    print_header("ÉTAPE 4: Vérification des conditions de convergence")
    
    print("\n🔍 Analyse du système...")
    conditions = check_convergence_conditions(A_square)
    
    print(f"\n✅ Résultats:")
    print(f"   • Diagonale dominante: {conditions['diagonal_dominant']}")
    print(f"   • Matrice symétrique: {conditions['symmetric']}")
    print(f"   • Définie positive: {conditions['positive_definite']}")
    
    if conditions['spectral_radius_jacobi'] is not None:
        print(f"   • Rayon spectral (Jacobi): {conditions['spectral_radius_jacobi']:.6f}")
        print(f"   • Convergence Jacobi garantie: {conditions['jacobi_convergence']}")
    
    if conditions['condition_number'] is not None:
        print(f"   • Nombre de conditionnement: {conditions['condition_number']:.2e}")
        if conditions['condition_number'] < 100:
            print("     → Système bien conditionné ✅")
        elif conditions['condition_number'] < 10000:
            print("     → Système moyennement conditionné ⚠️")
        else:
            print("     → Système mal conditionné ❌")
    
    print_header("ÉTAPE 5: Résolution par méthode de JACOBI")
    
    print(f"\n🔵 Résolution par Jacobi (max_iter={max_iter}, tol={tol})...")
    x_jacobi, hist_jacobi, conv_jacobi, n_iter_jacobi = solve_jacobi(
        A_square, b_adj, max_iter=max_iter, tol=tol
    )
    
    print(f"\n✅ Résultats:")
    print(f"   • Convergence: {'OUI ✅' if conv_jacobi else 'NON ❌'}")
    print(f"   • Nombre d'itérations: {n_iter_jacobi}")
    print(f"   • Solution x:")
    for i, val in enumerate(x_jacobi):
        print(f"     x[{i+1}] = {val:15.8f}")
    
    print(f"\n   💡 Interprétation:")
    print(f"     x[1] = {x_jacobi[0]:10.6f}  → Coefficient intercept (rendement de base)")
    print(f"     x[2] = {x_jacobi[1]:10.6e}  → Impact du niveau moyen Bitcoin")
    print(f"     x[3] = {x_jacobi[2]:10.6f}  → Impact de l'inflation")
    print(f"     x[4] = {x_jacobi[3]:10.6f}  → Impact du taux directeur")
    
    print(f"\n   📊 Historique (premières et dernières itérations):")
    for i in range(min(3, len(hist_jacobi))):
        print(f"     Iter {i+1}: {hist_jacobi[i]}")
    if len(hist_jacobi) > 6:
        print(f"     ...")
        for i in range(len(hist_jacobi)-3, len(hist_jacobi)):
            diff = np.linalg.norm(hist_jacobi[i] - hist_jacobi[i-1]) if i > 0 else 0
            print(f"     Iter {i+1}: {hist_jacobi[i]} (Δ={diff:.2e})")
    
    print_header("ÉTAPE 6: Résolution par méthode de GAUSS-SEIDEL")
    
    print(f"\n🟢 Résolution par Gauss-Seidel (max_iter={max_iter}, tol={tol})...")
    x_gs, hist_gs, conv_gs, n_iter_gs = solve_gauss_seidel(
        A_square, b_adj, max_iter=max_iter, tol=tol
    )
    
    print(f"\n✅ Résultats:")
    print(f"   • Convergence: {'OUI ✅' if conv_gs else 'NON ❌'}")
    print(f"   • Nombre d'itérations: {n_iter_gs}")
    print(f"   • Accélération vs Jacobi: {n_iter_jacobi / n_iter_gs:.2f}x")
    print(f"   • Solution x:")
    for i, val in enumerate(x_gs):
        print(f"     x[{i+1}] = {val:15.8f}")
    
    # Comparaison avec Jacobi
    diff_jacobi = np.linalg.norm(x_gs - x_jacobi)
    print(f"\n   🔍 Différence avec Jacobi: {diff_jacobi:.2e}")
    
    print_header("ÉTAPE 7: Résolution par méthode SOR")
    
    omega_opt = optimal_omega_estimation(A_square)
    print(f"\n🟡 Estimation du paramètre omega optimal: {omega_opt:.4f}")
    
    print(f"\n🟡 Résolution par SOR (omega={omega_opt:.4f}, max_iter={max_iter}, tol={tol})...")
    x_sor, hist_sor, conv_sor, n_iter_sor = solve_sor(
        A_square, b_adj, omega=omega_opt, max_iter=max_iter, tol=tol
    )
    
    print(f"\n✅ Résultats:")
    print(f"   • Convergence: {'OUI ✅' if conv_sor else 'NON ❌'}")
    print(f"   • Nombre d'itérations: {n_iter_sor}")
    print(f"   • Accélération vs Jacobi: {n_iter_jacobi / n_iter_sor:.2f}x")
    print(f"   • Accélération vs Gauss-Seidel: {n_iter_gs / n_iter_sor:.2f}x")
    print(f"   • Solution x:")
    for i, val in enumerate(x_sor):
        print(f"     x[{i+1}] = {val:15.8f}")
    
    # Comparaison avec les autres méthodes
    diff_gs = np.linalg.norm(x_sor - x_gs)
    print(f"\n   🔍 Différence avec Gauss-Seidel: {diff_gs:.2e}")
    
    print_header("ÉTAPE 8: COMPARAISON FINALE")
    
    print("\n📊 Tableau comparatif:")
    print(f"\n   {'Méthode':<20} {'Itérations':<15} {'Conv.':<10} {'Temps Rel.':<15}")
    print("   " + "-" * 60)
    print(f"   {'Jacobi':<20} {n_iter_jacobi:<15} {'✅' if conv_jacobi else '❌':<10} {1.0:<15.2f}")
    print(f"   {'Gauss-Seidel':<20} {n_iter_gs:<15} {'✅' if conv_gs else '❌':<10} {n_iter_gs/n_iter_jacobi:<15.2f}")
    print(f"   {'SOR (ω={omega_opt:.2f})':<20} {n_iter_sor:<15} {'✅' if conv_sor else '❌':<10} {n_iter_sor/n_iter_jacobi:<15.2f}")
    
    # Trouver la méthode la plus rapide
    methods = [
        ('Jacobi', n_iter_jacobi),
        ('Gauss-Seidel', n_iter_gs),
        ('SOR', n_iter_sor)
    ]
    fastest = min(methods, key=lambda x: x[1])
    
    print(f"\n   🏆 Méthode la plus rapide: {fastest[0]} ({fastest[1]} itérations)")
    
    # Vérification avec solution directe
    print_header("ÉTAPE 9: Vérification avec solution directe")
    
    print("\n🔍 Résolution directe (NumPy)...")
    x_direct = np.linalg.solve(A_square, b_adj)
    
    print(f"\n   Solution directe:")
    for i, val in enumerate(x_direct):
        print(f"     x[{i+1}] = {val:15.8f}")
    
    print(f"\n   📏 Erreurs relatives par rapport à la solution directe:")
    err_jacobi = np.linalg.norm(x_jacobi - x_direct) / np.linalg.norm(x_direct)
    err_gs = np.linalg.norm(x_gs - x_direct) / np.linalg.norm(x_direct)
    err_sor = np.linalg.norm(x_sor - x_direct) / np.linalg.norm(x_direct)
    
    print(f"     • Jacobi: {err_jacobi:.2e}")
    print(f"     • Gauss-Seidel: {err_gs:.2e}")
    print(f"     • SOR: {err_sor:.2e}")
    
    if max(err_jacobi, err_gs, err_sor) < 1e-5:
        print("\n   ✅ Toutes les méthodes ont convergé avec une excellente précision!")
    
    print_header("CONCLUSION")
    
    print(f"""
   📈 Analyse terminée avec succès!
   
   Résumé:
   • {nb_days} jours de données Bitcoin analysés
   • Système linéaire {A.shape[0]}×{A.shape[1]} réduit à {A_square.shape[0]}×{A_square.shape[1]}
   • 3 méthodes itératives testées
   • Méthode la plus rapide: {fastest[0]} ({fastest[1]} itérations)
   • Toutes les méthodes ont {'convergé ✅' if all([conv_jacobi, conv_gs, conv_sor]) else 'eu des problèmes ❌'}
   
   💡 La solution x représente l'influence de chaque facteur sur les rendements Bitcoin:
      - Impact du prix moyen
      - Impact de l'inflation
      - Impact du taux directeur
      
   🚀 Pour une visualisation interactive, lancez: python main.py
   """)
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()
