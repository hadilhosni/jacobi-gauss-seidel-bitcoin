"""
Script de test pour vérifier le bon fonctionnement des modules
"""

import sys
import traceback


def test_imports():
    """Teste l'importation de tous les modules nécessaires"""
    print("=" * 80)
    print("TEST 1: Importation des modules")
    print("=" * 80)
    
    try:
        print("✓ Test numpy...", end=" ")
        import numpy as np
        print(f"OK (version {np.__version__})")
    except Exception as e:
        print(f"✗ ERREUR: {e}")
        return False
    
    try:
        print("✓ Test pandas...", end=" ")
        import pandas as pd
        print(f"OK (version {pd.__version__})")
    except Exception as e:
        print(f"✗ ERREUR: {e}")
        return False
    
    try:
        print("✓ Test matplotlib...", end=" ")
        import matplotlib
        print(f"OK (version {matplotlib.__version__})")
    except Exception as e:
        print(f"✗ ERREUR: {e}")
        return False
    
    try:
        print("✓ Test tkinter...", end=" ")
        import tkinter
        print("OK")
    except Exception as e:
        print(f"✗ ERREUR: {e}")
        return False
    
    return True


def test_data_generator():
    """Teste le module data_generator"""
    print("\n" + "=" * 80)
    print("TEST 2: Module data_generator")
    print("=" * 80)
    
    try:
        from data_generator import (
            generate_bitcoin_data, 
            generate_economic_factors,
            create_linear_system,
            apply_least_squares
        )
        
        print("✓ Importation du module...", end=" ")
        print("OK")
        
        print("✓ Génération données Bitcoin (50 jours)...", end=" ")
        btc_data = generate_bitcoin_data(50)
        assert len(btc_data) == 50
        assert 'close' in btc_data.columns
        assert 'returns' in btc_data.columns
        print(f"OK (shape: {btc_data.shape})")
        
        print("✓ Génération facteurs économiques...", end=" ")
        eco_data = generate_economic_factors(50)
        assert len(eco_data) == 50
        assert 'inflation' in eco_data.columns
        print(f"OK (shape: {eco_data.shape})")
        
        print("✓ Création système linéaire...", end=" ")
        A, b = create_linear_system(btc_data, eco_data)
        assert A.shape == (50, 4)
        assert b.shape == (50,)
        print(f"OK (A: {A.shape}, b: {b.shape})")
        
        print("✓ Application moindres carrés...", end=" ")
        A_square, b_adj = apply_least_squares(A, b)
        assert A_square.shape == (4, 4)
        assert b_adj.shape == (4,)
        print(f"OK (A^T·A: {A_square.shape}, A^T·b: {b_adj.shape})")
        
        return True
        
    except Exception as e:
        print(f"\n✗ ERREUR: {e}")
        traceback.print_exc()
        return False


def test_iterative_methods():
    """Teste le module iterative_methods"""
    print("\n" + "=" * 80)
    print("TEST 3: Module iterative_methods")
    print("=" * 80)
    
    try:
        from iterative_methods import (
            solve_jacobi,
            solve_gauss_seidel,
            solve_sor,
            check_convergence_conditions,
            optimal_omega_estimation
        )
        import numpy as np
        
        print("✓ Importation du module...", end=" ")
        print("OK")
        
        # Créer un système test simple
        A = np.array([
            [4, 1, 0, 0],
            [1, 4, 1, 0],
            [0, 1, 4, 1],
            [0, 0, 1, 4]
        ], dtype=float)
        b = np.array([5, 6, 6, 5], dtype=float)
        
        print("✓ Test Jacobi...", end=" ")
        x_j, hist_j, conv_j, n_j = solve_jacobi(A, b, max_iter=100, tol=1e-6)
        assert conv_j == True
        assert len(hist_j) == n_j + 1
        print(f"OK (convergé en {n_j} itérations)")
        
        print("✓ Test Gauss-Seidel...", end=" ")
        x_gs, hist_gs, conv_gs, n_gs = solve_gauss_seidel(A, b, max_iter=100, tol=1e-6)
        assert conv_gs == True
        print(f"OK (convergé en {n_gs} itérations)")
        
        print("✓ Test SOR...", end=" ")
        omega = optimal_omega_estimation(A)
        x_sor, hist_sor, conv_sor, n_sor = solve_sor(A, b, omega=omega, max_iter=100, tol=1e-6)
        assert conv_sor == True
        print(f"OK (convergé en {n_sor} itérations, ω={omega:.3f})")
        
        print("✓ Test conditions de convergence...", end=" ")
        conditions = check_convergence_conditions(A)
        assert 'diagonal_dominant' in conditions
        assert 'symmetric' in conditions
        print("OK")
        
        # Vérifier que les solutions sont proches
        x_exact = np.linalg.solve(A, b)
        err_j = np.linalg.norm(x_j - x_exact)
        err_gs = np.linalg.norm(x_gs - x_exact)
        err_sor = np.linalg.norm(x_sor - x_exact)
        
        print(f"\n  Erreurs par rapport à la solution exacte:")
        print(f"    - Jacobi: {err_j:.2e}")
        print(f"    - Gauss-Seidel: {err_gs:.2e}")
        print(f"    - SOR: {err_sor:.2e}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ ERREUR: {e}")
        traceback.print_exc()
        return False


def test_main_imports():
    """Teste l'importation du module principal"""
    print("\n" + "=" * 80)
    print("TEST 4: Module main")
    print("=" * 80)
    
    try:
        print("✓ Importation main.py...", end=" ")
        import main
        print("OK")
        
        print("✓ Vérification classe CryptoAnalysisApp...", end=" ")
        assert hasattr(main, 'CryptoAnalysisApp')
        print("OK")
        
        return True
        
    except Exception as e:
        print(f"\n✗ ERREUR: {e}")
        traceback.print_exc()
        return False


def run_all_tests():
    """Execute tous les tests"""
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "TESTS DE VALIDATION" + " " * 39 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    results = []
    
    # Test 1: Imports
    results.append(("Imports des bibliothèques", test_imports()))
    
    # Test 2: Data Generator
    results.append(("Module data_generator", test_data_generator()))
    
    # Test 3: Iterative Methods
    results.append(("Module iterative_methods", test_iterative_methods()))
    
    # Test 4: Main
    results.append(("Module main", test_main_imports()))
    
    # Résumé
    print("\n" + "=" * 80)
    print("RÉSUMÉ DES TESTS")
    print("=" * 80)
    
    all_passed = True
    for test_name, passed in results:
        status = "✅ RÉUSSI" if passed else "❌ ÉCHOUÉ"
        print(f"{test_name:<40} {status}")
        if not passed:
            all_passed = False
    
    print("=" * 80)
    
    if all_passed:
        print("\n🎉 TOUS LES TESTS ONT RÉUSSI! 🎉")
        print("\nVous pouvez maintenant lancer l'application avec:")
        print("    python main.py")
    else:
        print("\n⚠️  CERTAINS TESTS ONT ÉCHOUÉ")
        print("\nVérifiez les erreurs ci-dessus et installez les dépendances manquantes:")
        print("    pip install -r requirements.txt")
    
    print()
    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
