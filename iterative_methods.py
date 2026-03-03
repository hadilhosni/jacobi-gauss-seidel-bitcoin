"""
Implémentation des méthodes itératives pour la résolution de systèmes linéaires
- Méthode de Jacobi
- Méthode de Gauss-Seidel
- Méthode SOR (Successive Over-Relaxation)
"""

import numpy as np


def solve_jacobi(A, b, x0=None, max_iter=1000, tol=1e-6):
    """
    Résout Ax = b par la méthode de Jacobi
    
    La méthode de Jacobi décompose A en D + L + U où:
    - D est la diagonale
    - L est la partie triangulaire inférieure stricte
    - U est la partie triangulaire supérieure stricte
    
    Itération: x^(k+1) = D^(-1) * (b - (L + U) * x^(k))
    
    Parameters:
    -----------
    A : ndarray (n, n)
        Matrice du système
    b : ndarray (n,)
        Vecteur second membre
    x0 : ndarray (n,), optional
        Vecteur initial (par défaut vecteur nul)
    max_iter : int
        Nombre maximum d'itérations
    tol : float
        Tolérance pour le critère d'arrêt
    
    Returns:
    --------
    x : ndarray
        Solution approchée
    history : list
        Historique des itérations
    converged : bool
        True si convergence atteinte
    n_iter : int
        Nombre d'itérations effectuées
    """
    n = len(b)
    
    # Initialisation
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    history = [x.copy()]
    
    # Extraire la diagonale
    D = np.diag(np.diag(A))
    D_inv = np.linalg.inv(D)
    
    # R = L + U = A - D
    R = A - D
    
    # Itérations de Jacobi
    for k in range(max_iter):
        # x^(k+1) = D^(-1) * (b - R * x^(k))
        x_new = D_inv @ (b - R @ x)
        
        history.append(x_new.copy())
        
        # Critère d'arrêt: ||x^(k+1) - x^(k)|| < tol
        if np.linalg.norm(x_new - x) < tol:
            return x_new, history, True, k + 1
        
        x = x_new
    
    # Non convergence
    return x, history, False, max_iter


def solve_gauss_seidel(A, b, x0=None, max_iter=1000, tol=1e-6):
    """
    Résout Ax = b par la méthode de Gauss-Seidel
    
    La méthode de Gauss-Seidel utilise les valeurs mises à jour dès qu'elles
    sont disponibles, ce qui accélère souvent la convergence par rapport à Jacobi.
    
    Itération: x^(k+1)_i = (1/a_ii) * (b_i - sum(a_ij * x^(k+1)_j, j<i) - sum(a_ij * x^(k)_j, j>i))
    
    Ou en notation matricielle: (D + L) * x^(k+1) = b - U * x^(k)
    
    Parameters:
    -----------
    A : ndarray (n, n)
        Matrice du système
    b : ndarray (n,)
        Vecteur second membre
    x0 : ndarray (n,), optional
        Vecteur initial
    max_iter : int
        Nombre maximum d'itérations
    tol : float
        Tolérance pour le critère d'arrêt
    
    Returns:
    --------
    x : ndarray
        Solution approchée
    history : list
        Historique des itérations
    converged : bool
        True si convergence atteinte
    n_iter : int
        Nombre d'itérations effectuées
    """
    n = len(b)
    
    # Initialisation
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    history = [x.copy()]
    
    # Itérations de Gauss-Seidel
    for k in range(max_iter):
        x_new = x.copy()
        
        # Pour chaque composante
        for i in range(n):
            # Somme des termes avec valeurs déjà calculées (j < i)
            sum1 = np.dot(A[i, :i], x_new[:i])
            
            # Somme des termes avec anciennes valeurs (j > i)
            sum2 = np.dot(A[i, i+1:], x[i+1:])
            
            # Mise à jour
            x_new[i] = (b[i] - sum1 - sum2) / A[i, i]
        
        history.append(x_new.copy())
        
        # Critère d'arrêt
        if np.linalg.norm(x_new - x) < tol:
            return x_new, history, True, k + 1
        
        x = x_new
    
    return x, history, False, max_iter


def solve_sor(A, b, omega=1.5, x0=None, max_iter=1000, tol=1e-6):
    """
    Résout Ax = b par la méthode SOR (Successive Over-Relaxation)
    
    SOR est une généralisation de Gauss-Seidel avec un paramètre de relaxation omega:
    - omega = 1: équivalent à Gauss-Seidel
    - omega < 1: sous-relaxation (améliore la stabilité)
    - omega > 1: sur-relaxation (accélère la convergence si bien choisi)
    
    Itération:
    x^(k+1)_i = (1-omega) * x^(k)_i + 
                (omega/a_ii) * (b_i - sum(a_ij * x^(k+1)_j, j<i) - sum(a_ij * x^(k)_j, j>i))
    
    Parameters:
    -----------
    A : ndarray (n, n)
        Matrice du système
    b : ndarray (n,)
        Vecteur second membre
    omega : float
        Paramètre de relaxation (typiquement entre 1 et 2)
    x0 : ndarray (n,), optional
        Vecteur initial
    max_iter : int
        Nombre maximum d'itérations
    tol : float
        Tolérance
    
    Returns:
    --------
    x : ndarray
        Solution approchée
    history : list
        Historique des itérations
    converged : bool
        True si convergence atteinte
    n_iter : int
        Nombre d'itérations effectuées
    """
    n = len(b)
    
    # Initialisation
    if x0 is None:
        x = np.zeros(n)
    else:
        x = x0.copy()
    
    history = [x.copy()]
    
    # Itérations SOR
    for k in range(max_iter):
        x_new = x.copy()
        
        for i in range(n):
            # Calcul de la nouvelle valeur à la Gauss-Seidel
            sum1 = np.dot(A[i, :i], x_new[:i])
            sum2 = np.dot(A[i, i+1:], x[i+1:])
            
            x_gs = (b[i] - sum1 - sum2) / A[i, i]
            
            # Application de la relaxation
            x_new[i] = (1 - omega) * x[i] + omega * x_gs
        
        history.append(x_new.copy())
        
        # Critère d'arrêt
        if np.linalg.norm(x_new - x) < tol:
            return x_new, history, True, k + 1
        
        x = x_new
    
    return x, history, False, max_iter


def check_convergence_conditions(A):
    """
    Vérifie les conditions de convergence pour les méthodes itératives
    
    Conditions vérifiées:
    1. Diagonale strictement dominante (garantit la convergence)
    2. Matrice symétrique définie positive (convergence pour omega dans ]0, 2[)
    3. Rayon spectral de la matrice d'itération
    
    Parameters:
    -----------
    A : ndarray (n, n)
        Matrice du système
    
    Returns:
    --------
    results : dict
        Dictionnaire avec les résultats des tests
    """
    n = A.shape[0]
    results = {}
    
    # 1. Test de dominance diagonale stricte
    diag_dominant = True
    for i in range(n):
        row_sum = np.sum(np.abs(A[i, :])) - np.abs(A[i, i])
        if np.abs(A[i, i]) <= row_sum:
            diag_dominant = False
            break
    
    results['diagonal_dominant'] = diag_dominant
    
    # 2. Test de symétrie
    is_symmetric = np.allclose(A, A.T)
    results['symmetric'] = is_symmetric
    
    # 3. Test de définie positive (si symétrique)
    if is_symmetric:
        try:
            eigenvalues = np.linalg.eigvals(A)
            results['positive_definite'] = np.all(eigenvalues > 0)
            results['eigenvalues'] = eigenvalues
        except:
            results['positive_definite'] = False
    else:
        results['positive_definite'] = False
    
    # 4. Rayon spectral de la matrice d'itération de Jacobi
    try:
        D = np.diag(np.diag(A))
        D_inv = np.linalg.inv(D)
        R = A - D
        T_jacobi = -D_inv @ R
        spectral_radius_jacobi = np.max(np.abs(np.linalg.eigvals(T_jacobi)))
        results['spectral_radius_jacobi'] = spectral_radius_jacobi
        results['jacobi_convergence'] = spectral_radius_jacobi < 1
    except:
        results['spectral_radius_jacobi'] = None
        results['jacobi_convergence'] = None
    
    # 5. Nombre de conditionnement
    try:
        results['condition_number'] = np.linalg.cond(A)
    except:
        results['condition_number'] = None
    
    return results


def optimal_omega_estimation(A):
    """
    Estime le paramètre omega optimal pour la méthode SOR
    
    Pour une matrice tridiagonale, omega_opt ≈ 2 / (1 + sqrt(1 - rho^2))
    où rho est le rayon spectral de la matrice d'itération de Jacobi
    
    Parameters:
    -----------
    A : ndarray (n, n)
        Matrice du système
    
    Returns:
    --------
    omega_opt : float
        Estimation du omega optimal
    """
    try:
        # Calculer le rayon spectral de Jacobi
        D = np.diag(np.diag(A))
        D_inv = np.linalg.inv(D)
        R = A - D
        T_jacobi = -D_inv @ R
        rho = np.max(np.abs(np.linalg.eigvals(T_jacobi)))
        
        # Formule pour matrices tridiagonales (approximation)
        if rho < 1:
            omega_opt = 2 / (1 + np.sqrt(1 - rho**2))
        else:
            omega_opt = 1.5  # Valeur par défaut
        
        return omega_opt
    except:
        return 1.5


def compare_methods(A, b, max_iter=1000, tol=1e-6):
    """
    Compare les trois méthodes itératives
    
    Parameters:
    -----------
    A : ndarray (n, n)
        Matrice du système
    b : ndarray (n,)
        Vecteur second membre
    max_iter : int
        Nombre maximum d'itérations
    tol : float
        Tolérance
    
    Returns:
    --------
    results : dict
        Résultats de comparaison
    """
    results = {}
    
    # Jacobi
    x_jacobi, hist_jacobi, conv_jacobi, n_iter_jacobi = solve_jacobi(
        A, b, max_iter=max_iter, tol=tol
    )
    results['jacobi'] = {
        'solution': x_jacobi,
        'history': hist_jacobi,
        'converged': conv_jacobi,
        'iterations': n_iter_jacobi
    }
    
    # Gauss-Seidel
    x_gs, hist_gs, conv_gs, n_iter_gs = solve_gauss_seidel(
        A, b, max_iter=max_iter, tol=tol
    )
    results['gauss_seidel'] = {
        'solution': x_gs,
        'history': hist_gs,
        'converged': conv_gs,
        'iterations': n_iter_gs
    }
    
    # SOR avec omega optimal
    omega_opt = optimal_omega_estimation(A)
    x_sor, hist_sor, conv_sor, n_iter_sor = solve_sor(
        A, b, omega=omega_opt, max_iter=max_iter, tol=tol
    )
    results['sor'] = {
        'solution': x_sor,
        'history': hist_sor,
        'converged': conv_sor,
        'iterations': n_iter_sor,
        'omega': omega_opt
    }
    
    return results


if __name__ == "__main__":
    print("=" * 80)
    print("Test des méthodes itératives")
    print("=" * 80)
    
    # Créer un système test
    n = 4
    A = np.array([
        [10, 1, 2, 1],
        [2, 10, 1, 2],
        [1, 2, 10, 1],
        [1, 1, 2, 10]
    ], dtype=float)
    
    b = np.array([14, 15, 14, 14], dtype=float)
    
    print("\n🔢 Système test:")
    print(f"A = \n{A}")
    print(f"\nb = {b}")
    
    # Solution exacte
    x_exact = np.linalg.solve(A, b)
    print(f"\n✅ Solution exacte:\nx = {x_exact}")
    
    # Vérifier les conditions de convergence
    print("\n📊 Conditions de convergence:")
    conditions = check_convergence_conditions(A)
    for key, value in conditions.items():
        print(f"   {key}: {value}")
    
    # Tester chaque méthode
    print("\n" + "=" * 80)
    print("Test de la méthode de Jacobi")
    print("=" * 80)
    x_jacobi, hist_jacobi, conv_jacobi, n_iter_jacobi = solve_jacobi(A, b, tol=1e-6)
    print(f"Convergence: {conv_jacobi}")
    print(f"Itérations: {n_iter_jacobi}")
    print(f"Solution: {x_jacobi}")
    print(f"Erreur: {np.linalg.norm(x_jacobi - x_exact)}")
    
    print("\n" + "=" * 80)
    print("Test de la méthode de Gauss-Seidel")
    print("=" * 80)
    x_gs, hist_gs, conv_gs, n_iter_gs = solve_gauss_seidel(A, b, tol=1e-6)
    print(f"Convergence: {conv_gs}")
    print(f"Itérations: {n_iter_gs}")
    print(f"Solution: {x_gs}")
    print(f"Erreur: {np.linalg.norm(x_gs - x_exact)}")
    
    print("\n" + "=" * 80)
    print("Test de la méthode SOR")
    print("=" * 80)
    omega_opt = optimal_omega_estimation(A)
    print(f"Omega optimal estimé: {omega_opt}")
    x_sor, hist_sor, conv_sor, n_iter_sor = solve_sor(A, b, omega=omega_opt, tol=1e-6)
    print(f"Convergence: {conv_sor}")
    print(f"Itérations: {n_iter_sor}")
    print(f"Solution: {x_sor}")
    print(f"Erreur: {np.linalg.norm(x_sor - x_exact)}")
    
    print("\n" + "=" * 80)
    print("Comparaison")
    print("=" * 80)
    print(f"{'Méthode':<20} {'Itérations':<15} {'Convergence':<15}")
    print("-" * 50)
    print(f"{'Jacobi':<20} {n_iter_jacobi:<15} {conv_jacobi}")
    print(f"{'Gauss-Seidel':<20} {n_iter_gs:<15} {conv_gs}")
    print(f"{'SOR (ω={omega_opt:.2f})':<20} {n_iter_sor:<15} {conv_sor}")
    
    print("\n✅ Test terminé avec succès!")
