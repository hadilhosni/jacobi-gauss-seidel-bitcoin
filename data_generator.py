"""
Générateur de données Bitcoin et facteurs économiques
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_bitcoin_data(nb_days=100, initial_price=45000, volatility=0.02):
    """
    Génère des données synthétiques de Bitcoin
    
    Parameters:
    -----------
    nb_days : int
        Nombre de jours à générer
    initial_price : float
        Prix initial du Bitcoin en USD
    volatility : float
        Volatilité quotidienne (écart-type des rendements)
    
    Returns:
    --------
    DataFrame avec colonnes: open, high, low, close, volume, avg_price, returns
    """
    np.random.seed(42)
    
    # Générer les dates
    start_date = datetime.now() - timedelta(days=nb_days)
    dates = [start_date + timedelta(days=i) for i in range(nb_days)]
    
    # Générer les prix avec marche aléatoire
    returns = np.random.normal(0.001, volatility, nb_days)  # Rendements quotidiens
    
    # Prix de clôture
    close_prices = np.zeros(nb_days)
    close_prices[0] = initial_price
    
    for i in range(1, nb_days):
        close_prices[i] = close_prices[i-1] * (1 + returns[i])
    
    # Générer open, high, low avec réalisme
    open_prices = np.zeros(nb_days)
    high_prices = np.zeros(nb_days)
    low_prices = np.zeros(nb_days)
    
    for i in range(nb_days):
        # Open est proche du close précédent (avec un petit gap)
        if i == 0:
            open_prices[i] = close_prices[i] * (1 + np.random.normal(0, 0.005))
        else:
            open_prices[i] = close_prices[i-1] * (1 + np.random.normal(0, 0.005))
        
        # High et Low autour de open et close
        prices_day = [open_prices[i], close_prices[i]]
        mid_price = np.mean(prices_day)
        
        high_prices[i] = mid_price * (1 + abs(np.random.normal(0, volatility)))
        low_prices[i] = mid_price * (1 - abs(np.random.normal(0, volatility)))
        
        # S'assurer que high >= max(open, close) et low <= min(open, close)
        high_prices[i] = max(high_prices[i], open_prices[i], close_prices[i])
        low_prices[i] = min(low_prices[i], open_prices[i], close_prices[i])
    
    # Volume (corrélé avec la volatilité)
    base_volume = 1e9  # 1 milliard USD
    volumes = base_volume * (1 + np.abs(returns) * 50) * np.random.uniform(0.5, 1.5, nb_days)
    
    # Prix moyen
    avg_prices = (high_prices + low_prices + close_prices) / 3
    
    # Créer le DataFrame
    data = pd.DataFrame({
        'date': dates,
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volumes,
        'avg_price': avg_prices,
        'returns': returns
    })
    
    data.set_index('date', inplace=True)
    
    return data


def generate_economic_factors(nb_days=100, 
                              inflation_mean=2.5, 
                              interest_mean=1.5, 
                              gdp_mean=3.0):
    """
    Génère des facteurs économiques synthétiques
    
    Parameters:
    -----------
    nb_days : int
        Nombre de jours
    inflation_mean : float
        Taux d'inflation moyen annuel (%)
    interest_mean : float
        Taux directeur moyen (%)
    gdp_mean : float
        Croissance PIB moyenne annuelle (%)
    
    Returns:
    --------
    DataFrame avec colonnes: inflation, interest_rate, gdp
    """
    np.random.seed(43)
    
    # Générer les dates
    start_date = datetime.now() - timedelta(days=nb_days)
    dates = [start_date + timedelta(days=i) for i in range(nb_days)]
    
    # Inflation (varie lentement)
    inflation = inflation_mean + np.cumsum(np.random.normal(0, 0.01, nb_days))
    inflation = np.clip(inflation, 0, 20)  # Entre 0% et 20%
    
    # Taux directeur (varie par paliers)
    interest_rate = interest_mean + np.cumsum(np.random.normal(0, 0.005, nb_days))
    interest_rate = np.clip(interest_rate, 0, 10)  # Entre 0% et 10%
    
    # PIB (tendance de croissance avec cycles)
    gdp_trend = gdp_mean + 0.5 * np.sin(np.linspace(0, 4*np.pi, nb_days))
    gdp = gdp_trend + np.random.normal(0, 0.5, nb_days)
    gdp = np.clip(gdp, -5, 10)  # Entre -5% et 10%
    
    data = pd.DataFrame({
        'date': dates,
        'inflation': inflation,
        'interest_rate': interest_rate,
        'gdp': gdp
    })
    
    data.set_index('date', inplace=True)
    
    return data


def create_linear_system(bitcoin_data, economic_factors):
    """
    Crée le système linéaire Ax = b à partir des données
    AVEC NORMALISATION pour améliorer le conditionnement
    
    Parameters:
    -----------
    bitcoin_data : DataFrame
        Données Bitcoin
    economic_factors : DataFrame
        Facteurs économiques
    
    Returns:
    --------
    A : ndarray
        Matrice A normalisée (n x 4)
    b : ndarray
        Vecteur b (rendements)
    """
    nb_days = len(bitcoin_data)
    
    # Normaliser le prix moyen (diviser par 10000 pour ramener à une échelle raisonnable)
    avg_price_normalized = bitcoin_data['avg_price'].values / 10000.0
    
    # Matrice A: [intercept, niveau_moyen_normalisé, inflation, taux_directeur]
    A = np.column_stack([
        np.ones(nb_days),  # Intercept
        avg_price_normalized,  # Niveau moyen normalisé
        economic_factors['inflation'].values,  # Inflation
        economic_factors['interest_rate'].values,  # Taux directeur
    ])
    
    # Vecteur b: rendements
    b = bitcoin_data['returns'].values
    
    return A, b


def apply_least_squares(A, b):
    """
    Applique la méthode des moindres carrés: A^T * A * x = A^T * b
    
    Parameters:
    -----------
    A : ndarray
        Matrice A (n x m)
    b : ndarray
        Vecteur b (n)
    
    Returns:
    --------
    A_square : ndarray
        Matrice carrée A^T * A (m x m)
    b_adjusted : ndarray
        Vecteur ajusté A^T * b (m)
    """
    A_square = A.T @ A
    b_adjusted = A.T @ b
    
    return A_square, b_adjusted


def normalize_matrix(A):
    """
    Normalise une matrice pour améliorer la convergence
    
    Parameters:
    -----------
    A : ndarray
        Matrice à normaliser
    
    Returns:
    --------
    A_normalized : ndarray
        Matrice normalisée
    scales : ndarray
        Facteurs d'échelle utilisés
    """
    scales = np.max(np.abs(A), axis=0)
    scales[scales == 0] = 1  # Éviter la division par zéro
    
    A_normalized = A / scales
    
    return A_normalized, scales


if __name__ == "__main__":
    # Test du générateur
    print("=" * 80)
    print("Test du générateur de données Bitcoin")
    print("=" * 80)
    
    # Générer des données
    btc_data = generate_bitcoin_data(100)
    eco_factors = generate_economic_factors(100)
    
    print("\n📊 Données Bitcoin (5 premières lignes):")
    print(btc_data.head())
    
    print("\n💹 Facteurs économiques (5 premières lignes):")
    print(eco_factors.head())
    
    # Créer le système linéaire
    A, b = create_linear_system(btc_data, eco_factors)
    
    print(f"\n🔢 Système linéaire:")
    print(f"   Dimension de A: {A.shape}")
    print(f"   Dimension de b: {b.shape}")
    
    # Appliquer les moindres carrés
    A_square, b_adj = apply_least_squares(A, b)
    
    print(f"\n📐 Après moindres carrés:")
    print(f"   Dimension de A^T·A: {A_square.shape}")
    print(f"   Dimension de A^T·b: {b_adj.shape}")
    print(f"\n   Matrice A^T·A:")
    print(A_square)
    print(f"\n   Vecteur A^T·b:")
    print(b_adj)
    
    print("\n✅ Test terminé avec succès!")
