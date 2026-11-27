# Project QARM

## Installation

```bash
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

Puis ouvrir http://localhost:8501

Dans la barre latérale, trois modes de portefeuille :

- **Recommended** : l'app teste plusieurs γ sous le mandat du client (≤ 40 % par ETF, ≤ 65 % actions, ≤ 10 % or) et garde le portefeuille avec la plus faible probabilité de ruine pour l'âge, la richesse et la dépense saisis. Si l'objectif de 10 % n'est pas atteignable, elle recommande une dépense soutenable.
- **Custom** : on choisit soi-même γ, la part maximale en actions et la part maximale par ETF ; le portefeuille est ré-optimisé à chaque changement.
- **Predefined** : les portefeuilles calculés par les scripts (Constrained MVO, ERC, Equal Weight).

## Structure

- `app.py` : application Streamlit
- `*.py` : scripts d'analyse (à lancer depuis ce dossier)
- `data/` : données et résultats (CSV + graphiques générés par les scripts)
- `.streamlit/` : thème de l'application

## Régénérer les résultats (optionnel)

Les résultats sont déjà dans `data/`. Pour tout recalculer, lancer dans cet ordre :

1. `data_collection.py` : télécharge les prix (yfinance)
2. `portfolio_analysis.py` : rendements, volatilités, covariances
3. `constrained_MVO.py`, `EF.py`, `ERC.py` : portefeuilles
4. `macro_data.py` : taux sans risque (TB3MS) et inflation (CPIAUCSL) de FRED, à télécharger en CSV dans `data/`
5. `oos_backtesting.py` : backtest hors échantillon
6. `risk_metrics.py` : VaR / ES et contributions au risque
7. `retirement_simulation.py` : simulation de retraite
8. `spending_sensitivity.py` : sensibilité au taux de retrait
9. `inflation_sensitivity.py` : sensibilité à l'inflation (2 %, 2,5 %, 3,5 %)
10. `return_sensitivity.py` : sensibilité aux rendements espérés (−1 et −2 points)
11. `objective_selection.py` : choix du portefeuille selon l'objectif du client (ruine ≤ 10 % à 750 k$) et dépense soutenable
