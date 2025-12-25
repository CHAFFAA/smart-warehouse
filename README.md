# 🤖 Smart Warehouse Multi-Agent System

> Combining LLM and Reinforcement Learning for Efficient Collaborative Multi-Agent Systems

## 📋 Description

Ce projet implémente un système multi-agents collaboratif pour la gestion d'un entrepôt intelligent. Il combine :
- **Reinforcement Learning (RL)** : Agents PPO pour l'exécution optimale des actions
- **Large Language Models (LLM)** : Coordinateur intelligent pour la planification et la coordination
- **Communication Protocol** : Système de messages entre LLM et agents RL

## 🎯 Objectifs

- Démontrer la supériorité de l'approche hybride LLM+RL sur le RL seul
- Minimiser le temps de complétion des tâches
- Réduire les collisions entre agents
- Optimiser l'efficacité de la collecte et livraison d'items

## 🏗️ Architecture
```
LLM Coordinator (GPT-4)
    ↓ (planification haut niveau)
Agents RL (PPO)
    ↓ (exécution actions)
Warehouse Environment
    ↓ (feedback)
Retour au LLM
```

## 📦 Installation
```bash
# Cloner le projet
git clone 
cd smart-warehouse

# Créer environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer dépendances
pip install -r requirements.txt

# Configurer les API keys
cp .env.example .env
# Éditer .env et ajouter votre OPENAI_API_KEY
```

## 🚀 Utilisation

### 1. Tester l'environnement
```bash
python test_env.py
```

### 2. Entraîner baseline (RL seul)
```bash
python src/training/train_rl.py
```

### 3. Entraîner avec LLM
```bash
python src/training/train_rl.py --mode llm
```

### 4. Comparer les résultats
```bash
python scripts/compare_methods.py
```

## 📊 Résultats Attendus

- ⏱️ **Temps de complétion** : -30% vs RL seul
- 💥 **Collisions** : -60% grâce à coordination
- 🎯 **Success rate** : +25% sur tâches complexes
- 📈 **Efficacité** : +40% items collectés/step

## 📁 Structure du Projet
```
smart-warehouse/
├── src/
│   ├── environment/     # Environnement Gymnasium
│   ├── agents/          # Agents RL
│   ├── llm/            # Coordinateur LLM
│   ├── communication/   # Protocoles de communication
│   ├── training/        # Scripts d'entraînement
│   └── evaluation/      # Évaluation et métriques
├── config/             # Fichiers de configuration
├── models/             # Modèles sauvegardés
├── logs/               # Logs d'entraînement
├── results/            # Résultats et graphiques
└── requirements.txt
```

## 🛠️ Technologies Utilisées

- **Python 3.10+**
- **Gymnasium** : Environnement RL
- **Stable-Baselines3** : Algorithmes RL (PPO)
- **PyTorch** : Deep Learning
- **OpenAI API** : LLM Coordination
- **Pygame** : Visualisation
- **Matplotlib** : Graphiques

## 📈 Métriques Évaluées

- Total Reward
- Success Rate
- Episode Length
- Collisions
- Items Collected/Delivered
- Efficiency (items/step)

## 👨‍💻 Auteur

Projet académique - Master IA

## 📄 Licence

MIT License
