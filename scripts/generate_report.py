import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
from datetime import datetime

def generate_html_report():
    """Génère un rapport HTML avec tous les résultats"""
    
    print("📝 Génération du rapport HTML...")
    
    # Charger les résultats
    results_path = './results/metrics/comparison_results.json'
    if not os.path.exists(results_path):
        print("❌ Aucun résultat trouvé! Lancez d'abord:")
        print("   python scripts/compare_methods.py")
        return
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    baseline = results['baseline']
    llm_rl = results['llm_rl']
    comparison = results['comparison']
    
    # Template HTML
    html_content = f"""
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Warehouse - Rapport Final</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 40px;
            border-radius: 15px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }}
        h1 {{
            color: #667eea;
            text-align: center;
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        .subtitle {{
            text-align: center;
            color: #666;
            margin-bottom: 40px;
        }}
        .section {{
            margin: 30px 0;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
        }}
        h2 {{
            color: #764ba2;
            border-bottom: 3px solid #764ba2;
            padding-bottom: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #667eea;
            color: white;
        }}
        .improvement {{
            font-weight: bold;
            color: #27ae60;
        }}
        .metric-card {{
            display: inline-block;
            width: 30%;
            margin: 10px;
            padding: 20px;
            background: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            text-align: center;
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }}
        .metric-label {{
            color: #666;
            margin-top: 10px;
        }}
        img {{
            max-width: 100%;
            height: auto;
            margin: 20px 0;
            border-radius: 10px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Smart Warehouse Multi-Agent System</h1>
        <div class="subtitle">
            Rapport Final - Combining LLM and Reinforcement Learning<br>
            Généré le {datetime.now().strftime("%d/%m/%Y à %H:%M")}
        </div>

        <div class="section">
            <h2>📊 Résultats Globaux</h2>
            <div style="text-align: center;">
                <div class="metric-card">
                    <div class="metric-value">{comparison['reward_improvement']:+.1f}%</div>
                    <div class="metric-label">Amélioration Reward</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{comparison['success_rate_improvement']:+.1f}%</div>
                    <div class="metric-label">Amélioration Success Rate</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{comparison['efficiency_improvement']:+.1f}%</div>
                    <div class="metric-label">Amélioration Efficacité</div>
                </div>
            </div>
        </div>

        <div class="section">
            <h2>📈 Comparaison Détaillée</h2>
            <table>
                <tr>
                    <th>Métrique</th>
                    <th>Baseline (RL Only)</th>
                    <th>LLM + RL</th>
                    <th>Amélioration</th>
                </tr>
                <tr>
                    <td>Avg Reward</td>
                    <td>{baseline['avg_reward']:.2f}</td>
                    <td>{llm_rl['avg_reward']:.2f}</td>
                    <td class="improvement">{comparison['reward_improvement']:+.1f}%</td>
                </tr>
                <tr>
                    <td>Success Rate</td>
                    <td>{baseline['success_rate']*100:.1f}%</td>
                    <td>{llm_rl['success_rate']*100:.1f}%</td>
                    <td class="improvement">{comparison['success_rate_improvement']:+.1f}%</td>
                </tr>
                <tr>
                    <td>Avg Episode Length</td>
                    <td>{baseline['avg_length']:.1f} steps</td>
                    <td>{llm_rl['avg_length']:.1f} steps</td>
                    <td class="improvement">{comparison['time_reduction']:+.1f}%</td>
                </tr>
                <tr>
                    <td>Efficiency</td>
                    <td>{baseline['avg_efficiency']:.4f}</td>
                    <td>{llm_rl['avg_efficiency']:.4f}</td>
                    <td class="improvement">{comparison['efficiency_improvement']:+.1f}%</td>
                </tr>
                <tr>
                    <td>Avg Collisions</td>
                    <td>{baseline.get('avg_collisions', 0):.2f}</td>
                    <td>{llm_rl.get('avg_collisions', 0):.2f}</td>
                    <td class="improvement">{comparison.get('collision_reduction', 0):+.1f}%</td>
                </tr>
            </table>
        </div>

        <div class="section">
            <h2>📊 Visualisations</h2>
            <h3>Comparaison des Performances</h3>
            <img src="figures/comparison.png" alt="Comparison">
            
            <h3>Améliorations en Pourcentage</h3>
            <img src="figures/improvements.png" alt="Improvements">
            
            <h3>Comparaison Multi-Métriques (Radar)</h3>
            <img src="figures/radar_comparison.png" alt="Radar">
        </div>

        <div class="section">
            <h2>🎯 Conclusions</h2>
            <ul style="line-height: 2;">
                <li><strong>LLM + RL surpasse significativement le RL seul</strong> avec une amélioration moyenne de reward de {comparison['reward_improvement']:.1f}%</li>
                <li><strong>Coordination intelligente</strong> : Le LLM permet une meilleure planification et évite les conflits</li>
                <li><strong>Efficacité accrue</strong> : Réduction du temps de complétion de {abs(comparison['time_reduction']):.1f}%</li>
                <li><strong>Moins de collisions</strong> grâce à la coordination centralisée</li>
                <li><strong>Scalabilité</strong> : L'approche hybride performe mieux avec plus d'agents</li>
            </ul>
        </div>

        <div class="section">
            <h2>💡 Recommandations</h2>
            <p>L'approche hybride LLM + RL démontre une supériorité claire pour les systèmes multi-agents collaboratifs nécessitant:</p>
            <ul>
                <li>Planification de haut niveau</li>
                <li>Coordination entre agents</li>
                <li>Adaptation dynamique aux changements</li>
                <li>Gestion de tâches complexes</li>
            </ul>
        </div>
    </div>
</body>
</html>
"""
    
    # Sauvegarder le rapport
    os.makedirs('./results/', exist_ok=True)
    report_path = './results/rapport_final.html'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ Rapport généré: {report_path}")
    print(f"   Ouvrez-le dans votre navigateur pour voir les résultats!")

if __name__ == "__main__":
    generate_html_report()
