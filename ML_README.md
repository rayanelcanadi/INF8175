# Hex ML pipeline

Ajouts faits sans modifier les autres fichiers sources du projet, sauf `my_player.py`.

## Contenu
- `ml/parser_dataset.py` : parse les logs `merged_report*.txt` et crée le dataset supervisé.
- `ml/train_policy.py` : entraîne un petit CNN policy-only sur CPU avec PyTorch et exporte les poids.
- `ml/inference_policy.py` : inférence pure NumPy utilisée par `my_player.py`.
- `ml/models/hex_policy_weights.npz` : poids exportés pour l'agent final.

## Pipeline
1. Parse des parties
2. Reconstruction des états intermédiaires
3. Dataset supervisé `(etat -> prochain coup)`
4. Coups du gagnant seulement
5. CNN léger
6. Export des poids pour inférence sans dépendance lourde

## Commandes
```bash
python ml/parser_dataset.py --reports_dir /chemin/vers/reports --output_dir ml/data --winner_only
python ml/train_policy.py --dataset ml/data/policy_examples.npz --output_dir ml/models
```
