# Eloria

Application Streamlit de découverte de pistes professionnelles.

## Fichiers à déposer dans GitHub
- `app.py`
- `careers.csv`
- `requirements.txt`

Les fichiers `app.py` et `careers.csv` doivent être à la racine du dépôt (au même niveau).

## Déploiement
1. Créez ou ouvrez votre dépôt GitHub.
2. Téléversez ces trois fichiers.
3. Dans Streamlit Community Cloud, choisissez le dépôt, la branche `main` et le fichier principal `app.py`.
4. Déployez l'application.

## Retours utilisateurs
Les retours sont ajoutés à `user_feedback.csv` dans l'environnement de l'application. Sur un hébergement cloud, les fichiers locaux peuvent être réinitialisés lors d'un redémarrage ou d'un redéploiement. Pour conserver durablement les retours d'une application publique, connectez une base de données externe (par exemple Supabase) ou Google Sheets.

## À propos de l'algorithme
La version actuelle utilise TF-IDF et la similarité cosinus, avec des pondérations simples pour la matière, le loisir et des tendances générales associées au type MBTI. Le MBTI n'est pas un outil scientifique de mesure des aptitudes et ne doit pas décider seul d'une orientation.
\n\n## Personnalisation du profil\n- Jusqu'à 2 matières, avec possibilité d'en écrire une autre.\n- Jusqu'à 3 loisirs, avec possibilité d'en écrire un autre.\n

## Présentation et recommandations
- Page d'accueil simplifiée : message de bienvenue et bouton « Commencer » uniquement.
- L'application affiche au maximum deux suggestions professionnelles.
