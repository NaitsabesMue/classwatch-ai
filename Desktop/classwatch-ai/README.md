# ClassWatch AI  
### Système Avancé de Monitoring d’Attention en Environnement Pédagogique  
**Hackathon LLM – 24 Novembre 2025**  
**Équipe : Khalid Rekkassi · Ali Houaoui · Youcef Belhadef · Bilel Keddari**

---

![Interface du système](images/home.jpeg)

## 1. Introduction

ClassWatch AI est une solution intégrée de monitoring d’attention conçue pour les environnements pédagogiques.  
Elle combine la vision par ordinateur, l’analyse comportementale et les modèles de langage avancés (LLM) afin de fournir une évaluation en temps réel de l’engagement des étudiants.

Le projet a été développé dans le cadre du Hackathon LLM 2025, avec pour objectif de démontrer l’efficacité de l’IA dans l’amélioration de la qualité d’enseignement et du pilotage pédagogique.

---

## 2. Objectifs du Projet

- Fournir un système automatisé permettant de mesurer l’attention des étudiants.  
- Identifier les comportements non conformes (distraction, conversations, usage du téléphone).  
- Offrir un tableau de bord temps réel.  
- Générer des rapports exploitables par les enseignants.  
- Illustrer une intégration multimodale complète (vision + NLP + RAG).

---

## 3. Architecture Fonctionnelle

La solution repose sur trois modules principaux :

![Pipeline et Architecture](images/pipeline.jpeg)

### 3.1. Vision par Ordinateur
- Détection d’objets via YOLO v8 (personnes, téléphones).  
- Reconnaissance faciale via MediaPipe.  
- Suivi persistant des étudiants.  
- Détection d’événements : distraction, conversation, proximité.

![Détection YOLO](images/yolo.jpeg)

### 3.2. Analyse IA & Comportement
- Classification des événements (new_student, orange, red, conversation, proximity).  
- Captures contextualisées automatiques.  
- Archivage structuré avec métadonnées.

### 3.3. Intelligence Artificielle Conversationnelle
- Intégration des API Google Gemini et Groq.  
- Analyse, synthèse, génération de rapports.  
- Module RAG pour analyses multi-dossiers.

![Rapport RAG](images/rag.jpeg)

---

## 4. Caractéristiques Clés

- Détection et tracking en temps réel.  
- Statistiques instantanées d’engagement.  
- Interface web ergonomique.  
- Rapports générés automatiquement.  
- Analyse comportementale sur plusieurs sources.  
- Respect strict de la confidentialité (traitement local).

---

## 5. Installation

### 5.1. Prérequis
- Python 3.9+  
- Webcam fonctionnelle (avec droits accordés au terminal / IDE)  
- Linux / Windows / macOS  
- Clés API Gemini / Groq (optionnelles mais recommandées)

### 5.2. Installation (avec environnement virtuel recommandé)

Depuis le dossier du projet :

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt

cp .env.example .env
# Ajouter vos clés API dans .env
```

En cas d’erreur de chargement des poids YOLO liée à PyTorch (`weights_only=True` / `_pickle.UnpicklingError`), utilisez une version de PyTorch < 2.6 ou la dernière version d’Ultralytics.

## Structure du Projet

```
classwatch-ai/
├── web_app.py               # Application Flask (YOLO + monitoring + assistant IA)
├── rag_professionnel.py     # Système RAG d'analyse multi-dossiers (post-session)
├── requirements.txt         # Dépendances Python
├── .env.example             # Configuration exemple
├── screenshots/             # Captures automatiques (créé au premier lancement)
├── templates/
│   └── index_modern.html    # Tableau de bord web moderne
└── README.md
```

---

## Configuration

### Variables d'environnement (.env)

```bash
# Google Gemini (Recommandé - 3M tokens/jour gratuits)
GOOGLE_API_KEY=votre_clé_ici

# Groq (Fallback - 500K tokens/jour)
GROQ_API_KEY=votre_clé_ici
```

Obtenir les clés :
- Google Gemini : https://aistudio.google.com/app/apikey  
- Groq : https://console.groq.com  

---

## Utilisation

### 1. Application Web (Monitoring temps réel)

```bash
python web_app.py
```

Ouvrez http://localhost:8080 dans votre navigateur.

Fonctionnalités disponibles :
- Flux vidéo en direct (caméra sélectionnée automatiquement)  
- Statistiques temps réel (nombre d’étudiants, temps de parole, distractions, téléphones)  
- Liste des étudiants avec détails (ID, nom, statut, temps de distraction)  
- Captures automatiques dans les différents dossiers `screenshots/`  
- Assistant IA intégré dans le tableau de bord (questions sur la classe)  
- Génération de rapport global (bouton dans l’interface)

Notes importantes :
- Les statistiques restent à 0 tant qu’aucun visage n’est détecté par la caméra.  
- Les catégories de distraction (jaune / orange / rouge) dépendent de la durée de distraction : il faut laisser tourner quelques dizaines de secondes pour que les seuils soient atteints.  
- Pour arrêter l’application proprement, faites `Ctrl + C` dans le terminal : la caméra est fermée et les fichiers `session_data.json` et `students_database.json` sont sauvegardés.

### 2. Système RAG (Analyse comportementale)

```bash
python rag_professionnel.py
```

Analyse les captures d'écran dans les dossiers (générés par `web_app.py`) :
- screenshots/conversation/  
- screenshots/red_distraction/  
- screenshots/orange_distraction/  

Génère un rapport HTML professionnel avec métriques détaillées dans :
- `output/rapport_YYYYMMDD_HHMMSS.html` (ouverture automatique dans le navigateur)

Puis lance un chatbot RAG en ligne de commande qui permet de poser des questions sur les incidents détectés.  
Remarque : s’il n’y a aucune capture dans `screenshots/`, le script indiquera qu’aucun incident n’a été trouvé.

---

## Captures Automatiques

Le système prend automatiquement des captures dans ces situations :

1. new_student : Nouveau visage détecté  
2. orange_distraction : Distraction 10-30s  
3. red_distraction : Distraction >30s  
4. conversation : Conversation détectée  
5. proximity : Proximité excessive >5s  

Les captures sont sauvegardées avec métadonnées JSON complètes.

---

## Assistant IA

L'assistant utilise Google Gemini ou Groq pour :

- Générer des rapports de classe complets  
- Répondre à vos questions sur la classe  
- Analyser les tendances d'attention  
- Donner des recommandations pédagogiques  

Exemples de questions :
- "Quels sont les étudiants les plus distraits ?"  
- "Analyse les tendances d'attention"  
- "Donne des recommandations pour cette classe"  

Deux modes principaux :
- Dans l’interface web (`web_app.py`) :  
  - Zone de texte « Assistant pédagogique & Rapport RAG » en bas du tableau de bord.  
  - Bouton **« Poser la question à l’assistant »** → appelle `/chat` avec le contexte en temps réel.  
  - Bouton **« Générer un rapport global »** → appelle `/generate_report` et affiche un rapport Markdown détaillé.  
- Dans le script RAG (`rag_professionnel.py`) :  
  - Chatbot RAG en terminal après génération du rapport HTML (basé sur les captures d’écran enregistrées).

---

## Renommer un Étudiant

Dans le tableau de bord web :
- Chaque étudiant possède un champ texte « Nom » et un bouton **« Renommer »**.  
- Saisissez le nom souhaité, cliquez sur **« Renommer »** :  
  - Le nom est mis à jour dans les statistiques en temps réel.  
  - Le nom est sauvegardé de manière permanente dans `students_database.json`.

---

## Sécurité et Confidentialité

- Données locales : Tout est stocké localement  
- Pas de cloud : Sauf LLM optionnel (Gemini/Groq)  
- Embeddings uniquement : Pas de photos stockées  
- Base chiffrée : Format JSON sécurisé  

---

## Dépannage

### Caméra non détectée

```python
# Dans web_app.py, ligne ~250
selected_camera_index = 0  # Essayer 1, 2, etc.
```

Vérifiez également :
- Les droits caméra pour le terminal / IDE dans les paramètres macOS / Windows.  
- Qu’aucune autre application (Zoom, Teams, etc.) n’utilise déjà la caméra.

### Erreur LLM  
Vérifiez vos clés API dans le fichier `.env`.

### Aucun incident RAG trouvé
- Vérifiez que `web_app.py` a bien tourné avec des événements de distraction / conversation visibles.  
- Contrôlez que des images existent dans les dossiers `screenshots/conversation`, `screenshots/red_distraction`, `screenshots/orange_distraction`.  
- Relancez ensuite `python rag_professionnel.py`.

### Performance lente  
- Réduire la résolution vidéo  
- Désactiver la détection de posture  
- Augmenter decay_rate dans le tracker  

---

## Dépendances Principales

- Flask  
- OpenCV  
- YOLO v8  
- MediaPipe  
- NumPy  
- Google Gemini API  

---

## Contribution

Les contributions sont les bienvenues ! Pour contribuer :

1. Fork le projet  
2. Créer une branche (`git checkout -b feature/AmazingFeature`)  
3. Commit (`git commit -m 'Add AmazingFeature'`)  
4. Push (`git push origin feature/AmazingFeature`)  
5. Ouvrir une Pull Request  
