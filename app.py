from pathlib import Path
from datetime import datetime
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
CAREERS_FILE = BASE_DIR / "careers.csv"
FEEDBACK_FILE = BASE_DIR / "user_feedback.csv"

st.set_page_config(page_title="Eloria", page_icon="✨", layout="centered")

# Identité visuelle Eloria : crème, lilas et prune, avec une mise en page plus éditoriale.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
.stApp { background: #F7F5F2; color: #292432; font-family: 'DM Sans', sans-serif; }
.block-container { max-width: 980px; padding-top: 2.4rem; padding-bottom: 3rem; }
h1, h2, h3 { color: #30263D; font-family: 'Playfair Display', serif !important; }
h1 { font-size: 3.2rem !important; letter-spacing: -1.5px; }
p, label, .stMarkdown { color: #514A59; }
[data-testid="stSidebar"] { background: #EEE8F4; }
div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
  background: #765B88; color: #fff; border: 1px solid #765B88;
  border-radius: 12px; min-height: 3rem; font-weight: 700;
}
div.stButton > button { border-radius: 12px; border: 1px solid #DDD4E4; }
div.stButton > button:hover { border-color: #765B88; color: #765B88; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
  background: #FFFEFC; border-color: #DED6E4; border-radius: 10px;
}
.eloria-kicker { color: #876F96; font-size: .78rem; letter-spacing: 3px; font-weight: 700; }
.eloria-hero { background: linear-gradient(120deg,#EEE7F3 0%,#FDFBF8 72%);
  border: 1px solid #E5DCEB; border-radius: 24px; padding: 2rem; margin: 1rem 0 1.5rem; }
.eloria-card { background: #FFFEFC; border: 1px solid #E8E1E8; border-radius: 18px;
  padding: 1.25rem 1.4rem; margin: .8rem 0; box-shadow: 0 5px 18px rgba(56,39,66,.045); }
.eloria-note { background: #F0EAF3; border-left: 3px solid #9276A2; padding: .85rem 1rem;
  border-radius: 8px; color: #554A60; }
div[data-testid="stMultiSelect"] span[data-baseweb="tag"] { background: #E8DDED; color: #493953; }
hr { border-color: #E6DFE7; }
</style>
""", unsafe_allow_html=True)

MBTI = ["INTJ","INTP","ENTJ","ENTP","INFJ","INFP","ENFJ","ENFP",
        "ISTJ","ISFJ","ESTJ","ESFJ","ISTP","ISFP","ESTP","ESFP"]
SUBJECTS = ["Mathématiques","Informatique","Sciences","Physique","Chimie","SVT",
            "Langues","Littérature","Sciences humaines","Philosophie","Histoire",
            "Géographie","Économie","Arts plastiques"]
HOBBIES = ["Photographie","Lecture","Écriture","Dessin","Sport","Animaux","Nature",
           "Voyage","Musique","Cuisine","Jeux vidéo","Programmation","Réseaux sociaux",
           "Bénévolat","Recherche","Design","Jardinage","Cinéma","Création numérique"]

# Tendances indicatives des préférences MBTI. Le MBTI n'est pas un test d'aptitude.
MBTI_TAGS = {
"INTJ":"Analytique;Autonome;Stratégique;Recherche;Technique",
"INTP":"Logique;Recherche;Analytique;Autonome;Technique",
"ENTJ":"Leadership;Stratégique;Organisation;Dynamique;Collectif",
"ENTP":"Créativité;Curiosité;Adaptabilité;Communication;Innovation",
"INFJ":"Empathie;Écoute;Recherche;Relationnel;Autonome",
"INFP":"Empathie;Créativité;Autonome;Écoute;Arts",
"ENFJ":"Pédagogie;Empathie;Leadership;Communication;Relationnel",
"ENFP":"Créativité;Communication;Adaptabilité;Curiosité;Relationnel",
"ISTJ":"Rigueur;Précision;Organisation;Structuré;Analytique",
"ISFJ":"Empathie;Patience;Organisation;Responsable;Relationnel",
"ESTJ":"Leadership;Organisation;Structuré;Responsable;Dynamique",
"ESFJ":"Communication;Empathie;Relationnel;Collectif;Organisation",
"ISTP":"Logique;Pratique;Technique;Autonome;Résolution de problèmes",
"ISFP":"Créativité;Sens esthétique;Pratique;Autonome;Arts",
"ESTP":"Adaptabilité;Dynamique;Pratique;Communication;Initiative",
"ESFP":"Communication;Créativité;Dynamique;Relationnel;Adaptabilité"
}

def load_careers():
    if not CAREERS_FILE.exists():
        st.error("Le fichier careers.csv est introuvable. Ajoutez-le à la racine du dépôt GitHub, au même niveau que app.py.")
        st.stop()
    data = pd.read_csv(CAREERS_FILE).fillna("")
    required = {"career_id","career_name","sector","subjects","hobbies","strengths","work_style"}
    missing = required - set(data.columns)
    if missing:
        st.error("Colonnes manquantes dans careers.csv : " + ", ".join(sorted(missing)))
        st.stop()
    return data

def save_feedback(row):
    new_row = pd.DataFrame([row])
    if FEEDBACK_FILE.exists():
        old = pd.read_csv(FEEDBACK_FILE)
        new_row = pd.concat([old, new_row], ignore_index=True)
    new_row.to_csv(FEEDBACK_FILE, index=False, encoding="utf-8-sig")

def score_careers(data, mbti, subjects, hobbies):
    profile = " ".join(subjects + hobbies + [MBTI_TAGS.get(mbti, "")])
    corpus = (data["subjects"] + " " + data["hobbies"] + " " +
              data["strengths"] + " " + data["work_style"] + " " + data["sector"]).tolist()
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1,2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus + [profile])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    scores = []
    for i, row in data.iterrows():
        subject_text = str(row["subjects"]).lower()
        hobby_text = str(row["hobbies"]).lower()
        subject_bonus = 0.18 * sum(1 for item in subjects if item.lower() in subject_text) / max(1, len(subjects))
        hobby_bonus = 0.18 * sum(1 for item in hobbies if item.lower() in hobby_text) / max(1, len(hobbies))
        mbti_words = [x.strip().lower() for x in MBTI_TAGS.get(mbti, "").split(";")]
        career_words = (str(row["strengths"]) + ";" + str(row["work_style"])).lower()
        mbti_bonus = 0.12 * sum(1 for word in mbti_words if word and word in career_words) / max(1, len(mbti_words))
        scores.append(float(similarities[i]) + subject_bonus + hobby_bonus + mbti_bonus)
    result = data.copy()
    result["score"] = scores
    return result.sort_values("score", ascending=False).reset_index(drop=True)

def reasons(row, subjects, hobbies, mbti):
    reasons = []
    matched_subjects = [x for x in subjects if x.lower() in str(row["subjects"]).lower()]
    matched_hobbies = [x for x in hobbies if x.lower() in str(row["hobbies"]).lower()]
    if matched_subjects:
        reasons.append("matière(s) associée(s) : " + ", ".join(matched_subjects))
    if matched_hobbies:
        reasons.append("loisir(s) associé(s) : " + ", ".join(matched_hobbies))
    tags = [x.strip().lower() for x in MBTI_TAGS.get(mbti, "").split(";")]
    matches = [x for x in tags if x and x in (str(row["strengths"]) + ";" + str(row["work_style"])).lower()]
    if matches:
        reasons.append("certaines tendances associées au MBTI correspondent à " + ", ".join(matches[:3]))
    if not reasons:
        reasons.append("le profil global présente une proximité avec vos réponses")
    return reasons

def page_header():
    st.markdown("<div class='eloria-kicker'>DÉCOUVRIR • COMPRENDRE • CHOISIR</div>", unsafe_allow_html=True)
    st.title("Eloria")
    st.caption("Votre personnalité, vos intérêts, de nouvelles possibilités.")

if "page" not in st.session_state:
    st.session_state.page = "Accueil"
if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
if "feedback_done" not in st.session_state:
    st.session_state.feedback_done = False

careers = load_careers()
page_header()

with st.sidebar:
    st.markdown("## Eloria")
    st.caption("Orientation professionnelle")
    chosen_page = st.radio("Navigation", ["Accueil", "Questions", "Résultats"],
                           index=["Accueil","Questions","Résultats"].index(st.session_state.page))
    st.session_state.page = chosen_page
    st.markdown("---")
    st.caption("Des suggestions pour explorer vos possibilités, sans décider à votre place.")

if st.session_state.page == "Accueil":
    st.markdown("""
    <div class="eloria-hero" style="text-align:center;padding:3.5rem 2rem;">
      <div class="eloria-kicker">BIENVENUE</div>
      <h1 style="margin:1rem 0;color:#30263D">Bienvenue sur Eloria</h1>
      <p style="font-size:1.08rem;margin:0 auto;max-width:520px">Découvrez le métier qui pourrait vous correspondre.</p>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Commencer", type="primary", use_container_width=True):
        st.session_state.page = "Questions"
        st.rerun()

elif st.session_state.page == "Questions":
    st.markdown("<div class='eloria-kicker'>ÉTAPE 1 SUR 2</div>", unsafe_allow_html=True)
    st.header("Apprenons à vous connaître")
    st.write("Choisissez les réponses qui vous correspondent. Vous pouvez aussi ajouter vos propres idées.")
    with st.form("profile_form"):
        mbti = st.selectbox("1. Quel est votre type MBTI ?", MBTI, index=MBTI.index("ENFP"))
        st.markdown("**2. Quelles matières préférez-vous ?**")
        st.caption("Choisissez une ou deux matières maximum, ou écrivez une matière qui n’est pas dans la liste.")
        subjects_selected = st.multiselect("Matières (2 maximum)", SUBJECTS, max_selections=2, placeholder="Sélectionnez jusqu’à 2 matières")
        subject_custom = st.text_input("Autre matière (facultatif)", placeholder="Ex. : Philosophie du droit")
        st.markdown("**3. Quels sont vos loisirs préférés ?**")
        st.caption("Choisissez un, deux ou trois loisirs maximum, ou ajoutez les vôtres.")
        hobbies_selected = st.multiselect("Loisirs (3 maximum)", HOBBIES, max_selections=3, placeholder="Sélectionnez jusqu’à 3 loisirs")
        hobby_custom = st.text_input("Autre loisir (facultatif)", placeholder="Ex. : Équitation")
        submitted = st.form_submit_button("Découvrir mes suggestions  →", type="primary", use_container_width=True)
    if submitted:
        subjects = subjects_selected.copy()
        hobbies = hobbies_selected.copy()
        if subject_custom.strip():
            subjects.append(subject_custom.strip())
        if hobby_custom.strip():
            hobbies.append(hobby_custom.strip())
        if not subjects:
            st.error("Choisissez ou écrivez au moins une matière.")
        elif not hobbies:
            st.error("Choisissez ou écrivez au moins un loisir.")
        else:
            ranked = score_careers(careers, mbti, subjects, hobbies)
            st.session_state.profile = {"mbti":mbti, "subjects":subjects, "hobbies":hobbies}
            st.session_state.recommendations = ranked.head(2).to_dict("records")
            st.session_state.feedback_done = False
            st.session_state.ask_career = False
            st.session_state.page = "Résultats"
            st.rerun()

elif st.session_state.page == "Résultats":
    if not st.session_state.recommendations:
        st.info("Répondez d'abord aux questions pour obtenir vos suggestions.")
        if st.button("Aller aux questions", type="primary"):
            st.session_state.page = "Questions"
            st.rerun()
    else:
        profile = st.session_state.profile
        st.markdown("<div class='eloria-kicker'>VOTRE EXPLORATION</div>", unsafe_allow_html=True)
        st.header("Vos pistes professionnelles")
        st.write(f"**MBTI :** {profile['mbti']}")
        st.write("**Matières :** " + " · ".join(profile["subjects"]))
        st.write("**Loisirs :** " + " · ".join(profile["hobbies"]))
        for index, row in enumerate(st.session_state.recommendations, start=1):
            st.markdown(f"<div class='eloria-card'><div class='eloria-kicker'>SUGGESTION {index}</div><h3 style='margin:.35rem 0'>{row['career_name']}</h3><span>{row['sector']}</span></div>", unsafe_allow_html=True)
            st.write("**Pourquoi cette suggestion ?**")
            for reason in reasons(row, profile["subjects"], profile["hobbies"], profile["mbti"]):
                st.write("• " + reason.capitalize() + ".")
            st.caption("Correspondance indicative : elle ne mesure ni vos capacités ni votre réussite future.")
        st.divider()
        st.subheader("Ces suggestions vous correspondent-elles ?")
        if not st.session_state.feedback_done:
            col1, col2 = st.columns(2)
            with col1:
                yes = st.button("Oui, elles me correspondent", type="primary", use_container_width=True)
            with col2:
                no = st.button("Non, pas vraiment", use_container_width=True)
            if yes:
                save_feedback({"date":datetime.utcnow().isoformat(timespec="seconds"), "mbti":profile["mbti"],
                               "subjects":"; ".join(profile["subjects"]), "hobbies":"; ".join(profile["hobbies"]),
                               "feedback":"yes", "chosen_career":st.session_state.recommendations[0]["career_name"]})
                st.session_state.feedback_done = True
                st.success("Merci pour votre visite 😊")
            if no:
                st.session_state.ask_career = True
        if st.session_state.get("ask_career", False) and not st.session_state.feedback_done:
            st.write("Quel métier souhaitez-vous exercer et pensez-vous être fait(e) pour vous ?")
            names = sorted(careers["career_name"].unique().tolist())
            selected = st.selectbox("Votre métier préféré", names)
            if st.button("Valider mon choix", type="primary"):
                save_feedback({"date":datetime.utcnow().isoformat(timespec="seconds"), "mbti":profile["mbti"],
                               "subjects":"; ".join(profile["subjects"]), "hobbies":"; ".join(profile["hobbies"]),
                               "feedback":"no", "chosen_career":selected})
                st.session_state.feedback_done = True
                st.session_state.ask_career = False
                st.success("Ah, je pense que ce choix peut aussi vous correspondre. Merci pour votre retour !")
                st.caption("Votre choix est enregistré dans les retours du projet.")
        if st.session_state.feedback_done:
            st.info("Votre retour a été enregistré dans le fichier user_feedback.csv de cette instance.")
        if st.button("Recommencer"):
            st.session_state.recommendations = None
            st.session_state.feedback_done = False
            st.session_state.ask_career = False
            st.session_state.page = "Questions"
            st.rerun()

st.markdown("---")
st.caption("Eloria • Prototype éducatif. Le MBTI est utilisé comme indicateur léger, jamais comme verdict.")
