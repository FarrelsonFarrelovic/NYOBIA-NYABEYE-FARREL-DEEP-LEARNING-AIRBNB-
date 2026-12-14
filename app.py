import joblib
import pandas as pd
import streamlit as st
import numpy as np

st.set_page_config(page_title="Airbnb NYC", page_icon="🏠", layout="centered")

COULEURS = {"Entire home/apt": ("#00A699", "🏢", "Logement entier"),
            "Private room": ("#7B61FF", "🛏️", "Chambre privée"),
            "Shared room": ("#FF9F1C", "👥", "Chambre partagée")}

st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#FF5A5F 0%,#FF8A5B 45%,#7B61FF 100%);
       padding: 2rem 1.5rem; border-radius: 22px; color: white; margin-bottom: 1.5rem;
       box-shadow: 0 10px 30px rgba(255,90,95,.30);}
.hero h1 {color: white; margin: 0; font-size: 2.2rem;}
.hero p {margin: .4rem 0 0; opacity: .95; font-size: 1.05rem;}
.card {background: white; border-radius: 18px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;
       box-shadow: 0 4px 18px rgba(45,42,74,.08);}
.result {border-radius: 22px; padding: 1.6rem; color: white; text-align: center; margin: 1rem 0;
         box-shadow: 0 10px 30px rgba(0,0,0,.18);}
.result .big {font-size: 2.1rem; font-weight: 800;}
.result .emoji {font-size: 3rem;}
.bar-bg {background: #EEE9F5; border-radius: 10px; height: 14px; overflow: hidden;}
.bar {height: 14px; border-radius: 10px;}
div.stButton > button {background: linear-gradient(90deg,#FF5A5F,#7B61FF); color: white; border: 0;
       border-radius: 14px; padding: .7rem 1rem; font-weight: 700; font-size: 1.05rem; width: 100%;}
div.stButton > button:hover {filter: brightness(1.08); color: white;}
</style>
<div class="hero"><h1>🏠 Airbnb New York</h1>
<p>Un réseau de neurones (ANN TensorFlow) devine le type de logement à partir de l'annonce.</p></div>
""", unsafe_allow_html=True)

@st.cache_resource
def charger():
    return joblib.load("poids.joblib"), joblib.load("preprocessing.joblib")

def predire(couches, x):
    """Passage avant du reseau avec numpy (memes poids que le modele TensorFlow)."""
    for c in couches:
        if c["type"] == "dense":
            x = x @ c["W"] + c["b"]
            if c["act"] == "relu":
                x = np.maximum(x, 0)
            elif c["act"] == "softmax":
                e = np.exp(x - x.max(axis=1, keepdims=True))
                x = e / e.sum(axis=1, keepdims=True)
        else:  # BatchNormalization en mode inference
            x = c["g"] * (x - c["m"]) / np.sqrt(c["v"] + c["eps"]) + c["b"]
    return x

model, p = charger()
zones = p["zones"]

st.markdown("##### 📍 Localisation")
c1, c2 = st.columns(2)
borough = c1.selectbox("Arrondissement", sorted(zones.neighbourhood_group.unique()))
z = zones[zones.neighbourhood_group == borough]
quartier = c2.selectbox("Quartier", sorted(z.neighbourhood))
pos = z[z.neighbourhood == quartier].iloc[0]

st.markdown("##### 💰 Détails de l'annonce")
a, b = st.columns(2)
price = a.number_input("Prix par nuit ($)", 1, 10000, 100)
nights = a.number_input("Nuits minimum", 1, 365, 2)
reviews = a.number_input("Nombre d'avis", 0, 700, 5)
rpm = b.number_input("Avis par mois", 0.0, 60.0, 0.5)
hosts = b.number_input("Annonces de cet hôte", 1, 330, 1)
avail = b.slider("Disponibilité (jours/an)", 0, 365, 100)

if st.button("✨ Prédire le type de logement"):
    x = pd.DataFrame([{
        "latitude": pos.latitude, "longitude": pos.longitude, "price": price,
        "minimum_nights": nights, "number_of_reviews": reviews,
        "reviews_per_month": rpm if reviews else 0,
        "calculated_host_listings_count": hosts, "availability_365": avail,
        "group_encode": p["fe_group"][borough], "neigh_encode": p["fe_neigh"][quartier],
    }])[p["colonnes"]]
    proba = predire(model, p["scaler"].transform(x))[0]
    best = p["classes"][proba.argmax()]
    col, emo, fr = COULEURS[best]
    st.markdown(f"""<div class="result" style="background:linear-gradient(135deg,{col},{col}CC)">
        <div class="emoji">{emo}</div><div class="big">{fr}</div>
        <div>{best} · confiance {proba.max():.1%}</div></div>""", unsafe_allow_html=True)
    bars = "".join(f"""<div style="margin:.6rem 0"><div style="display:flex;justify-content:space-between">
        <b>{COULEURS[c][1]} {COULEURS[c][2]}</b><span>{v:.1%}</span></div>
        <div class="bar-bg"><div class="bar" style="width:{v*100:.1f}%;background:{COULEURS[c][0]}"></div></div></div>"""
        for c, v in zip(p["classes"], proba))
    st.markdown(f'<div class="card"><b>Probabilités par classe</b>{bars}</div>', unsafe_allow_html=True)
    st.map(pd.DataFrame({"lat": [pos.latitude], "lon": [pos.longitude]}), zoom=12)
