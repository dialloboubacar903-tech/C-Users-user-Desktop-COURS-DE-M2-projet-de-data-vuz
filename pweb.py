
# app.py
# Portail web amélioré : AI Impact on Jobs 2030

import os

import streamlit as st
import pandas as pd
import plotly.express as px
import kagglehub


# --------------------------------------------------
# Configuration de la page
# --------------------------------------------------
st.set_page_config(
    page_title="AI Impact on Jobs 2030",
    page_icon="🤖",
    layout="wide"
)


# Un peu de CSS pour améliorer le rendu
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 1rem;
    }
    .kpi-card {
        padding: 0.8rem 1rem;
        border-radius: 0.8rem;
        border: 1px solid #e5e7eb;
        background-color: #f9fafb;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #6b7280;
    }
    .kpi-value {
        font-size: 1.3rem;
        font-weight: 600;
        color: #111827;
    }
    .section-title {
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        font-size: 1.3rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Chargement des données (avec cache)
# --------------------------------------------------
@st.cache_data
def load_data():
    path = kagglehub.dataset_download("khushikyad001/ai-impact-on-jobs-2030")
    csv_path = os.path.join(path, "AI_Impact_on_Jobs_2030.csv")
    df = pd.read_csv(csv_path)

    mapping = {
        "Job_Title": "Intitulé_Emploi",
        "Industry": "Secteur",
        "Average_Salary": "Salaire_Moyen",
        "Years_Experience": "Années_Expérience",
        "Education_Level": "Niveau_Éducation",
        "AI_Exposure_Index": "Indice_Exposition_IA",
        "Tech_Growth_Factor": "Facteur_Croissance_Tech",
        "Automation_Probability_2030": "Probabilité_Automatisation_2030",
        "Risk_Category": "Catégorie_Risque",
    }
    for i in range(1, 11):
        mapping[f"Skill_{i}"] = f"Compétence_{i}"

    df.rename(columns=mapping, inplace=True)

    # Suppression des colonnes de compétences si présentes
    competence_cols = [f"Compétence_{i}" for i in range(1, 11)]
    df = df.drop(columns=competence_cols, errors="ignore")

    return df


df = load_data()

num_cols = [
    "Salaire_Moyen",
    "Années_Expérience",
    "Indice_Exposition_IA",
    "Facteur_Croissance_Tech",
    "Probabilité_Automatisation_2030",
]


# --------------------------------------------------
# Sidebar : navigation + filtres globaux
# --------------------------------------------------
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio(
    "Aller à la section :",
    [
        "Introduction",
        "Analyse exploratoire",
        "Analyse du risque",
        "Facteurs de risque",
        "Projection 2030",
        "Conclusion"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("## 🔎 Filtres globaux")

secteurs = ["(Tous)"] + sorted(df["Secteur"].dropna().unique().tolist()) if "Secteur" in df.columns else []
risques = ["(Tous)"] + sorted(df["Catégorie_Risque"].dropna().unique().tolist())

secteur_filter = st.sidebar.selectbox("Filtrer par secteur", secteurs) if secteurs else None
risque_filter = st.sidebar.selectbox("Filtrer par catégorie de risque", risques)

df_filtered = df.copy()
if secteur_filter and secteur_filter != "(Tous)" and "Secteur" in df.columns:
    df_filtered = df_filtered[df_filtered["Secteur"] == secteur_filter]

if risque_filter and risque_filter != "(Tous)":
    df_filtered = df_filtered[df_filtered["Catégorie_Risque"] == risque_filter]


# ==============================
# PAGE 1 – INTRODUCTION
# ==============================
if page == "Introduction":
    st.markdown('<div class="main-title">🤖 AI Impact on Jobs 2030</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Analyse de l’impact de l’intelligence artificielle sur les métiers à l’horizon 2030</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("""
L’essor rapide de l’intelligence artificielle transforme en profondeur le monde du travail.  
Les technologies d’automatisation, d’analyse de données et d’apprentissage automatisé redéfinissent les tâches,
les compétences et même les métiers eux-mêmes.  

Dans ce contexte, il devient essentiel de comprendre comment l’IA influence les différentes professions et
quels emplois seront les plus touchés d’ici 2030.
        """)

        st.markdown("###  Objectifs du projet")
        st.markdown("""
- Comprendre comment l’IA influence les métiers, via l’analyse des tendances d’automatisation.  
- Identifier les emplois les plus exposés d’ici 2030, ainsi que ceux qui restent protégés.  
- Étudier les facteurs de risque : salaire, expérience, éducation, exposition à l’IA, croissance technologique.  
- Formuler des recommandations pour les travailleurs et les entreprises.
        """)

    with col_right:
        st.markdown("** Indicateurs clés (dataset filtré)**")
        n_jobs = df_filtered["Intitulé_Emploi"].nunique()
        mean_auto = df_filtered["Probabilité_Automatisation_2030"].mean()
        mean_salary = df_filtered["Salaire_Moyen"].mean()

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="kpi-card"><div class="kpi-label">Nombre de métiers</div>'
                        f'<div class="kpi-value">{n_jobs}</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="kpi-card"><div class="kpi-label">Risque moyen d\'automatisation</div>'
                        f'<div class="kpi-value">{mean_auto:.2f}</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="kpi-card"><div class="kpi-label">Salaire moyen</div>'
                        f'<div class="kpi-value">{mean_salary:,.0f} $</div></div>', unsafe_allow_html=True)

    st.markdown("### 📁 Aperçu du dataset")
    with st.expander("Afficher un aperçu des données"):
        st.dataframe(df.head())


# ==============================
# PAGE 2 – ANALYSE EXPLORATOIRE
# ==============================
elif page == "Analyse exploratoire":
    st.markdown('<div class="section-title"> Analyse exploratoire</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Statistiques descriptives", "Distributions", "Catégories de risque"])

    with tab1:
        st.markdown("#### Statistiques descriptives (données filtrées)")
        df_stats = df_filtered[num_cols].describe().T
        df_stats["médiane"] = df_filtered[num_cols].median()
        st.dataframe(df_stats)

    with tab2:
        st.markdown("#### Distributions des variables numériques")
        col_selected = st.selectbox(
            "Choisir une variable numérique :",
            num_cols
        )

        fig = px.histogram(
            df_filtered,
            x=col_selected,
            nbins=30,
            marginal="box",
            histnorm="density",
            opacity=0.8,
            title=f"Distribution de {col_selected}"
        )
        fig.update_layout(
            xaxis_title=col_selected,
            yaxis_title="Densité",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("#### Répartition des catégories de risque")
        col_a, col_b = st.columns(2)

        with col_a:
            fig_pie = px.pie(
                df_filtered,
                names="Catégorie_Risque",
                title="Répartition des catégories de risque",
                hole=0.3
            )
            fig_pie.update_layout(template="plotly_white")
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_b:
            for col in num_cols:
                fig_box = px.box(
                    df_filtered,
                    x="Catégorie_Risque",
                    y=col,
                    color="Catégorie_Risque",
                    title=f"{col} par catégorie de risque"
                )
                fig_box.update_layout(
                    xaxis_title="Catégorie de risque",
                    yaxis_title=col,
                    template="plotly_white",
                    height=300
                )
                st.plotly_chart(fig_box, use_container_width=True)


# ==============================
# PAGE 3 – ANALYSE DU RISQUE
# ==============================
elif page == "Analyse du risque":
    st.markdown('<div class="section-title"> Analyse du risque d’automatisation</div>', unsafe_allow_html=True)

    st.markdown("#### Risque d’automatisation par métier (trié)")

    df_sorted = df_filtered.sort_values("Probabilité_Automatisation_2030", ascending=False)
    top_n = st.slider("Nombre de métiers à afficher", 10, 100, 30)

    fig_bar = px.bar(
        df_sorted.head(top_n),
        x="Intitulé_Emploi",
        y="Probabilité_Automatisation_2030",
        title=f"Risque d'automatisation par métier (Top {top_n})",
        color="Probabilité_Automatisation_2030",
        color_continuous_scale="Viridis",
        labels={
            "Intitulé_Emploi": "Métier",
            "Probabilité_Automatisation_2030": "Probabilité d'automatisation"
        }
    )
    fig_bar.update_layout(
        xaxis_tickangle=60,
        height=600,
        template="plotly_white"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("#### Heatmap des corrélations entre variables numériques")
    corr = df_filtered[num_cols].corr()

    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Heatmap des corrélations entre variables numériques"
    )
    fig_corr.update_layout(height=500, template="plotly_white")
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("#### Top 10 métiers les plus / moins exposés")
    col1, col2 = st.columns(2)

    with col1:
        top_risk = df_filtered.sort_values("Probabilité_Automatisation_2030", ascending=False).head(10)
        fig_top = px.bar(
            top_risk,
            x="Intitulé_Emploi",
            y="Probabilité_Automatisation_2030",
            title="Top 10 métiers les plus exposés",
            color="Probabilité_Automatisation_2030",
            color_continuous_scale="Reds"
        )
        fig_top.update_layout(xaxis_tickangle=60, template="plotly_white", height=450)
        st.plotly_chart(fig_top, use_container_width=True)

    with col2:
        low_risk = df_filtered.sort_values("Probabilité_Automatisation_2030", ascending=True).head(10)
        fig_low = px.bar(
            low_risk,
            x="Intitulé_Emploi",
            y="Probabilité_Automatisation_2030",
            title="Top 10 métiers les moins exposés",
            color="Probabilité_Automatisation_2030",
            color_continuous_scale="Blues"
        )
        fig_low.update_layout(xaxis_tickangle=60, template="plotly_white", height=450)
        st.plotly_chart(fig_low, use_container_width=True)


# ==============================
# PAGE 4 – FACTEURS DE RISQUE
# ==============================
elif page == "Facteurs de risque":
    st.markdown('<div class="section-title">🧠 Étude des facteurs qui influencent le risque</div>', unsafe_allow_html=True)

    tab_sal, tab_exp, tab_edu = st.tabs([
        "Salaire & risque",
        "Expérience & risque",
        "Éducation & risque"
    ])

    with tab_sal:
        st.markdown("#### Distribution du salaire moyen")
        fig_sal = px.histogram(
            df_filtered,
            x="Salaire_Moyen",
            nbins=30,
            marginal="rug",
            opacity=0.7,
            histnorm="density",
            title="Distribution du salaire moyen",
            labels={"Salaire_Moyen": "Salaire moyen ($)"}
        )
        fig_sal.update_traces(marker_line_width=0.5)
        fig_sal.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig_sal, use_container_width=True)

        st.markdown("#### Salaire vs Probabilité d’automatisation")
        fig_sal_scatter = px.scatter(
            df_filtered,
            x="Salaire_Moyen",
            y="Probabilité_Automatisation_2030",
            color="Catégorie_Risque",
            title="Salaire vs Probabilité d'automatisation",
            labels={
                "Salaire_Moyen": "Salaire moyen ($)",
                "Probabilité_Automatisation_2030": "Probabilité d'automatisation",
                "Catégorie_Risque": "Catégorie de risque"
            },
            opacity=0.7
        )
        fig_sal_scatter.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig_sal_scatter, use_container_width=True)

    with tab_exp:
        st.markdown("#### Expérience vs Probabilité d’automatisation")
        fig_exp = px.scatter(
            df_filtered,
            x="Années_Expérience",
            y="Probabilité_Automatisation_2030",
            color="Catégorie_Risque",
            title="Années d'expérience vs Probabilité d'automatisation",
            labels={
                "Années_Expérience": "Années d'expérience",
                "Probabilité_Automatisation_2030": "Probabilité d'automatisation",
                "Catégorie_Risque": "Catégorie de risque"
            },
            opacity=0.7
        )
        fig_exp.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig_exp, use_container_width=True)

    with tab_edu:
        st.markdown("#### Probabilité d’automatisation selon le niveau d’éducation")
        edu_mean = (
            df_filtered.groupby("Niveau_Éducation")["Probabilité_Automatisation_2030"]
            .mean()
            .reset_index()
        )

        fig_edu = px.line(
            edu_mean,
            x="Niveau_Éducation",
            y="Probabilité_Automatisation_2030",
            markers=True,
            title="Probabilité moyenne d'automatisation par niveau d'éducation",
            labels={
                "Niveau_Éducation": "Niveau d'éducation",
                "Probabilité_Automatisation_2030": "Probabilité moyenne d'automatisation"
            }
        )
        fig_edu.update_layout(template="plotly_white", height=450)
        st.plotly_chart(fig_edu, use_container_width=True)

    st.markdown("""
**Synthèse :**

- Les métiers les mieux rémunérés sont globalement **un peu moins exposés**.  
- L’expérience joue un rôle, mais ne protège pas totalement certains métiers.  
- Le niveau d'éducation apparaît comme un **fort facteur protecteur**.
    """)


# ==============================
# PAGE 5 – PROJECTION 2030
# ==============================
elif page == "Projection 2030":
    st.markdown('<div class="section-title">🌍 Projection des métiers d’ici 2030</div>', unsafe_allow_html=True)

    df_jobs = df_filtered.groupby("Intitulé_Emploi", as_index=False)["Probabilité_Automatisation_2030"].mean()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Top 15 métiers les plus exposés")
        df_top = df_jobs.nlargest(15, "Probabilité_Automatisation_2030")

        fig_top15 = px.bar(
            df_top,
            x="Intitulé_Emploi",
            y="Probabilité_Automatisation_2030",
            title="Top 15 métiers les plus exposés",
            color="Probabilité_Automatisation_2030",
            color_continuous_scale="Reds",
            labels={
                "Intitulé_Emploi": "Métier",
                "Probabilité_Automatisation_2030": "Probabilité d'automatisation"
            }
        )
        fig_top15.update_layout(
            xaxis_tickangle=60,
            template="plotly_white",
            height=500
        )
        st.plotly_chart(fig_top15, use_container_width=True)

    with col2:
        st.markdown("#### Top 15 métiers les plus protégés")
        df_bottom = df_jobs.nsmallest(15, "Probabilité_Automatisation_2030")

        fig_bottom15 = px.bar(
            df_bottom,
            x="Intitulé_Emploi",
            y="Probabilité_Automatisation_2030",
            title="Top 15 métiers les moins exposés",
            color="Probabilité_Automatisation_2030",
            color_continuous_scale="Blues",
            labels={
                "Intitulé_Emploi": "Métier",
                "Probabilité_Automatisation_2030": "Probabilité d'automatisation"
            }
        )
        fig_bottom15.update_layout(
            xaxis_tickangle=60,
            template="plotly_white",
            height=500
        )
        st.plotly_chart(fig_bottom15, use_container_width=True)


# ==============================
# PAGE 6 – CONCLUSION
# ==============================
elif page == "Conclusion":
    st.markdown('<div class="section-title">🧾 Conclusion générale</div>', unsafe_allow_html=True)

    st.markdown("""
L’étude menée à partir du dataset **AI Impact on Jobs 2030** met en évidence une transformation profonde du marché du travail sous l’effet de l’intelligence artificielle.  
Les analyses montrent que l’automatisation n’affectera pas tous les métiers de la même manière.
    """)

    st.markdown("""
Les métiers qui combinent **expertise**, **analyse**, **créativité** et **technologie** apparaissent comme les grands gagnants de cette transition,  
tandis que les emplois les plus standardisés et répétitifs sont les plus vulnérables.
    """)

    st.markdown("""
Dans ce contexte, le **développement des compétences**, l’**apprentissage continu** et l’**adaptation permanente**  
deviennent essentiels pour construire l’avenir du travail et renforcer la résilience des travailleurs comme des organisations.
    """)

    st.success("✅ Portail complété – utilise le menu de gauche pour explorer de nouveau les différentes sections.")


# --------------------------------------------------
# Personnalisation du fond d'écran
# --------------------------------------------------        


# FIN DE L'APPLICATION