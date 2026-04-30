# ─────────────────────────────────────────────────────────
# Application Streamlit — Prédiction de prix immobilier
# ─────────────────────────────────────────────────────────
import streamlit as st
from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
from snowflake.ml.registry import Registry
import pandas as pd
import joblib
import altair as alt

# ─────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────
DB_NAME        = 'ML_LAB'
SCHEMA_NAME    = 'ML_SCHEMA'
STAGE_NAME     = 'ML_LAB.ML_SCHEMA.ML_HOL_ASSETS'
MODEL_NAME     = 'HOUSING_PRICE_PREDICTION'
MODEL_VERSION  = 'V1'
PIPELINE_FILE  = 'preprocessing_pipeline.joblib.gz'
LOCAL_PIPELINE = f'/tmp/{PIPELINE_FILE}'

# ─────────────────────────────────────────────────────────
# Titre
# ─────────────────────────────────────────────────────────
st.title("🏠 Prédiction de Prix Immobilier")
st.write(
    "Cette application prédit le prix d'une maison en fonction de ses caractéristiques. "
    "Renseignez les paramètres dans la barre latérale et cliquez sur **Prédire le prix**."
)

# ─────────────────────────────────────────────────────────
# Session Snowflake
# ─────────────────────────────────────────────────────────
session = get_active_session()

# ─────────────────────────────────────────────────────────
# Chargement du pipeline
# ─────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    session.file.get(f'@{STAGE_NAME}/{PIPELINE_FILE}', '/tmp')
    return joblib.load(LOCAL_PIPELINE)

try:
    with st.spinner("Chargement du pipeline de preprocessing..."):
        preprocessing_pipeline = load_pipeline()
except Exception as e:
    st.error(f"Impossible de charger le pipeline : {e}")
    st.stop()

# ─────────────────────────────────────────────────────────
# Interface utilisateur
# ─────────────────────────────────────────────────────────
st.sidebar.header("🏡 Caractéristiques de la maison")

area      = st.sidebar.slider("Surface (m²)",              50, 1000, 200)
bedrooms  = st.sidebar.slider("Nombre de chambres",          1,    6,   3)
bathrooms = st.sidebar.slider("Nombre de salles de bain",    1,    4,   2)
stories   = st.sidebar.slider("Nombre d'étages",             1,    4,   2)
parking   = st.sidebar.slider("Places de parking",           0,    3,   1)

mainroad        = st.sidebar.selectbox("Accès route principale", ["Oui", "Non"])
guestroom       = st.sidebar.selectbox("Chambre d'amis",         ["Oui", "Non"])
basement        = st.sidebar.selectbox("Sous-sol",               ["Oui", "Non"])
hotwaterheating = st.sidebar.selectbox("Chauffage eau chaude",   ["Oui", "Non"])
airconditioning = st.sidebar.selectbox("Climatisation",          ["Oui", "Non"])
prefarea        = st.sidebar.selectbox("Zone privilégiée",       ["Oui", "Non"])

furnishing = st.sidebar.selectbox(
    "État d'ameublement",
    ["furnished", "semi-furnished", "unfurnished"]
)

def to_binary(val): return 1 if val == "Oui" else 0

# ─────────────────────────────────────────────────────────
# Prédiction
# ─────────────────────────────────────────────────────────
if st.sidebar.button("Prédire le prix", type="primary"):
    with st.spinner("Calcul de la prédiction en cours..."):
        try:
            # Étape 1 : Construire le DataFrame brut
            raw_df = pd.DataFrame([[
                area, furnishing,
                to_binary(mainroad), to_binary(guestroom), to_binary(basement),
                to_binary(hotwaterheating), to_binary(airconditioning),
                parking, to_binary(prefarea), bedrooms, bathrooms, stories
            ]], columns=[
                "AREA", "FURNISHING_STATUS",
                "MAINROAD", "GUESTROOM", "BASEMENT",
                "HOT_WATER_HEATING", "AIR_CONDITIONING",
                "PARKING", "PREF_AREA", "BEDROOMS", "BATHROOMS", "STORIES"
            ])

            # Étape 2 : Fit + Transform
            processed_df = preprocessing_pipeline.fit_transform(raw_df)

            # Étape 3 : Nettoyer les noms de colonnes
            processed_df.columns = [
                col.replace('"', '').replace('semi-furnished', 'semi_furnished')
                for col in processed_df.columns
            ]

            # Étape 4 : Supprimer la colonne originale et réordonner
            processed_df = processed_df.drop(columns=["FURNISHING_STATUS"], errors='ignore')

            expected_cols = [
                "AREA", "MAINROAD", "GUESTROOM", "BASEMENT",
                "HOT_WATER_HEATING", "AIR_CONDITIONING", "PARKING", "PREF_AREA",
                "BEDROOMS", "BATHROOMS", "STORIES",
                "FURNISHING_STATUS_OHE_furnished",
                "FURNISHING_STATUS_OHE_unfurnished",
                "FURNISHING_STATUS_OHE_semi_furnished"
            ]
            processed_df = processed_df[expected_cols]

            # Étape 5 : Cast des colonnes OHE en int8
            ohe_cols = [
                "FURNISHING_STATUS_OHE_furnished",
                "FURNISHING_STATUS_OHE_unfurnished",
                "FURNISHING_STATUS_OHE_semi_furnished"
            ]
            processed_df[ohe_cols] = processed_df[ohe_cols].astype("int8")

            # Étape 6 : Appeler le modèle via le Registry
            native_registry = Registry(session=session, database_name=DB_NAME, schema_name=SCHEMA_NAME)
            model = native_registry.get_model(MODEL_NAME)
            model_version = model.version(MODEL_VERSION)

            input_snowpark_df = session.create_dataframe(processed_df)
            result_df = model_version.run(input_snowpark_df, function_name="predict")

            # Étape 7 : Récupérer le résultat (debug + extraction robuste)
            prediction_result = result_df.collect()
            row = prediction_result[0]


            # Extraction robuste : dernière colonne ou colonne contenant "PRICE"
            row_dict = row.as_dict()
            price_key = next(
                (k for k in row_dict if "PRICE" in k.upper() or "OUTPUT" in k.upper()),
                list(row_dict.keys())[-1]  # fallback : dernière colonne
            )
            predicted_price = float(row_dict[price_key])

            # Étape 8 : Afficher le résultat
            st.metric("💰 Prix estimé de la maison", f"{predicted_price:,.0f} €")
            st.success(f"Prédiction générée par le modèle **{MODEL_NAME} — {MODEL_VERSION}**")

            # Étape 9 : Visualisation comparative
            st.subheader("📊 Votre maison vs la moyenne du marché")

            try:
                mean_price = session.table("ML_LAB.ML_SCHEMA.HOUSING_TEST").select(
                    F.avg("PRICE").alias("AVG_PRICE")
                ).to_pandas()['AVG_PRICE'][0]
            except Exception:
                mean_price = session.table("ML_LAB.ML_SCHEMA.HOUSING").select(
                    F.avg("PRICE").alias("AVG_PRICE")
                ).to_pandas()['AVG_PRICE'][0]
            
            # Create comparison data
            chart_data = pd.DataFrame({
                'Type': ['Prédiction', 'Moyenne marché'],
                'Prix': [predicted_price, mean_price]
            })
            
            # Display chart
            chart = alt.Chart(chart_data).mark_bar().encode(
                x=alt.X('Type:N', sort=None),
                y=alt.Y('Prix:Q'),
                color='Type:N',
                tooltip=['Type', 'Prix']
            ).properties(title="Prédiction vs Prix moyen du marché")

            st.altair_chart(chart, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Erreur lors de la prédiction : {e}")
else:
    st.info("👈 Renseignez les caractéristiques dans la barre latérale puis cliquez sur **Prédire le prix**.")