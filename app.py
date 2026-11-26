import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from groq import Groq

st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")

# Cargar el modelo (solo depende del .pkl, no del CSV)
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

modelo = cargar_modelo()

st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")

# Controles en la barra lateral
st.sidebar.header("Lecturas de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 110.0, 60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, step=0.1)
horas = st.sidebar.slider("Horas de operación", 0, 5000, 300, step=10)
presion = st.sidebar.slider("Presión (PSI)", 80.0, 160.0, 92.0, step=0.5)

# Tarjetas con las lecturas actuales
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

# Diagnóstico al presionar el botón
if st.button("Analizar Equipo", type="primary"):
    datos = pd.DataFrame([{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion,
    }])

    estado = int(modelo.predict(datos)[0])
    probs = modelo.predict_proba(datos)[0]
    prob_estado = probs[list(modelo.classes_).index(estado)] * 100

    st.subheader("📊 Diagnóstico del Modelo de ML")
    if estado == 0:
        st.success(f"✅ Operación Normal (Probabilidad: {prob_estado:.1f}%)")
    elif estado == 1:
        st.warning(f"⚠️ Mantenimiento Preventivo requerido (Probabilidad: {prob_estado:.1f}%)")
    else:
        st.error(f"🚨 Fallo Crítico inminente (Probabilidad: {prob_estado:.1f}%)")

    # --- Orden de Trabajo con Groq ---
    st.subheader("🤖 Dictamen / Orden de Trabajo (Groq API)")

    nombres = {0: "OPERACIÓN NORMAL", 1: "MANTENIMIENTO PREVENTIVO", 2: "FALLO CRÍTICO"}
    folio = f"OT-{datetime.now():%Y%m%d-%H%M%S}"

    try:
        # Clave segura
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = ""

        client = Groq(api_key=api_key)

        # Detectar un modelo de chat activo (se excluyen modelos de voz, moderación y embeddings)
        excluir = ["whisper", "guard", "tts", "playai", "embed", "orpheus"]
        modelos_activos = [
            m.id for m in client.models.list().data
            if not any(x in m.id.lower() for x in excluir)
        ]
        modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])

        sistema = "Eres un Jefe de Mantenimiento Industrial con 20 años de experiencia."
        lecturas = (
            f"- Temperatura: {temperatura} °C\n"
            f"- Vibración: {vibracion} mm/s\n"
            f"- Horas de operación: {horas} hrs\n"
            f"- Presión: {presion} PSI\n"
            f"- Diagnóstico del modelo: {nombres[estado]}"
        )

        if estado == 0:
            prompt = (
                f"Lecturas de la máquina:\n{lecturas}\n\n"
                "Redacta un dictamen BREVE (máximo 4 líneas) de monitoreo preventivo."
            )
        else:
            tipo = "URGENTE con protocolo de paro inmediato" if estado == 2 else "PREVENTIVA programada"
            prompt = (
                f"Lecturas de la máquina:\n{lecturas}\n\n"
                f"Genera una Orden de Trabajo {tipo} en Markdown con estas secciones:\n"
                f"1. **Folio:** {folio}\n"
                "2. **Diagnóstico**\n"
                "3. **Acciones Técnicas** (exactamente 3)\n"
                "4. **Equipo de Seguridad (EPP)**"
            )

        respuesta = client.chat.completions.create(
            model=modelo_groq,
            messages=[
                {"role": "system", "content": sistema},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
            max_tokens=1024,
        )
        st.caption(f"⚡ Generado con el modelo: `{modelo_groq}`")
        st.markdown(respuesta.choices[0].message.content)

    except Exception as e:
        st.info("No se pudo generar la Orden de Trabajo con Groq. El diagnóstico de ML sigue siendo válido.")
        st.caption(f"Detalle técnico: {e}")