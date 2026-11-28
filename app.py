import os
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Dashboard EDA - Rotación de Personal (IBM HR)",
    layout="wide",
)

st.title("Análisis Exploratorio: Rotación de Empleados (IBM HR)")
st.write(
    "Dashboard interactivo construido a partir del EDA de la Tarea 3 para explorar "
    "los factores asociados a la rotación (`Attrition`) en la organización. "
    "Los hallazgos describen asociaciones en los datos históricos y no implican "
    "relaciones causales directas."
)


@st.cache_data
def cargar_datos(csv_path: str = "datos.csv") -> pd.DataFrame:
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    path = kagglehub.dataset_download(
        "pavansubhasht/ibm-hr-analytics-attrition-dataset"
    )
    csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(
            "No se encontró ningún archivo CSV en el dataset descargado."
        )

    df_original = pd.read_csv(os.path.join(path, csv_files[0]))
    df_original.to_csv(csv_path, index=False)
    return pd.read_csv(csv_path)


try:
    df = cargar_datos()
except Exception as e:
    st.error(f"Error al cargar los datos: {e}")
    st.stop()


# ==========================================
# PREPARACIÓN DE DATOS Y FILTROS
# ==========================================
df["MonthlyIncome"] = pd.to_numeric(df["MonthlyIncome"], errors="coerce")
df = df.dropna(subset=["MonthlyIncome", "Attrition"])

st.sidebar.title("Filtros del Dashboard")

attrition_opcion = st.sidebar.selectbox(
    "Estado de rotación",
    ["Todos", "Yes", "No"],
    index=0,
)

ingreso_min = int(df["MonthlyIncome"].min())
ingreso_max = int(df["MonthlyIncome"].max())

rango_ingresos = st.sidebar.slider(
    "Rango de ingreso mensual",
    min_value=ingreso_min,
    max_value=ingreso_max,
    value=(ingreso_min, ingreso_max),
)

mostrar_correlacion = st.sidebar.checkbox(
    "Mostrar mapa de correlaciones",
    value=True,
)

# Base filtrada por ingreso para calcular la rotación real del rango
df_ingreso = df[
    (df["MonthlyIncome"] >= rango_ingresos[0])
    & (df["MonthlyIncome"] <= rango_ingresos[1])
].copy()

if attrition_opcion != "Todos":
    df_filtrado = df_ingreso[df_ingreso["Attrition"] == attrition_opcion].copy()
else:
    df_filtrado = df_ingreso.copy()

if df_filtrado.empty:
    st.warning("No hay empleados que coincidan con los filtros seleccionados.")
    st.stop()


# ==========================================
# 1. RESUMEN GENERAL (KPIs)
# ==========================================
st.header("1. Resumen general")
col1, col2, col3, col4 = st.columns(4)

total_emp = len(df_filtrado)
# Evita 100% o 0% cuando se filtra por un único estado de Attrition
tasa_rotacion = (df_ingreso["Attrition"] == "Yes").mean() * 100
edad_prom = df_filtrado["Age"].mean()
ingreso_prom = df_filtrado["MonthlyIncome"].mean()

col1.metric("Total de empleados (vista)", f"{total_emp:,}")
col2.metric("Rotación en el rango de ingreso", f"{tasa_rotacion:.2f}%")
col3.metric("Edad promedio", f"{edad_prom:.1f} años")
col4.metric("Ingreso mensual promedio", f"${ingreso_prom:,.0f}")

if attrition_opcion != "Todos":
    st.caption(
        f"La tasa de rotación ({tasa_rotacion:.2f}%) se calcula sobre el rango "
        f"de ingresos seleccionado antes de filtrar por Attrition = '{attrition_opcion}'."
    )


# ==========================================
# 2. EXPLORACIÓN DE DATOS (TABLA)
# ==========================================
st.header("2. Exploración de datos")
st.write(
    f"Mostrando **{len(df_filtrado):,}** empleados según los filtros seleccionados "
    f"(Rotación: **{attrition_opcion}**, Ingreso mensual: **${rango_ingresos[0]:,} - ${rango_ingresos[1]:,}**)."
)
cols_muestra = [
    "EmployeeNumber",
    "Department",
    "JobRole",
    "Attrition",
    "MonthlyIncome",
    "YearsAtCompany",
    "JobSatisfaction",
    "Age",
]
st.dataframe(df_filtrado[cols_muestra].head(50), use_container_width=True)


# ==========================================
# 3. VISUALIZACIONES (TAREA 3)
# ==========================================
st.header("3. Visualizaciones")

st.subheader("3.1 Ingreso mensual (MonthlyIncome) frente a rotación (Attrition)")
fig1, ax1 = plt.subplots(figsize=(8, 4.2))
sns.boxplot(data=df_filtrado, x="Attrition", y="MonthlyIncome", ax=ax1)
ax1.set_title("Distribución del ingreso mensual según rotación")
ax1.set_xlabel("Rotación (Attrition)")
ax1.set_ylabel("Ingreso mensual (MonthlyIncome)")
st.pyplot(fig1)
plt.close(fig1)

st.subheader(
    "3.2 Antigüedad (YearsAtCompany) frente a ingreso mensual por rotación"
)
fig2, ax2 = plt.subplots(figsize=(8.5, 4.5))
sns.scatterplot(
    data=df_filtrado,
    x="YearsAtCompany",
    y="MonthlyIncome",
    hue="Attrition",
    alpha=0.7,
    ax=ax2,
)
ax2.set_title("Antigüedad vs. Ingreso mensual diferenciando rotación")
ax2.set_xlabel("Años en la empresa (YearsAtCompany)")
ax2.set_ylabel("Ingreso mensual (MonthlyIncome)")
st.pyplot(fig2)
plt.close(fig2)

st.subheader("3.3 Satisfacción laboral por departamento y rotación")
df_sat = (
    df_filtrado.groupby(["Department", "Attrition"], as_index=False)[
        "JobSatisfaction"
    ]
    .mean()
    .rename(columns={"JobSatisfaction": "AvgJobSatisfaction"})
)
fig3, ax3 = plt.subplots(figsize=(9, 4.5))
sns.barplot(
    data=df_sat,
    x="Department",
    y="AvgJobSatisfaction",
    hue="Attrition",
    ax=ax3,
)
ax3.set_title("Satisfacción laboral promedio por departamento y rotación")
ax3.set_xlabel("Departamento (Department)")
ax3.set_ylabel("Satisfacción laboral promedio (JobSatisfaction)")
st.pyplot(fig3)
plt.close(fig3)

if mostrar_correlacion:
    st.subheader("3.4 Mapa de correlaciones complementario (variables numéricas)")
    vars_corr = [
        "Age",
        "MonthlyIncome",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "JobSatisfaction",
        "WorkLifeBalance",
        "DistanceFromHome",
    ]
    cols_disponibles = [
        c for c in vars_corr if c in df_filtrado.select_dtypes(include=np.number).columns
    ]
    if len(cols_disponibles) >= 2:
        corr_matrix = df_filtrado[cols_disponibles].corr()
        fig4, ax4 = plt.subplots(figsize=(9, 6))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax4,
        )
        ax4.set_title("Matriz de correlación de variables numéricas clave")
        st.pyplot(fig4)
        plt.close(fig4)


# ==========================================
# 4. VALIDACIÓN ESTADÍSTICA (TAREA 3)
# ==========================================
st.header("4. Validación estadística")
st.caption(
    "Los resultados estadísticos corresponden al dataset completo de la Tarea 3 "
    "(no se recalculan al cambiar los filtros)."
)

st.markdown("""
- **Diferencia salarial observada:** en promedio, quienes permanecen ganan **$2,045.65** más al mes que quienes abandonan, y su mediana salarial también es mayor (**$5,204.00** frente a **$3,202.00**).
- **Dispersión desigual entre grupos:** la variabilidad de los salarios difiere entre quienes permanecen y quienes rotan, por lo que conviene usar una comparación de promedios que no exija varianzas iguales.
- **Evidencia estadística sólida:** la diferencia promedio encontrada es muy poco probable que ocurra solo por azar en este conjunto de datos.
- **Sesgo hacia salarios altos:** en ambos grupos el promedio supera a la mediana, lo que indica que los salarios más altos empujan el promedio hacia arriba.
""")

resumen_stat_df = pd.DataFrame({
    "Grupo": ["Permanece (No)", "Abandona (Yes)", "Diferencia (No - Yes)"],
    "Media ($)": ["$6,832.74", "$4,787.09", "$2,045.65 (IC 95%: $1,508.24 - $2,583.05)"],
    "DE ($)": ["$4,818.21", "$3,640.21", "Levene p = 0.000118"],
    "Mediana ($)": ["$5,204.00", "$3,202.00", "$2,002.00"],
})
st.dataframe(resumen_stat_df, use_container_width=True)

with st.expander("Ver detalle estadístico técnico"):
    st.markdown("""
    - **Homogeneidad de varianzas (Prueba de Levene):** estadístico = **14.8996**, *p*-value = **0.000118** ($< 0.05$). Se rechaza la igualdad de varianzas (*DE* = **$4,818.21** en quienes permanecen frente a **$3,640.21** en quienes abandonan), justificando el uso de la **prueba $t$ de Welch**.
    - **Prueba $t$ de Welch (`MonthlyIncome` entre `No` y `Yes`):** estadístico $t$ = **7.4826**, *p*-value = **$4.4336 \\times 10^{-13}$** ($< 0.001$).
    - **Magnitud e IC del 95 %:** quienes permanecen ganan en promedio **$2,045.65** más que quienes abandonan, con un intervalo de confianza del 95 % entre **$1,508.24** y **$2,583.05**.
    - **Asimetría de los datos:** en ambos grupos la media supera claramente a la mediana (diferencia de medianas de **$2,002.00**), evidenciando asimetría positiva (cola derecha). Con $n = 1,470$ el Teorema del Límite Central respalda a Welch, y complementar con **Mann-Whitney U** ayuda a reforzar el contraste sobre medianas.
    - **Decisión ($\alpha = 0.05$):** dado que $4.4336 \\times 10^{-13} \\ll 0.05$, se **rechaza la hipótesis nula ($H_0$)** de igualdad de medias.
    """)


# ==========================================
# 5. HALLAZGOS Y RECOMENDACIONES PARA RR. HH.
# ==========================================
st.header("5. Hallazgos y recomendaciones")

st.markdown("""
### Hallazgos clave (asociaciones observadas)
1. **Diferencia salarial asociada a la rotación:** los empleados que abandonan la organización registran ingresos mensuales promedio menores (**$2,045.65** menos) y menor dispersión salarial que quienes permanecen, lo cual describe una asociación en los datos y no una relación causal directa.
2. **Distribución sesgada hacia salarios altos:** la asimetría positiva en `MonthlyIncome` indica que un subgrupo de altos ingresos eleva los promedios, mientras que el grueso de la plantilla se concentra en tramos salariales más bajos.
3. **Antigüedad y satisfacción como señales exploratorias:** al cruzar antigüedad (`YearsAtCompany`), ingreso mensual y satisfacción laboral (`JobSatisfaction`) por departamento (`Department`), es posible ubicar subgrupos donde confluyen menor remuneración o menor satisfacción con mayor rotación.

### Líneas de acción y aspectos por explorar para RR. HH.
- **Revisar bandas salariales (basado en el contraste de `MonthlyIncome`):** auditar la estructura salarial en los roles y departamentos con mayor rotación para detectar posibles rezagos frente a otras áreas.
- **Explorar retención en etapas tempranas (hipótesis por validar):** analizar con mayor detalle el comportamiento de `Attrition` en los primeros años de antigüedad (`YearsAtCompany`) antes de definir programas específicos para ese tramo.
- **Activar seguimiento por departamento según `JobSatisfaction`:** focalizar revisiones de gestión, liderazgo y reconocimiento en los departamentos donde `JobSatisfaction` muestre promedios más bajos en el grupo que rota.
- **Complementar con pruebas no paramétricas (Mann-Whitney U):** dado el sesgo a la derecha en los ingresos, incluir el contraste de medianas como apoyo para evitar que valores salariales altos distorsionen la lectura.
""")
