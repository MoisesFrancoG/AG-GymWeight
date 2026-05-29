"""
================================================================================
GYMWEIGHT-GA: Dashboard Streamlit
================================================================================
Interfaz web moderna para configurar, ejecutar y visualizar el algoritmo
genetico de distribucion optima de racks de pesas.
================================================================================
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from ga_engine import GymConfig, Individual, run_ga_diverse

# ---------------------------------------------------------------------------
# Configuracion de pagina
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GymWeight-GA",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS Dark Mode + estilos fitness
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Tarjetas de metricas */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px 0;
    }
    .metric-card h2 {
        color: #e94560;
        font-size: 2.2rem;
        margin: 0;
    }
    .metric-card p {
        color: #a8a8b3;
        font-size: 0.95rem;
        margin: 5px 0 0 0;
    }
    /* Header */
    .main-header {
        text-align: center;
        padding: 10px 0 20px 0;
    }
    .main-header h1 {
        color: #e94560;
        font-size: 2.5rem;
        margin-bottom: 0;
    }
    .main-header p {
        color: #a8a8b3;
        font-size: 1.1rem;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: #0a0a1a;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>GymWeight-GA</h1>
    <p>Optimizacion inteligente de distribucion de racks de pesas</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar - Panel de Configuracion
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuracion del Gimnasio")

    st.subheader("Dimensiones")
    col_w, col_h = st.columns(2)
    with col_w:
        gym_w = st.number_input("Ancho (m)", min_value=5.0, max_value=200.0,
                                value=30.0, step=1.0)
    with col_h:
        gym_h = st.number_input("Largo (m)", min_value=5.0, max_value=200.0,
                                value=20.0, step=1.0)

    st.subheader("Racks")
    col_r, col_c = st.columns(2)
    with col_r:
        num_racks = st.number_input("Cantidad", min_value=1, max_value=50,
                                    value=5, step=1)
    with col_c:
        c_max = st.number_input("Capacidad max (kg)", min_value=50.0,
                                max_value=5000.0, value=500.0, step=50.0)

    rho = st.number_input("Separacion minima entre racks (m)",
                          min_value=0.5, max_value=10.0, value=1.5, step=0.1)

    st.subheader("Maquinas")
    # Tabla por defecto
    default_machines = pd.DataFrame({
        "x": [2, 5, 8, 12, 2, 6, 10, 15, 20, 25, 20],
        "y": [3, 3, 3, 3, 10, 10, 10, 10, 5, 12, 15],
        "demanda_kg": [180, 140, 60, 80, 120, 90, 70, 50, 40, 25, 35],
        "frecuencia": [10, 8, 6, 7, 9, 8, 7, 6, 5, 5, 4],
        "nombre": [
            "Rack sentadilla", "Prensa piernas", "Curl femoral",
            "Extension piernas", "Peso muerto", "Banco plano",
            "Banco inclinado", "Press militar", "Remo con barra",
            "Polea baja", "Curl biceps",
        ],
    })

    upload = st.file_uploader(
        "Cargar CSV de maquinas (x, y, demanda_kg, frecuencia, nombre)",
        type=["csv"],
    )

    if upload is not None:
        try:
            machines_df = pd.read_csv(upload)
            required = {"x", "y", "demanda_kg", "frecuencia"}
            if not required.issubset(machines_df.columns):
                st.error(f"El CSV debe tener columnas: {required}")
                machines_df = default_machines.copy()
            if "nombre" not in machines_df.columns:
                machines_df["nombre"] = [f"Maquina {i}" for i in range(len(machines_df))]
        except Exception as e:
            st.error(f"Error al leer CSV: {e}")
            machines_df = default_machines.copy()
    else:
        machines_df = default_machines.copy()

    machines_df = st.data_editor(
        machines_df,
        num_rows="dynamic",
        use_container_width=True,
        key="machines_editor",
    )

    # ---------------------------------------------------------------
    # Zonas de Exclusion - Editor de Tabla + Vista previa
    # ---------------------------------------------------------------
    st.subheader("Zonas de Exclusion")
    st.caption("Define rectangulos (en metros) donde NO se pueden colocar "
               "racks: pasillos, area de cardio, salidas de emergencia, etc. "
               "La vista previa del plano se actualiza automaticamente.")

    zones_upload = st.file_uploader(
        "Cargar CSV de zonas (Nombre, X min, Y min, X max, Y max)",
        type=["csv"],
        key="zones_csv_uploader",
    )

    default_zones_df = pd.DataFrame({
        "Nombre": ["Area de cardio", "Pasillo superior", "Salida emergencia"],
        "X min": [13.0, 0.0, 27.0],
        "Y min": [12.0, 17.0, 0.0],
        "X max": [18.0, 30.0, 30.0],
        "Y max": [18.0, 20.0, 10.0],
    })

    if zones_upload is not None:
        try:
            uploaded_zones = pd.read_csv(zones_upload)
            required_cols = {"X min", "Y min", "X max", "Y max"}
            if not required_cols.issubset(uploaded_zones.columns):
                st.error(f"El CSV debe tener columnas: {required_cols}")
            else:
                if "Nombre" not in uploaded_zones.columns:
                    uploaded_zones["Nombre"] = [f"Zona {i}" for i in range(len(uploaded_zones))]
                default_zones_df = uploaded_zones[["Nombre", "X min", "Y min", "X max", "Y max"]]
        except Exception as e:
            st.error(f"Error al leer CSV de zonas: {e}")

    zones_df = st.data_editor(
        default_zones_df,
        num_rows="dynamic",
        use_container_width=True,
        key="zones_editor",
        column_config={
            "Nombre": st.column_config.TextColumn("Nombre"),
            "X min": st.column_config.NumberColumn("X min (m)", min_value=0.0, max_value=gym_w, step=0.5),
            "Y min": st.column_config.NumberColumn("Y min (m)", min_value=0.0, max_value=gym_h, step=0.5),
            "X max": st.column_config.NumberColumn("X max (m)", min_value=0.0, max_value=gym_w, step=0.5),
            "Y max": st.column_config.NumberColumn("Y max (m)", min_value=0.0, max_value=gym_h, step=0.5),
        },
    )

    # Parsear zonas validas: lista de (nombre, x0, y0, x1, y1)
    exclusion_zones_named = []
    exclusion_zones = []
    if zones_df is not None and len(zones_df) > 0:
        for _, row in zones_df.iterrows():
            try:
                x0, y0, x1, y1 = float(row["X min"]), float(row["Y min"]), float(row["X max"]), float(row["Y max"])
                name = str(row.get("Nombre", "Zona")) if pd.notna(row.get("Nombre")) else "Zona"
                if x1 > x0 and y1 > y0:
                    exclusion_zones.append((x0, y0, x1, y1))
                    exclusion_zones_named.append((name, x0, y0, x1, y1))
            except (ValueError, TypeError):
                pass

    if exclusion_zones:
        st.success(f"{len(exclusion_zones)} zona(s) definida(s)")
    else:
        st.info("Agrega filas en la tabla para definir zonas de exclusion.")

    st.subheader("Parametros del AG")
    col_p, col_g = st.columns(2)
    with col_p:
        pop_size = st.number_input("Poblacion", min_value=10, max_value=500,
                                   value=100, step=10)
    with col_g:
        n_gens = st.number_input("Generaciones", min_value=10, max_value=2000,
                                 value=200, step=10)

    st.caption(f"Se ejecutaran **3 islas independientes** de {n_gens} generaciones "
               f"cada una ({n_gens * 3} generaciones totales) para garantizar "
               f"diversidad en las soluciones.")

    seed = st.number_input("Semilla (reproducibilidad)", min_value=0,
                           max_value=99999, value=42, step=1)

    run_button = st.button("Optimizar", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Funciones de visualizacion Plotly - Estilo Plano Arquitectonico
# ---------------------------------------------------------------------------
def apply_floorplan_style(fig: go.Figure, W: float, H: float) -> None:
    """Aplica estilo de plano de planta arquitectonico a una figura Plotly."""
    # Paredes perimetrales (muro grueso)
    fig.add_shape(type="rect", x0=0, y0=0, x1=W, y1=H,
                  fillcolor="rgba(0,0,0,0)", line=dict(color="#2c3e50", width=5))

    # Cuadricula fina cada 1m
    for x in range(1, int(W)):
        w = 1.5 if x % 5 == 0 else 0.5
        fig.add_shape(type="line", x0=x, y0=0, x1=x, y1=H,
                      line=dict(color="#c8c1b4", width=w, dash="dot"))
    for y in range(1, int(H)):
        w = 1.5 if y % 5 == 0 else 0.5
        fig.add_shape(type="line", x0=0, y0=y, x1=W, y1=y,
                      line=dict(color="#c8c1b4", width=w, dash="dot"))

    # Cotas cada 5m en borde inferior y lateral
    for x in range(0, int(W) + 1, 5):
        fig.add_annotation(x=x, y=-0.9, text=f"{x}m", showarrow=False,
                           font=dict(size=9, color="#7f8c8d"))
    for y in range(0, int(H) + 1, 5):
        fig.add_annotation(x=-1.2, y=y, text=f"{y}m", showarrow=False,
                           font=dict(size=9, color="#7f8c8d"))

    # Dimension total arriba y derecha
    fig.add_annotation(x=W / 2, y=H + 1.2,
                       text=f"<b>{W:.0f} m</b>", showarrow=False,
                       font=dict(size=11, color="#2c3e50"))
    fig.add_shape(type="line", x0=0, y0=H + 0.6, x1=W, y1=H + 0.6,
                  line=dict(color="#2c3e50", width=1.5))
    # Flechitas de cota horizontal
    fig.add_annotation(x=0, y=H + 0.6, text="|", showarrow=False,
                       font=dict(size=10, color="#2c3e50"))
    fig.add_annotation(x=W, y=H + 0.6, text="|", showarrow=False,
                       font=dict(size=10, color="#2c3e50"))

    fig.add_annotation(x=W + 1.8, y=H / 2, text=f"<b>{H:.0f} m</b>",
                       showarrow=False, textangle=-90,
                       font=dict(size=11, color="#2c3e50"))
    fig.add_shape(type="line", x0=W + 0.8, y0=0, x1=W + 0.8, y1=H,
                  line=dict(color="#2c3e50", width=1.5))
    fig.add_annotation(x=W + 0.8, y=0, text="—", showarrow=False,
                       font=dict(size=8, color="#2c3e50"))
    fig.add_annotation(x=W + 0.8, y=H, text="—", showarrow=False,
                       font=dict(size=8, color="#2c3e50"))

    # Norte decorativo
    fig.add_annotation(x=W - 1.0, y=H - 0.8, text="<b>N</b>",
                       showarrow=True, arrowhead=2, arrowsize=1.5,
                       arrowcolor="#2c3e50", ax=0, ay=30,
                       font=dict(size=12, color="#2c3e50"))

    # Layout estilo plano
    margin_x = max(3, W * 0.08)
    margin_y = max(2.5, H * 0.1)
    fig.update_layout(
        xaxis=dict(
            range=[-margin_x, W + margin_x],
            showgrid=False, zeroline=False, showticklabels=False,
            title="", scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(
            range=[-margin_y, H + margin_y],
            showgrid=False, zeroline=False, showticklabels=False,
            title="",
        ),
        plot_bgcolor="#f5f0e8",
        paper_bgcolor="#f5f0e8",
        font=dict(color="#2c3e50"),
        legend=dict(bgcolor="rgba(255,255,255,0.85)",
                    bordercolor="#bdc3c7", borderwidth=1,
                    font=dict(size=11, color="#2c3e50")),
        margin=dict(l=20, r=20, t=20, b=20),
        height=600,
    )


def add_zones_to_figure(fig: go.Figure, zones_named: list) -> None:
    """Agrega zonas de exclusion con estilo de plano y tooltips."""
    for entry in zones_named:
        name, x0, y0, x1, y1 = entry
        w = x1 - x0
        h = y1 - y0
        # Rectangulo con relleno suave y borde solido
        fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1,
                      fillcolor="rgba(180, 60, 60, 0.20)",
                      line=dict(color="#c0392b", width=2))
        # Rayas diagonales simuladas (lineas internas)
        step = 1.5
        diag = 0.0
        while diag < (w + h):
            lx0 = x0 + max(0, diag - h)
            ly0 = y0 + min(diag, h)
            lx1 = x0 + min(diag, w)
            ly1 = y0 + max(0, diag - w)
            fig.add_shape(type="line", x0=lx0, y0=ly0, x1=lx1, y1=ly1,
                          line=dict(color="rgba(192, 57, 43, 0.25)", width=1))
            diag += step
        # Tooltip hover
        fig.add_trace(go.Scatter(
            x=[(x0 + x1) / 2], y=[(y0 + y1) / 2],
            mode="markers",
            marker=dict(size=max(w, h) * 4, color="rgba(0,0,0,0.01)",
                        symbol="square"),
            hoverinfo="text",
            hovertext=(
                f"<b>{name}</b><br>"
                f"Desde: ({x0:.1f}, {y0:.1f})<br>"
                f"Hasta: ({x1:.1f}, {y1:.1f})<br>"
                f"Area: {w:.1f} x {h:.1f} m"
            ),
            showlegend=False,
        ))
        # Etiqueta con fondo
        fig.add_annotation(
            x=(x0 + x1) / 2, y=(y0 + y1) / 2,
            text=f"<b>{name}</b>", showarrow=False,
            font=dict(color="#c0392b", size=11),
            bgcolor="rgba(255,255,255,0.75)", borderpad=3,
        )


def add_machines_to_figure(fig: go.Figure, machines_array: np.ndarray,
                           names: list, hover_extra: list = None) -> None:
    """Agrega maquinas al plano con nombres cortos y tooltips."""
    short_names = [n[:14] for n in names]
    hover = hover_extra if hover_extra else [
        f"<b>{names[i]}</b><br>"
        f"Posicion: ({machines_array[i,0]:.1f}, {machines_array[i,1]:.1f})<br>"
        f"Demanda: {int(machines_array[i,2])} kg<br>"
        f"Frecuencia: {int(machines_array[i,3])} ses/h"
        for i in range(len(machines_array))
    ]
    fig.add_trace(go.Scatter(
        x=machines_array[:, 0], y=machines_array[:, 1],
        mode="markers+text",
        marker=dict(size=16, color="#2c3e50", symbol="square",
                    line=dict(width=2, color="white")),
        text=short_names,
        textposition="top center",
        textfont=dict(size=8, color="#2c3e50", family="Arial"),
        hovertext=hover,
        hoverinfo="text",
        name="Maquinas",
    ))


def build_layout_figure(best: Individual, cfg: GymConfig,
                        machines_df: pd.DataFrame,
                        zones_named: list = None) -> go.Figure:
    """Mapa de resultados con estilo de plano arquitectonico."""
    fig = go.Figure()

    # Zonas de exclusion
    if zones_named is None:
        zones_named = [("Zona exclusion", *z) for z in cfg.exclusion_zones]
    add_zones_to_figure(fig, zones_named)

    machines = cfg.machines
    names = machines_df["nombre"].tolist() if "nombre" in machines_df.columns else [
        f"Maquina {i}" for i in range(len(machines))
    ]

    # Lineas maquina->rack con semaforo de color
    for m in range(machines.shape[0]):
        r = best.assign[m]
        dist = np.sqrt((machines[m, 0] - best.coords[r, 0]) ** 2 +
                       (machines[m, 1] - best.coords[r, 1]) ** 2)
        if dist < 5:
            color = "#27ae60"   # verde
        elif dist < 10:
            color = "#f39c12"   # amarillo
        else:
            color = "#e74c3c"   # rojo

        fig.add_trace(go.Scatter(
            x=[machines[m, 0], best.coords[r, 0]],
            y=[machines[m, 1], best.coords[r, 1]],
            mode="lines",
            line=dict(color=color, width=2.5),
            opacity=0.75,
            hoverinfo="text",
            text=f"{names[m]} -> R{r}<br>Distancia: {dist:.1f}m",
            showlegend=False,
        ))

    # Maquinas
    hover_machines = [
        f"<b>{names[i]}</b><br>"
        f"Posicion: ({machines[i,0]:.1f}, {machines[i,1]:.1f})<br>"
        f"Demanda: {int(machines[i,2])} kg<br>"
        f"Frecuencia: {int(machines[i,3])} ses/h<br>"
        f"Asignada a: R{best.assign[i]}"
        for i in range(machines.shape[0])
    ]
    add_machines_to_figure(fig, machines, names, hover_extra=hover_machines)

    # Racks
    C_r = np.zeros(cfg.R)
    n_machines_per_rack = np.zeros(cfg.R, dtype=int)
    for r in range(cfg.R):
        mask = best.assign == r
        C_r[r] = np.sum(machines[mask, 2])
        n_machines_per_rack[r] = int(np.sum(mask))

    hover_racks = [
        f"<b>Rack R{r}</b><br>"
        f"Posicion: ({best.coords[r,0]:.1f}, {best.coords[r,1]:.1f})<br>"
        f"Carga total: {C_r[r]:.0f} kg / {cfg.C_max:.0f} kg<br>"
        f"Atiende: {n_machines_per_rack[r]} maquinas"
        for r in range(cfg.R)
    ]
    fig.add_trace(go.Scatter(
        x=best.coords[:, 0], y=best.coords[:, 1],
        mode="markers+text",
        marker=dict(size=24, color="#e67300", symbol="star",
                    line=dict(width=3, color="#2c3e50")),
        text=[f"R{r}" for r in range(cfg.R)],
        textposition="bottom center",
        textfont=dict(size=11, color="#2c3e50", family="Arial Black"),
        hovertext=hover_racks,
        hoverinfo="text",
        name="Racks",
    ))

    # Leyenda de semaforo
    for color, label in [("#27ae60", "< 5m (cerca)"),
                         ("#f39c12", "5-10m (medio)"),
                         ("#e74c3c", "> 10m (lejos)")]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="lines",
            line=dict(color=color, width=3), name=label,
        ))

    apply_floorplan_style(fig, cfg.W, cfg.H)
    return fig


def build_convergence_figure(history: list) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(history))),
        y=history,
        mode="lines",
        line=dict(color="#e94560", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(233,69,96,0.1)",
        name="Fitness",
    ))
    fig.update_layout(
        xaxis=dict(title="Generacion", gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(title="Fitness del mejor", gridcolor="rgba(255,255,255,0.1)"),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="white"),
        margin=dict(l=40, r=20, t=30, b=40),
        height=350,
    )
    return fig


# ---------------------------------------------------------------------------
# Ejecucion del AG
# ---------------------------------------------------------------------------
if run_button:
    # Validar tabla de maquinas
    if machines_df is None or len(machines_df) < 2:
        st.error("Se necesitan al menos 2 maquinas.")
        st.stop()

    # Construir config
    machines_array = machines_df[["x", "y", "demanda_kg", "frecuencia"]].values.astype(float)
    # Usar zonas dibujadas, o las predeterminadas si no se dibujo ninguna
    zones = exclusion_zones if exclusion_zones else [
        (13.0, 12.0, 18.0, 18.0), (0.0, 17.0, 30.0, 20.0), (27.0, 0.0, 30.0, 10.0),
    ]
    cfg = GymConfig(
        W=gym_w, H=gym_h, R=num_racks, C_max=c_max, rho=rho,
        machines=machines_array,
        exclusion_zones=zones,
        traffic_zones=zones[:2],
    )

    # Barra de progreso
    progress_bar = st.progress(0, text="Iniciando optimizacion...")
    status_text = st.empty()

    def on_progress(gen: int, total: int, best_fit: float):
        pct = (gen + 1) / total
        progress_bar.progress(pct, text=f"Generacion {gen+1}/{total}")
        status_text.text(f"Mejor fitness actual: {best_fit:.6e}")

    # Ejecutar (3 islas independientes para diversidad en top 3)
    final_pop, history, stats = run_ga_diverse(
        cfg, pop_size=pop_size, n_generations=n_gens,
        n_pairs=pop_size // 2, seed=seed, n_islands=3,
        progress_callback=on_progress,
    )

    progress_bar.progress(1.0, text="Optimizacion completada!")
    status_text.empty()

    # Guardar en session_state
    st.session_state["final_pop"] = final_pop
    st.session_state["history"] = history
    st.session_state["cfg"] = cfg
    st.session_state["machines_df"] = machines_df
    st.session_state["selected_idx"] = 0
    st.session_state["zones_named"] = exclusion_zones_named
    st.session_state["ga_stats"] = stats

# ---------------------------------------------------------------------------
# Mostrar resultados (persisten tras rerun)
# ---------------------------------------------------------------------------
if "final_pop" in st.session_state:
    final_pop = st.session_state["final_pop"]
    history = st.session_state["history"]
    cfg = st.session_state["cfg"]
    mdf = st.session_state["machines_df"]
    sel_idx = st.session_state.get("selected_idx", 0)
    best = final_pop[sel_idx]

    # --- Tarjetas de resumen (metricas intuitivas) ---
    stats = st.session_state.get("ga_stats", {})
    machines = cfg.machines
    dm = machines[:, 2]

    # 1) Reduccion de esfuerzo: cuanto se redujo f1 vs promedio aleatorio inicial
    initial_f1 = stats.get("initial_f1_avg", best.f1)
    if initial_f1 > 0:
        effort_reduction = (1.0 - best.f1 / initial_f1) * 100
    else:
        effort_reduction = 0.0

    # 2) Balance de carga: 1 - coeficiente de variacion (std/media)
    #    100% = todas las cargas iguales, 0% = totalmente desbalanceado
    C_r = np.zeros(cfg.R)
    for r in range(cfg.R):
        C_r[r] = np.sum(dm[best.assign == r])
    mean_load = np.mean(C_r)
    if mean_load > 0:
        balance = (1.0 - best.f2 / mean_load) * 100
        balance = max(0.0, min(100.0, balance))
    else:
        balance = 0.0

    # 3) Seguridad de congestion: 100% si f3=0, decrece con f3
    #    Usar escala relativa: si f3 < 50 es excelente
    if best.f3 <= 0:
        safety = 100.0
    else:
        safety = max(0.0, 100.0 / (1.0 + best.f3 / 100.0))

    c1, c2, c3 = st.columns(3)
    with c1:
        color1 = "#27ae60" if effort_reduction > 30 else ("#f39c12" if effort_reduction > 10 else "#e74c3c")
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color:{color1}">{effort_reduction:.1f}%</h2>
            <p>Reduccion de Esfuerzo de Traslado</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        color2 = "#27ae60" if balance > 70 else ("#f39c12" if balance > 40 else "#e74c3c")
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color:{color2}">{balance:.1f}%</h2>
            <p>Balance de Carga entre Racks</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        color3 = "#27ae60" if safety > 80 else ("#f39c12" if safety > 50 else "#e74c3c")
        st.markdown(f"""
        <div class="metric-card">
            <h2 style="color:{color3}">{safety:.1f}%</h2>
            <p>Seguridad (libre de congestion)</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # --- Mapa y Convergencia ---
    col_map, col_conv = st.columns([2, 1])

    with col_map:
        st.subheader("Mapa de Distribucion")
        zn = st.session_state.get("zones_named", None)
        fig_layout = build_layout_figure(best, cfg, mdf, zones_named=zn)
        st.plotly_chart(fig_layout, use_container_width=True)

    with col_conv:
        st.subheader("Convergencia")
        fig_conv = build_convergence_figure(history)
        st.plotly_chart(fig_conv, use_container_width=True)

        # Leyenda del semaforo
        st.markdown("""
        **Semaforo de Esfuerzo:**
        - 🟢 Verde: distancia < 5m (optima)
        - 🟡 Amarillo: distancia 5-10m (aceptable)
        - 🔴 Rojo: distancia > 10m (punto critico)
        """)

    st.markdown("---")

    # --- Reporte Top 3 ---
    with st.expander("Reporte: Top 3 Configuraciones", expanded=False):
        for rank, ind in enumerate(final_pop[:3]):
            eff = ind.fitness * 100
            bal = 1.0 / (1.0 + ind.f2) * 100
            cong = 1.0 / (1.0 + ind.f3) * 100

            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.markdown(f"**#{rank+1}** — Eficiencia: **{eff:.1f}%** | "
                            f"Balance: **{bal:.1f}%** | "
                            f"Seg. Congestion: **{cong:.1f}%** | "
                            f"Esfuerzo (f1): **{ind.f1:.0f}**")

                # Detalle de racks
                rack_data = []
                for r in range(cfg.R):
                    mask = ind.assign == r
                    load = float(np.sum(cfg.machines[mask, 2]))
                    n_m = int(np.sum(mask))
                    rack_data.append({
                        "Rack": f"R{r}",
                        "X": f"{ind.coords[r,0]:.1f}",
                        "Y": f"{ind.coords[r,1]:.1f}",
                        "Carga (kg)": f"{load:.0f}",
                        "Maquinas": n_m,
                    })
                st.dataframe(pd.DataFrame(rack_data), hide_index=True,
                             use_container_width=True)

            with col_btn:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button(f"Aplicar #{rank+1}", key=f"apply_{rank}"):
                    st.session_state["selected_idx"] = rank
                    st.rerun()

            if rank < 2:
                st.divider()

else:
    # Estado inicial - sin resultados
    st.info("Configura los parametros en el panel lateral y presiona **Optimizar** "
            "para ejecutar el algoritmo genetico.")

    # Mostrar preview del gimnasio vacio con estilo de plano
    machines_array = machines_df[["x", "y", "demanda_kg", "frecuencia"]].values.astype(float)
    names = machines_df["nombre"].tolist()

    fig_preview = go.Figure()

    # Zonas de exclusion
    preview_zones_named = exclusion_zones_named if exclusion_zones_named else [
        ("Area de cardio", 13, 12, 18, 18),
        ("Pasillo superior", 0, 17, 30, 20),
        ("Salida emergencia", 27, 0, 30, 10),
    ]
    add_zones_to_figure(fig_preview, preview_zones_named)

    # Maquinas
    add_machines_to_figure(fig_preview, machines_array, names)

    # Estilo de plano
    apply_floorplan_style(fig_preview, gym_w, gym_h)
    st.plotly_chart(fig_preview, use_container_width=True)
