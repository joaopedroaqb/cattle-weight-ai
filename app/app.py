from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.analytics import (
    load_validation_analysis,
    regression_metrics,
    stability_label,
    weight_bin,
)
from src.config import (
    load_config,
    save_config,
)
from src.dataset_browser import (
    load_split_csv,
    resolve_sample_images,
    sample_table_for_split,
)
from src.engine import CattleWeightEngine


st.set_page_config(
    page_title="Cattle Weight AI • Pilot",
    page_icon="🐄",
    layout="wide",
)


CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
    }

    .hero {
        border: 1px solid rgba(127,127,127,.22);
        border-radius: 18px;
        padding: 22px 24px;
        margin-bottom: 18px;
        background: rgba(127,127,127,.04);
    }

    .hero h1 {
        margin: 0 0 4px 0;
        font-size: 2.1rem;
    }

    .hero p {
        margin: 0;
        opacity: .82;
    }

    .pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba(127,127,127,.25);
        margin-right: 6px;
        margin-top: 8px;
        font-size: .82rem;
    }

    .arch-card {
        border: 1px solid rgba(127,127,127,.22);
        border-radius: 16px;
        padding: 16px;
        min-height: 145px;
        background: rgba(127,127,127,.035);
    }

    .muted {
        opacity: .72;
    }
</style>
"""

st.markdown(
    CUSTOM_CSS,
    unsafe_allow_html=True,
)


cfg = load_config()

st.sidebar.title("Cattle Weight AI")
page = st.sidebar.radio(
    "Navegação",
    [
        "Estimar peso",
        "Validação & gráficos",
        "Arquitetura",
        "Configuração",
    ],
)

st.sidebar.caption(
    "IA embarcada local • sem Kaggle • sem treinamento"
)


@st.cache_resource(show_spinner=False)
def get_engine(
    model_a_path: str,
    model_b_path: str,
    device: str,
) -> CattleWeightEngine:
    return CattleWeightEngine(
        model_a_path=model_a_path,
        model_b_path=model_b_path,
        device=device,
    )


@st.cache_data(show_spinner=False)
def get_validation_data(
    tta_csv: str,
    cv2b_csv: str,
):
    return load_validation_analysis(
        tta_csv=tta_csv,
        cv2b_csv=cv2b_csv,
    )


def hero(
    title: str,
    subtitle: str,
    pills: list[str],
) -> None:
    pills_html = "".join(
        f'<span class="pill">{p}</span>'
        for p in pills
    )

    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            <div>{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def config_status() -> tuple[bool, list[str]]:
    checks = {
        "Model A": Path(cfg["model_a_path"]),
        "Model B": Path(cfg["model_b_path"]),
        "Dataset": Path(cfg["dataset_root"]),
        "Split CSV": Path(cfg["split_csv"]),
    }

    missing = [
        label
        for label, path in checks.items()
        if not path.exists()
    ]

    return len(missing) == 0, missing


def append_pilot_log(
    result: dict,
    source_mode: str,
    source_id: str,
    real_weight_kg: float | None,
    notes: str,
) -> Path:
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = out_dir / "pilot_log.csv"

    row = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "source_mode": source_mode,
        "source_id": source_id,
        "sex": result["sex"],
        "side_present": result["side_present"],
        "rear_present": result["rear_present"],
        "estimated_weight_kg": result[
            "estimated_weight_kg"
        ],
        "model_a_of_kg": result["components"][
            "model_a_of_kg"
        ],
        "model_a_ff_kg": result["components"][
            "model_a_ff_kg"
        ],
        "model_a_tta_70_30_kg": result[
            "components"
        ]["model_a_tta_70_30_kg"],
        "model_b_oo_kg": result["components"][
            "model_b_oo_kg"
        ],
        "tta_disagreement_kg": result[
            "diagnostics"
        ]["tta_disagreement_kg"],
        "model_disagreement_kg": result[
            "diagnostics"
        ]["model_disagreement_kg"],
        "real_weight_kg": (
            real_weight_kg
            if real_weight_kg is not None
            else ""
        ),
        "error_kg": (
            result["estimated_weight_kg"]
            - real_weight_kg
            if real_weight_kg is not None
            else ""
        ),
        "abs_error_kg": (
            abs(
                result["estimated_weight_kg"]
                - real_weight_kg
            )
            if real_weight_kg is not None
            else ""
        ),
        "notes": notes,
    }

    exists = log_path.exists()

    with log_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(row.keys()),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)

    return log_path


def show_prediction(
    result: dict,
    thresholds: dict | None,
) -> None:
    estimate = result["estimated_weight_kg"]
    tta_d = result["diagnostics"][
        "tta_disagreement_kg"
    ]
    model_d = result["diagnostics"][
        "model_disagreement_kg"
    ]

    stability, stability_text = stability_label(
        tta_disagreement=tta_d,
        model_disagreement=model_d,
        thresholds=thresholds,
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Peso estimado",
        f"{estimate:.1f} kg",
    )

    b.metric(
        "Estabilidade",
        stability,
    )

    c.metric(
        "Discordância TTA",
        f"{tta_d:.1f} kg",
    )

    d.metric(
        "Discordância modelos",
        f"{model_d:.1f} kg",
    )

    st.caption(
        stability_text
        + " Este indicador mede estabilidade empírica, "
        + "não uma probabilidade calibrada de acerto."
    )

    comp = result["components"]

    chart_df = pd.DataFrame(
        {
            "Componente": [
                "Model A • OF",
                "Model A • FF",
                "Model A • TTA 70/30",
                "Model B • OO",
                "Ensemble final",
            ],
            "Peso estimado (kg)": [
                comp["model_a_of_kg"],
                comp["model_a_ff_kg"],
                comp["model_a_tta_70_30_kg"],
                comp["model_b_oo_kg"],
                estimate,
            ],
        }
    )

    fig = px.bar(
        chart_df,
        x="Componente",
        y="Peso estimado (kg)",
        text_auto=".1f",
        title="Contribuição dos componentes da IA",
    )

    fig.update_layout(
        height=420,
        xaxis_title="",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


if page == "Estimar peso":
    hero(
        "Cattle Weight AI • Pilot",
        "Estimativa local de peso bovino por visão computacional "
        "com ensemble ConvNeXt e TTA.",
        [
            "IA local",
            "2 modelos",
            "TTA",
            "sem treinamento",
        ],
    )

    ok, missing = config_status()

    if not ok:
        st.error(
            "Configuração incompleta: "
            + ", ".join(missing)
            + ". Abra a página Configuração."
        )
        st.stop()

    try:
        validation_df, thresholds = (
            get_validation_data(
                cfg["tta_validation_csv"],
                cfg["cv2b_validation_csv"],
            )
        )
    except Exception:
        validation_df = None
        thresholds = None

    source_mode = st.radio(
        "Origem das imagens",
        [
            "Enviar imagens",
            "Usar amostra do dataset",
        ],
        horizontal=True,
    )

    side_img = None
    rear_img = None
    sex = "U"
    source_id = ""
    selected_row = None
    dataset_split = None

    if source_mode == "Enviar imagens":
        col_side, col_rear = st.columns(2)

        with col_side:
            side_file = st.file_uploader(
                "Foto lateral",
                type=[
                    "jpg",
                    "jpeg",
                    "png",
                    "webp",
                ],
                key="side_upload",
            )

            if side_file is not None:
                side_img = Image.open(
                    side_file
                ).convert("RGB")

                st.image(
                    side_img,
                    caption="Vista lateral",
                    use_container_width=True,
                )

        with col_rear:
            rear_file = st.file_uploader(
                "Foto traseira",
                type=[
                    "jpg",
                    "jpeg",
                    "png",
                    "webp",
                ],
                key="rear_upload",
            )

            if rear_file is not None:
                rear_img = Image.open(
                    rear_file
                ).convert("RGB")

                st.image(
                    rear_img,
                    caption="Vista traseira",
                    use_container_width=True,
                )

        sex = st.selectbox(
            "Sexo",
            ["U", "F", "M"],
            format_func=lambda x: {
                "U": "Desconhecido",
                "F": "Fêmea",
                "M": "Macho",
            }[x],
        )

        source_id = "upload"

        if (
            side_img is None
            and rear_img is None
        ):
            st.info(
                "Envie pelo menos uma foto. "
                "O modelo aceita uma única vista, "
                "mas lateral + traseira é o modo recomendado."
            )

    else:
        split_df = load_split_csv(
            cfg["split_csv"]
        )

        dataset_split = st.radio(
            "Conjunto",
            [
                "validation",
                "test",
            ],
            horizontal=True,
            format_func=lambda x: {
                "validation": "Validação",
                "test": "TEST blind",
            }[x],
        )

        if dataset_split == "test":
            st.warning(
                "Você está usando imagens do TEST. "
                "O app não mostra nem usa o peso real desses animais. "
                "Para uma tese, mantenha os rótulos do TEST cegos."
            )

        samples = sample_table_for_split(
            split_df,
            dataset_split,
        )

        uid = st.selectbox(
            "Animal",
            samples["animal_uid"].astype(str).tolist(),
        )

        selected_row = samples[
            samples["animal_uid"].astype(str)
            == str(uid)
        ].iloc[0]

        side_img, rear_img = (
            resolve_sample_images(
                selected_row,
                cfg["dataset_root"],
            )
        )

        source_id = str(uid)

        inferred_sex = str(
            selected_row.get(
                "sex",
                "",
            )
        ).strip().upper()

        sex = (
            inferred_sex
            if inferred_sex in {"F", "M"}
            else "U"
        )

        st.caption(
            f"Sexo informado no catálogo: {sex}. "
            "Os nomes dos arquivos não são exibidos "
            "porque o dataset original codifica o peso no filename."
        )

        col_side, col_rear = st.columns(2)

        with col_side:
            if side_img is not None:
                st.image(
                    side_img,
                    caption="Vista lateral",
                    use_container_width=True,
                )
            else:
                st.warning(
                    "Vista lateral ausente."
                )

        with col_rear:
            if rear_img is not None:
                st.image(
                    rear_img,
                    caption="Vista traseira",
                    use_container_width=True,
                )
            else:
                st.warning(
                    "Vista traseira ausente."
                )

    predict_clicked = st.button(
        "Executar IA",
        type="primary",
        use_container_width=True,
    )

    if predict_clicked:
        if (
            side_img is None
            and rear_img is None
        ):
            st.error(
                "Nenhuma imagem disponível."
            )
        else:
            try:
                with st.spinner(
                    "Executando os modelos locais..."
                ):
                    engine = get_engine(
                        cfg["model_a_path"],
                        cfg["model_b_path"],
                        cfg.get(
                            "device",
                            "auto",
                        ),
                    )

                    result = engine.predict(
                        side=side_img,
                        rear=rear_img,
                        sex=sex,
                    )

                    st.session_state[
                        "last_result"
                    ] = result

                    st.session_state[
                        "last_source_mode"
                    ] = source_mode

                    st.session_state[
                        "last_source_id"
                    ] = source_id

                    st.session_state[
                        "last_dataset_split"
                    ] = dataset_split

                    if selected_row is not None:
                        st.session_state[
                            "last_selected_row"
                        ] = selected_row.to_dict()
                    else:
                        st.session_state[
                            "last_selected_row"
                        ] = None

            except Exception as exc:
                st.exception(exc)

    if "last_result" in st.session_state:
        st.divider()

        show_prediction(
            st.session_state[
                "last_result"
            ],
            thresholds=thresholds,
        )

        st.subheader("Registro do piloto")

        saved_split = st.session_state.get(
            "last_dataset_split"
        )

        allow_real = saved_split != "test"

        real_weight = None

        if allow_real:
            use_real = st.checkbox(
                "Registrar peso real para calcular erro",
            )

            if use_real:
                real_weight = st.number_input(
                    "Peso real (kg)",
                    min_value=1.0,
                    max_value=1200.0,
                    value=150.0,
                    step=0.5,
                )
        else:
            st.info(
                "Peso real desabilitado no modo TEST blind."
            )

        notes = st.text_area(
            "Observações",
            placeholder=(
                "Ex.: iluminação ruim, animal inclinado, "
                "oclusão parcial..."
            ),
        )

        if st.button(
            "Salvar resultado no piloto",
            use_container_width=True,
        ):
            path = append_pilot_log(
                result=st.session_state[
                    "last_result"
                ],
                source_mode=st.session_state.get(
                    "last_source_mode",
                    "",
                ),
                source_id=st.session_state.get(
                    "last_source_id",
                    "",
                ),
                real_weight_kg=real_weight,
                notes=notes,
            )

            st.success(
                f"Registro salvo em {path}"
            )


elif page == "Validação & gráficos":
    hero(
        "Validação & gráficos",
        "Painel técnico para acompanhar a evolução do sistema "
        "e gerar evidências para relatório, LinkedIn e pesquisa.",
        [
            "495 validação",
            "MAE",
            "RMSE",
            "R²",
            "erros por faixa",
        ],
    )

    progression = pd.DataFrame(
        {
            "Versão": [
                "CV2 pareado",
                "TTA 4-way",
                "TTA OF/FF 70/30",
                "Ensemble 2 modelos • OOF",
            ],
            "MAE (kg)": [
                22.567687906739,
                22.454643,
                22.420768,
                22.352887,
            ],
        }
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "CV2 pareado",
        "22,568 kg",
    )

    c2.metric(
        "TTA 4-way",
        "22,455 kg",
        delta="-0,113 kg",
    )

    c3.metric(
        "TTA 70/30",
        "22,421 kg",
        delta="-0,147 kg",
    )

    c4.metric(
        "Ensemble OOF",
        "22,353 kg",
        delta="-0,215 kg",
    )

    fig_progress = px.line(
        progression,
        x="Versão",
        y="MAE (kg)",
        markers=True,
        title="Evolução do MAE sem novo treinamento",
    )

    fig_progress.update_layout(
        height=430,
    )

    st.plotly_chart(
        fig_progress,
        use_container_width=True,
    )

    try:
        df, thresholds = get_validation_data(
            cfg["tta_validation_csv"],
            cfg["cv2b_validation_csv"],
        )

        y = df[
            "actual_weight_kg"
        ].to_numpy(float)

        p = df[
            "final_81_19_pred_kg"
        ].to_numpy(float)

        m = regression_metrics(
            y,
            p,
        )

        st.subheader(
            "Ensemble 81/19 nos 495 animais"
        )

        st.caption(
            "Este valor full-validation é exploratório; "
            "a referência robusta principal continua sendo "
            "22,352887 kg OOF."
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "MAE",
            f"{m['mae_kg']:.3f} kg",
        )

        b.metric(
            "RMSE",
            f"{m['rmse_kg']:.3f} kg",
        )

        c.metric(
            "R²",
            f"{m['r2']:.4f}",
        )

        d.metric(
            "Bias",
            f"{m['bias_kg']:+.3f} kg",
        )

        left, right = st.columns(2)

        with left:
            scatter = px.scatter(
                df,
                x="actual_weight_kg",
                y="final_81_19_pred_kg",
                title="Peso real × peso estimado",
                labels={
                    "actual_weight_kg": "Peso real (kg)",
                    "final_81_19_pred_kg": "Peso estimado (kg)",
                },
            )

            lo = float(
                min(
                    df["actual_weight_kg"].min(),
                    df["final_81_19_pred_kg"].min(),
                )
            )

            hi = float(
                max(
                    df["actual_weight_kg"].max(),
                    df["final_81_19_pred_kg"].max(),
                )
            )

            scatter.add_trace(
                go.Scatter(
                    x=[lo, hi],
                    y=[lo, hi],
                    mode="lines",
                    name="Ideal",
                )
            )

            st.plotly_chart(
                scatter,
                use_container_width=True,
            )

        with right:
            hist = px.histogram(
                df,
                x="final_abs_error_kg",
                nbins=35,
                title="Distribuição do erro absoluto",
                labels={
                    "final_abs_error_kg": "Erro absoluto (kg)"
                },
            )

            st.plotly_chart(
                hist,
                use_container_width=True,
            )

        bins = df.copy()

        bins["Faixa"] = bins[
            "actual_weight_kg"
        ].map(weight_bin)

        rows = []

        order = [
            "<100",
            "100–124",
            "125–149",
            "150–174",
            "175–199",
            "200–249",
            "250+",
        ]

        for label in order:
            g = bins[
                bins["Faixa"] == label
            ]

            if len(g) == 0:
                continue

            rows.append(
                {
                    "Faixa": label,
                    "N": len(g),
                    "CV2 base": regression_metrics(
                        g["actual_weight_kg"],
                        g["saved_cv2_pred_kg"],
                    )["mae_kg"],
                    "Ensemble final": regression_metrics(
                        g["actual_weight_kg"],
                        g["final_81_19_pred_kg"],
                    )["mae_kg"],
                }
            )

        by_bin = pd.DataFrame(rows)

        melted = by_bin.melt(
            id_vars=["Faixa", "N"],
            value_vars=[
                "CV2 base",
                "Ensemble final",
            ],
            var_name="Modelo",
            value_name="MAE (kg)",
        )

        fig_bins = px.bar(
            melted,
            x="Faixa",
            y="MAE (kg)",
            color="Modelo",
            barmode="group",
            title="MAE por faixa de peso",
        )

        st.plotly_chart(
            fig_bins,
            use_container_width=True,
        )

        st.dataframe(
            by_bin,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Baixar validação consolidada (CSV)",
            data=df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                "validation_final_ensemble.csv"
            ),
            mime="text/csv",
        )

        with st.expander(
            "Limiares empíricos de estabilidade"
        ):
            st.json(thresholds)

    except Exception as exc:
        st.warning(
            "Os CSVs locais de validação não estão disponíveis "
            "ou não puderam ser carregados."
        )
        st.code(str(exc))


elif page == "Arquitetura":
    hero(
        "Arquitetura da IA",
        "Pipeline local completo. Os pesos dos modelos já existem; "
        "esta aplicação apenas executa inferência.",
        [
            "ConvNeXt-Tiny",
            "320×320",
            "side + rear",
            "ensemble",
        ],
    )

    cols = st.columns(5)

    cards = [
        (
            "1. Entrada",
            "Foto lateral + foto traseira + sexo. "
            "Uma vista ausente é substituída por imagem preta "
            "e registrada no metadata.",
        ),
        (
            "2. Pré-processamento",
            "PadToSquare → Resize 320×320 → Tensor → "
            "normalização ImageNet.",
        ),
        (
            "3. Model A",
            "ConvNeXt-Tiny compartilhada. "
            "Usamos OF e FF para TTA.",
        ),
        (
            "4. Model B",
            "Segundo checkpoint ConvNeXt-Tiny já treinado, "
            "usado em orientação OO.",
        ),
        (
            "5. Ensemble",
            "BASE=0,70×OF+0,30×FF; "
            "FINAL=0,81×BASE+0,19×ModelB.",
        ),
    ]

    for col, (
        title,
        text,
    ) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="arch-card">
                    <strong>{title}</strong>
                    <p class="muted">{text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    st.subheader("Arquitetura interna de cada ConvNeXt")

    st.code(
        """
SIDE  ─┐
       ├── ConvNeXt-Tiny compartilhada ── fs (768)
REAR  ─┘                                └─ fr (768)

Fusão:
[ fs | fr | abs(fs-fr) | metadata(5) ]
              ↓
          2309 features
              ↓
        Linear 2309→512
              ↓
             GELU
              ↓
        Dropout 0.25
              ↓
         Linear 512→128
              ↓
             GELU
              ↓
        Dropout 0.15
              ↓
          Linear 128→1
              ↓
      peso normalizado
              ↓
           peso em kg
        """,
        language="text",
    )

    st.subheader("IA embarcada")

    st.markdown(
        """
        O aplicativo contém **inferência local de redes neurais**
        ConvNeXt-Tiny. Não é uma chamada para Kaggle e não depende
        de um serviço externo para estimar o peso.

        A etapa de refinamento atual usa **TTA e ensemble de modelos
        já treinados**, portanto abrir o aplicativo ou executar uma
        previsão **não treina** nem altera os pesos da IA.
        """
    )

    st.subheader("Referência experimental")

    refs = cfg[
        "validation_references"
    ]

    st.json(refs)


else:
    hero(
        "Configuração",
        "Ajuste os caminhos locais. O aplicativo tenta preencher "
        "automaticamente os caminhos usados no projeto atual.",
        [
            "Windows",
            "checkpoints locais",
            "dataset local",
        ],
    )

    model_a = st.text_input(
        "Checkpoint Model A",
        value=cfg["model_a_path"],
    )

    model_b = st.text_input(
        "Checkpoint Model B",
        value=cfg["model_b_path"],
    )

    dataset_root = st.text_input(
        "Pasta raiz do dataset",
        value=cfg["dataset_root"],
    )

    split_csv = st.text_input(
        "animals_with_split.csv",
        value=cfg["split_csv"],
    )

    tta_validation_csv = st.text_input(
        "CV2.1 TTA validation predictions",
        value=cfg["tta_validation_csv"],
    )

    cv2b_validation_csv = st.text_input(
        "CV2B validation predictions",
        value=cfg["cv2b_validation_csv"],
    )

    output_dir = st.text_input(
        "Pasta de saída",
        value=cfg["output_dir"],
    )

    device = st.selectbox(
        "Device",
        ["auto", "cpu", "cuda"],
        index=[
            "auto",
            "cpu",
            "cuda",
        ].index(
            cfg.get(
                "device",
                "auto",
            )
        ),
    )

    if st.button(
        "Salvar configuração",
        type="primary",
    ):
        cfg["model_a_path"] = model_a
        cfg["model_b_path"] = model_b
        cfg["dataset_root"] = dataset_root
        cfg["split_csv"] = split_csv
        cfg["tta_validation_csv"] = (
            tta_validation_csv
        )
        cfg["cv2b_validation_csv"] = (
            cv2b_validation_csv
        )
        cfg["output_dir"] = output_dir
        cfg["device"] = device

        save_config(cfg)

        get_engine.clear()
        get_validation_data.clear()

        st.success(
            "Configuração salva em config.json."
        )

    st.subheader("Status")

    for label, path in {
        "Model A": model_a,
        "Model B": model_b,
        "Dataset": dataset_root,
        "Split": split_csv,
        "TTA validation": tta_validation_csv,
        "CV2B validation": cv2b_validation_csv,
    }.items():
        if Path(path).exists():
            st.success(
                f"{label}: encontrado"
            )
        else:
            st.error(
                f"{label}: não encontrado"
            )
