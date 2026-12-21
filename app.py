import os
import sys
import io
import pandas as pd
import numpy as np
from pathlib import Path

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud

# Ensure project root is in sys.path
sys.path.append(os.path.abspath("."))

from src.deployment.model_loader import XLMInferenceEngine, ASPECTS
from src.deployment.data_processor import (
    DashboardDataProcessor,
    ASPECT_NAMES,
    STANDARD_COLUMNS,
    SENTIMENT_DISPLAY_MAP,
)

def generate_excel_template():
    buffer = io.BytesIO()
    sample_data = [{
        "comment_id": "c_sample_001",
        "video_id": "v_sample_101",
        "user_id_hash": "usr_abc123",
        "text_original": "This electric car is very affordable and the build quality is impressive.",
        "like_count": 15,
        "published_at": "2026-09-01 10:00:00",
        "updated_at": "2026-09-01 10:00:00",
        "extracted_at": "2026-09-02 12:00:00",
        "text_cleaned": "this electric car is very affordable and the build quality is impressive",
        "infra_sentiment": None,
        "ekonomi_sentiment": "positif",
        "kualitas_sentiment": "positif",
        "purnajual_sentiment": None
    }]
    template_df = pd.DataFrame(sample_data, columns=STANDARD_COLUMNS)
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        template_df.to_excel(writer, index=False, sheet_name="Master_Template")
    return buffer.getvalue()

# Page Configuration
st.set_page_config(
    page_title="SentyBoard Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Inter Font, Blue Gradient Sidebar Layout matching misc.md reference)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
    }
    
    h1, h2, h3, h4, h5, h6, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
    }

    .stMarkdown p, .stMarkdown ul, .stMarkdown ol, .stMarkdown li, [data-testid="stMarkdownContainer"] p {
        font-family: 'Inter', sans-serif !important;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* ---------- Sidebar Blue Gradient Layout (Referenced from misc.md) ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #123fb2 0%, #091459 100%) !important;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
        font-size: 15px;
        font-weight: 600;
    }

    /* Hide radio circle dot */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
        display: none !important;
    }

    /* Pill-shaped radio menu options */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        padding: 12px 20px !important;
        border-radius: 25px !important;
        border: 2px solid transparent !important; 
        margin-bottom: 8px !important;
        transition: all 0.3s ease !important;
        cursor: pointer !important;
        width: 100% !important;
        background-color: transparent;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background-color: rgba(255, 255, 255, 0.15) !important;
        transform: translateX(4px) !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        border: 2px solid #FFFFFF !important;
        background-color: rgba(255, 255, 255, 0.25) !important;
    }

    /* ---------- KPI Cards ---------- */
    .kpi-card {
        background-color: #161b22;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
        border-left: 5px solid #3498db;
        margin-bottom: 12px;
    }
    .kpi-title {
        font-size: 0.85rem;
        color: #8b949e;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #f0f6fc;
        margin-top: 5px;
    }

    /* ---------- Header Banner Fallback ---------- */
    .banner-fallback {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 35px 25px;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.12);
    }
    .banner-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: 0.5px;
    }
    .banner-subtitle {
        font-size: 1.05rem;
        opacity: 0.9;
        margin-top: 8px;
    }

    /* ---------- Comment Cards ---------- */
    .comment-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.25);
    }
    .badge-positif, .badge-positive { background-color: #1b4332; color: #75b798; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 0.8rem; }
    .badge-netral, .badge-neutral { background-color: #433511; color: #ffda6a; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 0.8rem; }
    .badge-negatif, .badge-negative { background-color: #4c1d24; color: #ea868f; padding: 4px 10px; border-radius: 12px; font-weight: 600; font-size: 0.8rem; }
</style>

""", unsafe_allow_html=True)


# Cache Model & Processor Initialization
@st.cache_resource(show_spinner="Loading XLM-RoBERTa Model Pipeline...")
def get_xlm_engine():
    try:
        return XLMInferenceEngine()
    except Exception as e:
        print(f"[App Warning] Exception in get_xlm_engine: {e}")
        return XLMInferenceEngine(model_dir="non_existent")  # Fallback to rule engine

def get_data_processor():
    return DashboardDataProcessor()

processor = get_data_processor()


def render_wordcloud(texts, width, height, colormap, stopwords, empty_msg, max_words=80):
    """Generate and render a WordCloud directly as an RGB image without matplotlib backend issues."""
    combined_text = " ".join([t.strip() for t in texts if str(t).strip()])
    if len(combined_text) <= 5:
        st.info(empty_msg)
        return
    try:
        wc = WordCloud(
            width=width,
            height=height,
            background_color="#161b22",
            colormap=colormap,
            max_words=max_words,
            collocations=False,
            stopwords=stopwords,
        ).generate(combined_text)
        st.image(wc.to_array(), use_container_width=True)
    except ValueError:
        st.info(empty_msg)


# 1. Top Header Banner Render (4:1 Ratio)
def render_header_banner():
    banner_path = Path("assets/banner.jpg")
    if banner_path.exists():
        st.image(str(banner_path), use_container_width=True)
    else:
        st.markdown("""
        <div class="banner-fallback">
            <h1 class="banner-title">🚗 Chinese EV ABSA Analytics Dashboard</h1>
            <p class="banner-subtitle">Aspect-Based Sentiment Intelligence Platform for Chinese EV Public Opinion in Indonesia (XLM-RoBERTa Engine)</p>
        </div>
        """, unsafe_allow_html=True)

render_header_banner()


# 2. Sidebar Navigation

nav_selection = st.sidebar.radio(
    "",
    ["ANALYTICS", "LABELING"],
    index=0
)

# ==============================================================================
# MODE 1: DASHBOARD (ANALISIS DATA BERLABEL)
# ==============================================================================
if nav_selection == "ANALYTICS":
    st.title("Sentiment Analytics")
    public_sample_path = Path("data/samples/sample_labeled_comments.csv")
    local_sample_path = Path("data/interim/valid_labeled_comments.csv")
    sample_path = public_sample_path if public_sample_path.exists() else local_sample_path
    
    col_up_title, col_up_sample, col_up_dl = st.columns([2, 1.2, 1.2])
    with col_up_title:
        st.markdown("#### 📂 Upload Master Labeled Dataset (CSV / XLSX)")
    with col_up_sample:
        if sample_path.exists():
            if st.button("📊 Load Sample Data", use_container_width=True, help=f"Load sample dataset {sample_path.name}"):
                st.session_state["mode1_use_sample"] = True
    with col_up_dl:
        excel_template_bytes = generate_excel_template()
        st.download_button(
            label="📄 Download XLSX Template",
            data=excel_template_bytes,
            file_name="template_master_labeled_comments.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

    uploaded_file = st.file_uploader(
        "Select a master CSV or XLSX file containing 4-aspect sentiment labels:",
        type=["csv", "xlsx"],
        key="mode1_main_uploader",
        label_visibility="collapsed"
    )

    df_labeled = None

    if uploaded_file is not None:
        st.session_state["mode1_use_sample"] = False
        try:
            if uploaded_file.name.endswith(".xlsx"):
                df_labeled = pd.read_excel(uploaded_file)
            else:
                df_labeled = pd.read_csv(uploaded_file, encoding="utf-8-sig")
            st.success(f"Successfully loaded file: `{uploaded_file.name}` ({len(df_labeled):,} rows)")
        except Exception as e:
            st.error(f"❌ Failed to read file: {e}")
            st.stop()
    elif st.session_state.get("mode1_use_sample", False) and sample_path.exists():
        try:
            df_labeled = pd.read_csv(sample_path, encoding="utf-8-sig")
            st.info(f"💡 Using Built-in Sample Data: `{sample_path.name}` ({len(df_labeled):,} rows)")
        except Exception as e:
            st.error(f"❌ Failed to read sample data file: {e}")
            st.stop()
    else:
        st.info("👆 Please upload your labeled dataset or click **Load Sample Data** to explore the dashboard.")
        st.stop()

    st.markdown("---")

    # Calculate SaaS Executive KPI Metrics
    metrics = processor.calculate_saas_metrics(df_labeled)

    # Render SaaS KPI Cards
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    
    with kpi1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Comments</div>
            <div class="kpi-value">{metrics['total_comments']:,}</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">YouTube Videos</div>
            <div class="kpi-value">{metrics['videos_analyzed']:,} <span style="font-size: 0.9rem; color: #7f8c8d;">Videos</span></div>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Aspect Coverage</div>
            <div class="kpi-value">{metrics['aspect_coverage_pct']:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Top Aspect</div>
            <div class="kpi-value" style="font-size: 1.3rem;">{metrics['top_aspect']}</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi5:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Dominant Sentiment</div>
            <div class="kpi-value" style="font-size: 1.3rem;">{metrics['top_sentiment']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Dashboard Tabs
    tab_overview, tab_deepdive, tab_toplikes, tab_dataviewer = st.tabs([
        "📈 Executive Summary",
        "🔍 Aspect Deep-Dive",
        "⭐ Top Liked Comments",
        "📋 Data Viewer"
    ])

    # TAB 1: EXECUTIVE OVERVIEW (Strict 2-Column Grid Layout)
    with tab_overview:
        st.subheader("📈 Sentiment & Aspect Distribution Overview")
        df_aspect_sent = processor.prepare_aspect_sentiment_df(df_labeled)

        # ROW 1 (2 Columns): Grouped Bar Chart & Overall Sentiment Pie Chart
        row1_col1, row1_col2 = st.columns(2)

        with row1_col1:
            if not df_aspect_sent.empty:
                fig_bar = px.bar(
                    df_aspect_sent,
                    x="Aspect",
                    y="Count",
                    color="Sentiment",
                    barmode="group",
                    color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"},
                    title="Sentiment Distribution Comparison by Aspect",
                    text_auto=True
                )
                fig_bar.update_layout(height=400, legend_title="Sentiment")
                st.plotly_chart(fig_bar, use_container_width=True)

        with row1_col2:
            df_overall_pie = processor.prepare_overall_sentiment_pie_df(df_labeled)
            if not df_overall_pie.empty and df_overall_pie["Count"].sum() > 0:
                fig_overall_pie = px.pie(
                    df_overall_pie,
                    names="Sentiment",
                    values="Count",
                    hole=0.35,
                    title="Overall Sentiment Share",
                    color="Sentiment",
                    color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}
                )
                fig_overall_pie.update_layout(height=400)
                st.plotly_chart(fig_overall_pie, use_container_width=True)

        st.markdown("---")

        # ROW 2 (2 Columns): Aspect Donut Chart & Aspect Co-occurrence Matrix Heatmap
        row2_col1, row2_col2 = st.columns(2)

        with row2_col1:
            aspect_sums = df_aspect_sent.groupby("Aspect")["Count"].sum().reset_index() if not df_aspect_sent.empty else pd.DataFrame()
            if not aspect_sums.empty and aspect_sums["Count"].sum() > 0:
                fig_donut = px.pie(
                    aspect_sums,
                    names="Aspect",
                    values="Count",
                    hole=0.45,
                    title="Discussion Share by Aspect",
                    color_discrete_sequence=px.colors.qualitative.Pastel
                )
                fig_donut.update_layout(height=400)
                st.plotly_chart(fig_donut, use_container_width=True)

        with row2_col2:
            co_matrix, aspect_labels = processor.prepare_cooccurrence_matrix(df_labeled)
            fig_matrix = px.imshow(
                co_matrix,
                x=aspect_labels,
                y=aspect_labels,
                color_continuous_scale="Blues",
                text_auto=True,
                aspect="auto",
                title="Aspect Co-occurrence Matrix"
            )
            fig_matrix.update_layout(
                height=400,
                coloraxis_showscale=False,
                xaxis_title="Aspect",
                yaxis_title="Aspect"
            )
            st.plotly_chart(fig_matrix, use_container_width=True)

        st.markdown("---")

        # ROW 3 (2 Columns): Word Count Length Distribution per Sentiment & Key Summary Card
        row3_col1, row3_col2 = st.columns(2)

        with row3_col1:
            df_wc_dist = processor.prepare_word_count_distribution_df(df_labeled)
            if not df_wc_dist.empty:
                fig_box = px.box(
                    df_wc_dist,
                    x="Sentiment",
                    y="Word Count",
                    color="Sentiment",
                    color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"},
                    title="Comment Word Count Distribution by Sentiment",
                    points="outliers"
                )
                fig_box.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info("Insufficient data to display word count distribution.")

        with row3_col2:
            tot_lbls = metrics['total_labels']
            pos_c = metrics['pos_count']
            neu_c = metrics['neu_count']
            neg_c = metrics['neg_count']
            pos_p = (pos_c / tot_lbls * 100) if tot_lbls > 0 else 0
            neu_p = (neu_c / tot_lbls * 100) if tot_lbls > 0 else 0
            neg_p = (neg_c / tot_lbls * 100) if tot_lbls > 0 else 0

            st.markdown(f"""
            <div style="background-color: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 25px; box-shadow: 0 4px 12px rgba(0,0,0,0.25); height: 400px; display: flex; flex-direction: column; justify-content: center;">
                <h4 style="color: #58a6ff; margin-top: 0;">Cumulative Sentiment Label Summary</h4>
                <p style="color: #8b949e; font-size: 0.95rem;">Breakdown of total Chinese EV consumer sentiment annotations across 4 key aspects (Infrastructure, Economy, Quality, After-Sales):</p>
                <hr style="margin: 15px 0; border-color: #30363d;">
                <div style="font-size: 1.05rem; line-height: 2.2; font-weight: 600;">
                    <div>📝 Total Label Annotations: <span style="color: #f0f6fc;">{tot_lbls:,}</span></div>
                    <div>🟢 Positive Sentiment: <span style="color: #2ecc71;">{pos_c:,} ({pos_p:.1f}%)</span></div>
                    <div>🟡 Neutral Sentiment: <span style="color: #f1c40f;">{neu_c:,} ({neu_p:.1f}%)</span></div>
                    <div>🔴 Negative Sentiment: <span style="color: #e74c3c;">{neg_c:,} ({neg_p:.1f}%)</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # TAB 2: ASPECT DEEP-DIVE
    with tab_deepdive:
        st.subheader("🔍 Keyword & Sentiment Analysis per Specific Aspect")
        subtab_infra, subtab_ekonomi, subtab_kualitas, subtab_purnajual = st.tabs([
            "🔌 Infrastructure",
            "💰 Economy & Price",
            "🚗 Quality & Durability",
            "🛠️ After-Sales & Service"
        ])

        VISUALIZATION_STOPWORDS = set([
            'ya', 'yang', 'yg', 'nya', 'di', 'ke', 'dan', 'ini', 'itu', 'ada', 'sudah', 'bisa', 'banyak', 
            'lagi', 'sama', 'kalau', 'kalo', 'akan', 'jadi', 'bikin', 'dari', 'pada', 'buat', 'saja', 
            'aja', 'atau', 'dengan', 'untuk', 'lah', 'pun', 'kan', 'kah', 'deh', 'dong', 'kok', 'juga', 
            'masih', 'belum', 'harus', 'gak', 'ga', 'ngga', 'nggak', 'tidak', 'tak', 'gk', 'apa', 'tapi', 
            'tetap', 'biar', 'pakai', 'pake', 'mau', 'orang', 'sih', 'lu', 'gue', 'gw', 
            'gua', 'dia', 'mereka', 'kita', 'kamu', 'anda', 'saya', 'aku', 'sy', 'om', 'bang', 'min', 
            'bro', 'bos', 'gan', 'sist', 'kak', 'bapak', 'ibu', 'pak', 'bu', 'terus', 
            'seperti', 'karena', 'sampai', 'jika', 'bila', 'semua', 'hal', 'bahkan', 'secara', 'malah'
        ])

        subtabs = [
            ("infra_sentiment", subtab_infra, "Infrastructure, Charging Stations & Range"),
            ("ekonomi_sentiment", subtab_ekonomi, "Economy, EV Pricing & Incentives"),
            ("kualitas_sentiment", subtab_kualitas, "Quality, Design, Durability & Performance"),
            ("purnajual_sentiment", subtab_purnajual, "After-Sales & Dealer Service")
        ]

        for col_name, subtab_obj, label_title in subtabs:
            with subtab_obj:
                if col_name in df_labeled.columns:
                    aspect_df = df_labeled[df_labeled[col_name].notnull()]
                    st.write(f"**Total Comments Discussing {label_title}:** `{len(aspect_df):,}` comments")

                    c1, c2 = st.columns([1, 1])
                    with c1:
                        s_counts = aspect_df[col_name].astype(str).str.lower().value_counts()
                        df_s = pd.DataFrame({
                            'Sentiment': [SENTIMENT_DISPLAY_MAP.get(s, s.capitalize()) for s in s_counts.index],
                            'Count': s_counts.values
                        })
                        fig_p = px.pie(
                            df_s,
                            names='Sentiment',
                            values='Count',
                            title=f"Sentiment Distribution - {label_title}",
                            color='Sentiment',
                            color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}
                        )
                        st.plotly_chart(fig_p, use_container_width=True)

                    with c2:
                        st.markdown("**☁️ Overall Keyword WordCloud**")
                        texts = aspect_df['text_cleaned'].dropna().astype(str).tolist() if 'text_cleaned' in aspect_df.columns else aspect_df['text_original'].dropna().astype(str).tolist()
                        render_wordcloud(
                            texts=texts,
                            width=600,
                            height=360,
                            colormap="Set2",
                            stopwords=VISUALIZATION_STOPWORDS,
                            empty_msg="Insufficient text to generate WordCloud.",
                            max_words=80
                        )

                    st.markdown("---")
                    st.markdown(f"#### ☁️ Per-Sentiment Keyword WordCloud — {label_title}")
                    st.caption("Comparing dominant topics and keywords across Positive, Neutral, and Negative sentiments.")

                    c_pos, c_neu, c_neg = st.columns(3)
                    sentiment_configs = [
                        ("positif", "Positive", "🟢", "YlGn", "#2ecc71", c_pos),
                        ("netral", "Neutral", "🟡", "Wistia", "#f1c40f", c_neu),
                        ("negatif", "Negative", "🔴", "autumn", "#e74c3c", c_neg)
                    ]

                    for sent_code, sent_label, icon, cmap_name, text_color, col_obj in sentiment_configs:
                        with col_obj:
                            sub_df = aspect_df[aspect_df[col_name].astype(str).str.lower() == sent_code]
                            count_val = len(sub_df)
                            st.markdown(f"<h5 style='color:{text_color}; margin-bottom: 5px;'>{icon} {sent_label} <span style='font-size: 0.85rem; color: #7f8c8d;'>(N={count_val:,})</span></h5>", unsafe_allow_html=True)
                            
                            if count_val > 0:
                                s_texts = sub_df['text_cleaned'].dropna().astype(str).tolist() if 'text_cleaned' in sub_df.columns else sub_df['text_original'].dropna().astype(str).tolist()
                                render_wordcloud(
                                    texts=s_texts,
                                    width=420,
                                    height=280,
                                    colormap=cmap_name,
                                    stopwords=VISUALIZATION_STOPWORDS,
                                    empty_msg=f"Insufficient text for {sent_label} WordCloud.",
                                    max_words=60
                                )
                            else:
                                st.info(f"No {sent_label} sentiment data available.")

    # TAB 3: TOP LIKED COMMENTS
    with tab_toplikes:
        st.subheader("⭐ Most Popular Comments")
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            sel_aspect = st.selectbox("Select Aspect:", list(ASPECT_NAMES.values()))
        with f_col2:
            sel_sentiment = st.selectbox("Select Sentiment:", ["Positive", "Neutral", "Negative"])
        with f_col3:
            top_n_count = st.slider("Number of Comments to Display:", 3, 20, 5)

        inv_aspect_names = {v: k for k, v in ASPECT_NAMES.items()}
        target_aspect_col = inv_aspect_names[sel_aspect]

        top_comments = processor.filter_top_liked_comments(df_labeled, aspect_col=target_aspect_col, sentiment=sel_sentiment, top_n=top_n_count)

        if not top_comments.empty:
            for idx, row in top_comments.iterrows():
                like_num = int(row.get('like_count', 0)) if pd.notna(row.get('like_count')) else 0
                comment_txt = row.get('text_original', row.get('text_cleaned', ''))
                vid_id = row.get('video_id', '')

                badge_class = f"badge-{sel_sentiment.lower()}"
                
                st.markdown(f"""<div class="comment-card">
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
    <span class="{badge_class}">{sel_sentiment.upper()} — {sel_aspect}</span>
    <span style="font-weight: 700; color: #e67e22;">👍 {like_num:,} Likes</span>
</div>
<p style="font-size: 1.05rem; color: #f0f6fc; margin: 8px 0;">"{comment_txt}"</p>
<div style="font-size: 0.85rem; color: #8b949e;">Video ID: <code style="color: #58a6ff; background-color: rgba(110,118,129,0.4); padding: 2px 6px; border-radius: 4px;">{vid_id}</code></div>
</div>""", unsafe_allow_html=True)

        else:
            st.info(f"No comments found for Aspect **{sel_aspect}** with Sentiment **{sel_sentiment}**.")

    # TAB 4: DATA VIEWER
    with tab_dataviewer:
        st.subheader("📋 Labeled Master Data Table")
        search_query = st.text_input("🔍 Search Comment Text:")
        
        df_display = df_labeled.copy()
        if search_query:
            text_mask = df_display.astype(str).apply(lambda row: row.str.contains(search_query, case=False).any(), axis=1)
            df_display = df_display[text_mask]

        st.dataframe(df_display, use_container_width=True)
        
        # Standardized CSV Export
        std_export_df = processor.standardize_output_dataframe(df_labeled)
        csv_data = std_export_df.to_csv(index=False, encoding="utf-8-sig")
        st.download_button(
            label="📥 Download Labeled Master Data (Standard CSV)",
            data=csv_data,
            file_name="master_labeled_comments_export.csv",
            mime="text/csv"
        )


# ==============================================================================
# MODE 2: PELABELAN (XLM-ROBERTA INFERENCE ENGINE)
# ==============================================================================
else:
    st.title("Inference & Labeling")
    
    xlm_engine = get_xlm_engine()
    if xlm_engine and xlm_engine.is_weights_loaded:
        st.success(f"⚡ **Inference Engine Ready:** XLM-RoBERTa Fine-Tuned Model Loaded | **Device:** `{xlm_engine.device}`")
    else:
        st.info("⚡ **Serverless Cloud API Engine Active:** Using Cloud API & Gemini Engine (RAM Optimized for Cloud)")

    col_raw_title, col_raw_sample = st.columns([2.5, 1])
    with col_raw_title:
        st.markdown("#### 📂 Upload Raw YouTube API Comments (CSV)")
    with col_raw_sample:
        public_raw_sample = Path("data/samples/sample_raw_comments.csv")
        dummy_sample_path = Path("data/dummy/dummy_inference_sample.csv")
        interim_sample_path = Path("data/interim/valid_labeled_comments.csv")
        if public_raw_sample.exists():
            target_raw_sample = public_raw_sample
        elif dummy_sample_path.exists():
            target_raw_sample = dummy_sample_path
        else:
            target_raw_sample = interim_sample_path
        
        if target_raw_sample.exists():
            if st.button("🧪 Load Sample Data", use_container_width=True, help=f"Load sample dataset {target_raw_sample.name}"):
                st.session_state["mode2_use_sample"] = True

    raw_file = st.file_uploader(
        "📂 Upload Raw YouTube API Comments (CSV):",
        type=["csv"],
        key="mode2_main_uploader",
        label_visibility="collapsed"
    )

    df_raw = None

    if raw_file is not None:
        st.session_state["mode2_use_sample"] = False
        try:
            df_raw = pd.read_csv(raw_file, encoding="utf-8-sig")
            st.success(f"✅ Successfully loaded raw file: `{raw_file.name}` ({len(df_raw):,} rows)")
        except Exception as e:
            st.error(f"❌ Failed to read raw CSV file: {e}")
            st.stop()
    elif st.session_state.get("mode2_use_sample", False) and target_raw_sample.exists():
        try:
            df_raw = pd.read_csv(target_raw_sample, encoding="utf-8-sig")
            st.info(f"💡 Using Built-in Sample Data: `{target_raw_sample.name}` ({len(df_raw):,} rows)")
        except Exception as e:
            st.error(f"❌ Failed to read sample data file: {e}")
            st.stop()
    else:
        st.info("👆 Please upload your raw CSV file or click **Load Sample Data** to test inference.")
        st.stop()

    st.subheader("Raw Text Preview")
    st.dataframe(df_raw.head(5), use_container_width=True)

    if st.button("Run Auto-Labeling (XLM-RoBERTa Engine)"):
        with st.spinner("Loading XLM-RoBERTa model & preparing pipeline..."):
            xlm_engine = get_xlm_engine()

        st.info("Running text cleaning & multi-head inference...")
        
        # Step 1: Text Cleaning
        if "text_cleaned" not in df_raw.columns:
            text_col = "text_original" if "text_original" in df_raw.columns else df_raw.columns[0]
            df_raw["text_cleaned"] = processor.clean_text_series(df_raw[text_col])

        # Step 2: Batch Inference
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_progress(pct):
            progress_bar.progress(pct)
            status_text.text(f"Running XLM-RoBERTa inference: {int(pct*100)}%")

        texts_to_predict = df_raw["text_cleaned"].tolist()
        predictions_dict = xlm_engine.predict_batch(texts_to_predict, batch_size=16, progress_callback=update_progress)

        # Assign aspect predictions
        for col_name, preds in predictions_dict.items():
            df_raw[col_name] = preds

        st.success("XLM-RoBERTa Auto-Labeling Completed!")

        # Standardize output columns WITHOUT human_* or rule_* engine columns
        df_final_output = processor.standardize_output_dataframe(df_raw)

        st.subheader("📋 Auto-Labeling Results (First 10 Rows)")
        st.dataframe(df_final_output.head(10), use_container_width=True)

        # Download Button
        csv_export = df_final_output.to_csv(index=False, encoding="utf-8-sig")
        
        st.markdown("---")
        st.success("💡 **Next Step:** Download the labeled CSV file below, then switch to **ANALYTICS** in the sidebar to explore the results!")
        
        st.download_button(
            label="📥 Download Labeled CSV (4-Aspect Standard)",
            data=csv_export,
            file_name="yt_comments_xlmroberta_labeled.csv",
            mime="text/csv"
        )
