import ast
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ==========================================
# Page Config & Bilingual Dictionary
# ==========================================
st.set_page_config(
    page_title="AI Career Navigator",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

SOC_GROUPS = {
    "11": "Management",
    "13": "Business & Financial",
    "15": "Computer & Math",
    "17": "Architecture & Engineering",
    "19": "Life/Physical/Social Science",
    "21": "Community & Social Service",
    "23": "Legal",
    "25": "Education & Library",
    "27": "Arts, Design & Media",
    "29": "Healthcare Practitioners",
    "31": "Healthcare Support",
    "33": "Protective Service",
    "35": "Food Preparation & Serving",
    "37": "Building & Grounds Maintenance",
    "39": "Personal Care & Service",
    "41": "Sales",
    "43": "Office & Admin Support",
    "45": "Farming, Fishing & Forestry",
    "47": "Construction & Extraction",
    "49": "Installation, Maintenance & Repair",
    "51": "Production",
    "53": "Transportation & Material Moving",
    "55": "Military",
}

TEXTS = {
    "en": {
        "dir": "ltr",
        "lang_label": "Language / اللغة",
        "title": "AI Career Navigator",
        "subtitle": "Data Quality, Exploratory Data Analysis (EDA), O*NET Occupations & Coursera Course Explorer",
        "data_dir_label": "Data Directory",
        "reload_btn": "Reload & Sync Files",
        "nav_label": "Navigation",
        "pages": [
            "Overview & File Health",
            "Data Quality & Cleaning",
            "Coursera EDA & Explorer",
            "Resumes & O*NET EDA",
            "Skill & Course Matcher",
        ],
        "modeling_note": (
            "**Modeling Note:** Resume categories are mapped to O*NET SOC major groups "
            "as weak supervision at the SOC major-group level rather than exact resume-to-occupation ground truth."
        ),
        "v2_updates": (
            "**v2 Highlights:** Fixed `titles` Counter overwrite (`TypeError`), unified Coursera schema "
            "(`course_name` / `course_title`, parsed `skills_list`), focused software EDA on "
            "`Workplace Example`, and added Colab-friendly path & array handling."
        ),
        "files_ready": "All 8 required project file stems are resolved.",
        "files_missing": "Missing required file stems:",
        "rows": "Rows",
        "cols": "Columns",
        "missing": "Missing Cells",
        "dups": "Duplicate Rows",
        "mem": "Memory (MB)",
        "missing_title": "Missing Values Across Datasets",
        "no_missing": "No missing values detected.",
        "scale_miss": "O*NET Missingness Share by Scale ID (IM vs LV)",
        "coursera_clean_title": "Coursera Cleaning & Numeric Summary",
        "rating_dist": "Course Rating Distribution",
        "diff_cert": "Difficulty & Certificate Breakdown",
        "search_course": "Search courses by title, organization, or skill",
        "min_rating": "Minimum Rating",
        "difficulty": "Difficulty Level",
        "all": "All",
        "soc_dist": "O*NET SOC Major Groups Distribution",
        "job_zones_title": "O*NET Job Zones Distribution",
        "top_software": "Top Workplace Software Examples",
        "resume_cats": "Top Resume Categories",
        "matcher_title": "Interactive Skill Gap & Course Recommender",
        "target_occ": "Select Target O*NET Occupation",
        "user_skills": "Enter your current skills or resume summary (comma or space separated)",
        "req_software": "Required Software / Workplace Examples",
        "matched_skills": "Matched Skills / Tools",
        "gap_skills": "Skill Gap to Bridge",
        "rec_courses": "Recommended Coursera Courses",
        "no_data_warn": "Please ensure the project dataset files exist in the selected data directory.",
    },
    "ar": {
        "dir": "rtl",
        "lang_label": "اللغة / Language",
        "title": "بوصلة المسار المهني بالذكاء الاصطناعي (AI Career Navigator)",
        "subtitle": "فحص جودة البيانات، التحليل الاستكشافي (EDA)، وظائف O*NET واستكشاف كورسات Coursera",
        "data_dir_label": "مسار مجلد البيانات",
        "reload_btn": "إعادة تحميل ومزامنة الملفات",
        "nav_label": "أقسام التطبيق",
        "pages": [
            "نظرة عامة وحالة الملفات",
            "جودة البيانات والتنظيف",
            "تحليل واستكشاف كورسات Coursera",
            "تحليل السير الذاتية وبيانات O*NET",
            "تحليل الفجوة المهارية وترشيح الكورسات",
        ],
        "modeling_note": (
            "**ملاحظة نمذجة:** يتم ربط فئات السير الذاتية بمجموعات O*NET SOC الرئيسية "
            "كإشراف ضعيف (Weak Supervision) على مستوى المجموعة الكبرى وليس تطابقًا دقيقًا موثقًا لكل وظيفة."
        ),
        "v2_updates": (
            "**أبرز تحديثات v2:** إصلاح مشكلة تداخل متغير `titles` مع `Counter`، توحيد أعمدة الكورسات "
            "وتحويل المهارات إلى قوائم فعلية، الاعتماد على `Workplace Example` في تحليل البرامج، ودعم مسارات Colab."
        ),
        "files_ready": "جميع ملفات المشروع الثمانية المطلوبة جاهزة.",
        "files_missing": "ملفات مطلوبة غير موجودة:",
        "rows": "عدد الصفوف",
        "cols": "عدد الأعمدة",
        "missing": "القيم المفقودة",
        "dups": "الصفوف المكررة",
        "mem": "الذاكرة (MB)",
        "missing_title": "تحليل القيم المفقودة عبر جميع الجداول",
        "no_missing": "لا توجد قيم مفقودة.",
        "scale_miss": "نسبة الغياب في بيانات O*NET حسب Scale ID (IM مقابل LV)",
        "coursera_clean_title": "تنظيف بيانات Coursera والملخص الإحصائي",
        "rating_dist": "توزيع تقييمات الكورسات",
        "diff_cert": "توزيع مستويات الصعوبة ونوع الشهادة",
        "search_course": "ابحث في الكورسات بالاسم أو الجهة أو المهارة",
        "min_rating": "الحد الأدنى للتقييم",
        "difficulty": "مستوى الصعوبة",
        "all": "الكل",
        "soc_dist": "توزيع الوظائف حسب مجموعات O*NET SOC الرئيسية",
        "job_zones_title": "توزيع مستويات مناطق العمل (Job Zones)",
        "top_software": "أكثر البرامج والأدوات استخدامًا (Workplace Example)",
        "resume_cats": "أكثر تخصصات السير الذاتية تكرارًا",
        "matcher_title": "تحليل الفجوة المهارية وترشيح الكورسات التفاعلي",
        "target_occ": "اختر الوظيفة المستهدفة من O*NET",
        "user_skills": "أدخل مهاراتك الحالية أو ملخص سيرتك الذاتية",
        "req_software": "البرامج والأدوات المطلوبة للوظيفة",
        "matched_skills": "المهارات والأدوات المتوفرة لديك",
        "gap_skills": "الفجوة المهارية المطلوب تطويرها",
        "rec_courses": "كورسات Coursera المرشحة لسد الفجوة",
        "no_data_warn": "يرجى التأكد من وجود ملفات المشروع في المسار المحدد.",
    },
}

REQUIRED_STEMS = [
    "train",
    "eval",
    "essential_skills",
    "software_skills",
    "knowledge",
    "occupation_data",
    "coursera_courses",
    "job_zones",
]

CANONICAL_NAMES = {stem: f"{stem}.csv" for stem in REQUIRED_STEMS}


# ==========================================
# Styling (RTL / LTR & Cards)
# ==========================================
def apply_direction_styles(direction: str):
    align = "right" if direction == "rtl" else "left"
    st.markdown(
        f"""
        <style>
            .main, .stMarkdown, .stText, p, h1, h2, h3, label {{
                direction: {direction};
                text-align: {align};
            }}
            .metric-card {{
                background: rgba(76, 114, 176, 0.08);
                border: 1px solid rgba(76, 114, 176, 0.22);
                border-radius: 12px;
                padding: 14px 16px;
                margin-bottom: 10px;
            }}
            .pill-match {{
                display: inline-block;
                background: #e6f4ea;
                color: #137333;
                border: 1px solid #ceead6;
                border-radius: 999px;
                padding: 3px 10px;
                margin: 3px;
                font-size: 0.85rem;
            }}
            .pill-gap {{
                display: inline-block;
                background: #fce8e6;
                color: #c5221f;
                border: 1px solid #fad2cf;
                border-radius: 999px;
                padding: 3px 10px;
                margin: 3px;
                font-size: 0.85rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# File Resolution & Data Loading Helpers
# ==========================================
def resolve_data_dir() -> Path:
    for candidate in [Path("/content"), Path(".")]:
        if candidate.exists() and any(candidate.iterdir()):
            return candidate
    return Path(".")


def find_file_by_stem(data_dir: Path, stem: str) -> Path | None:
    if not data_dir.exists():
        return None
    matches = [
        p for p in data_dir.iterdir()
        if p.is_file() and p.name.lower().split(".")[0] == stem.lower()
    ]
    if not matches:
        return None

    def priority(p: Path) -> int:
        name = p.name.lower()
        if name.endswith(".csv"):
            return 0
        if name.endswith(".txt"):
            return 1
        if name.endswith(".tsv"):
            return 2
        return 3

    return sorted(matches, key=priority)[0]


def sync_canonical_files(data_dir: Path) -> dict:
    status = {}
    for stem, canon in CANONICAL_NAMES.items():
        src = find_file_by_stem(data_dir, stem)
        if src is None:
            status[stem] = {"found": False, "source": None, "canonical": canon}
            continue
        dst = data_dir / canon
        try:
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
        except Exception:
            pass
        status[stem] = {"found": True, "source": src.name, "canonical": canon}
    return status


def parse_list_safe(val) -> list:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, np.ndarray):
        return [str(x).strip() for x in val.tolist() if str(x).strip()]
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
        return [item.strip() for item in s.split(",") if item.strip()]
    return []


def clean_coursera_df(df: pd.DataFrame) -> pd.DataFrame:
    c = df.copy()
    if "course_title" not in c.columns and "course_name" in c.columns:
        c["course_title"] = c["course_name"]
    if "course_name" not in c.columns and "course_title" in c.columns:
        c["course_name"] = c["course_title"]

    if "course_reviews_num" in c.columns:
        rev = c["course_reviews_num"].astype("string").str.strip().str.lower()
        is_k = rev.str.endswith("k", na=False)
        rev_num = pd.to_numeric(
            rev.str.replace(",", "", regex=False).str.replace("k", "", regex=False),
            errors="coerce",
        )
        c["course_reviews_num"] = rev_num.where(~is_k, rev_num * 1000)

    if "course_students_enrolled" in c.columns:
        c["course_students_enrolled"] = pd.to_numeric(
            c["course_students_enrolled"].astype("string").str.replace(",", "", regex=False),
            errors="coerce",
        )

    if "course_rating" in c.columns:
        c["course_rating"] = pd.to_numeric(c["course_rating"], errors="coerce")

    skill_col = "course_skills" if "course_skills" in c.columns else ("skills_list" if "skills_list" in c.columns else None)
    if skill_col:
        parsed_skills = c[skill_col].apply(parse_list_safe)
        c["course_skills"] = parsed_skills
        c["skills_list"] = parsed_skills
    else:
        c["course_skills"] = [[] for _ in range(len(c))]
        c["skills_list"] = c["course_skills"]

    if "course_summary" in c.columns:
        c["course_summary"] = c["course_summary"].apply(parse_list_safe)
    else:
        c["course_summary"] = [[] for _ in range(len(c))]

    c["skills_count"] = c["course_skills"].str.len()
    c["summary_count"] = c["course_summary"].str.len()
    c["has_skills"] = c["skills_count"] > 0
    c["has_summary"] = c["summary_count"] > 0
    return c


def map_soc_group(code_series: pd.Series) -> pd.Series:
    return code_series.astype(str).str[:2].map(SOC_GROUPS).fillna("Other")


@st.cache_data(show_spinner=False)
def load_project_data(data_dir_str: str) -> dict:
    data_dir = Path(data_dir_str)
    loaded = {}

    def read_csv_safe(path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        return pd.read_csv(path, encoding="utf-8", engine="python", on_bad_lines="skip")

    coursera_clean_path = data_dir / "coursera_clean.csv"
    coursera_raw = read_csv_safe(coursera_clean_path) or read_csv_safe(data_dir / "coursera_courses.csv")
    if coursera_raw is not None:
        loaded["Coursera"] = clean_coursera_df(coursera_raw)

    ess = read_csv_safe(data_dir / "essential_skills.csv")
    if ess is not None:
        loaded["Essential Skills"] = ess

    know_clean = read_csv_safe(data_dir / "knowledge_clean.csv")
    know_raw = read_csv_safe(data_dir / "knowledge.csv")
    if know_clean is not None:
        loaded["Knowledge"] = know_clean
    elif know_raw is not None:
        loaded["Knowledge"] = know_raw

    soft = read_csv_safe(data_dir / "software_skills.csv")
    if soft is not None:
        loaded["Software Skills"] = soft

    occ = read_csv_safe(data_dir / "occupation_data.csv")
    if occ is not None:
        loaded["Occupations"] = occ

    jz = read_csv_safe(data_dir / "job_zones.csv")
    if jz is not None:
        loaded["Job Zones"] = jz

    tr = read_csv_safe(data_dir / "train.csv")
    if tr is not None:
        loaded["Resumes Train"] = tr

    ev = read_csv_safe(data_dir / "eval.csv")
    if ev is not None:
        loaded["Resumes Eval"] = ev

    return loaded


def build_quality_report(datasets: dict) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        tmp = df.copy()
        for col in tmp.columns:
            if tmp[col].map(lambda v: isinstance(v, (list, np.ndarray))).any():
                tmp[col] = tmp[col].astype(str)
        rows.append(
            {
                "Dataset": name,
                "Rows": int(len(df)),
                "Columns": int(df.shape[1]),
                "Missing Values": int(df.isnull().sum().sum()),
                "Duplicate Rows": int(tmp.duplicated().sum()),
                "Memory (MB)": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
            }
        )
    return pd.DataFrame(rows)


def build_missing_report(datasets: dict) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        miss = df.isnull().sum()
        for col, cnt in miss[miss > 0].items():
            rows.append(
                {
                    "Dataset": name,
                    "Column": col,
                    "Missing": int(cnt),
                    "Pct (%)": round(float(cnt) / len(df) * 100, 2),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Dataset", "Column", "Missing", "Pct (%)"])
    return pd.DataFrame(rows).sort_values(["Dataset", "Pct (%)"], ascending=[True, False]).reset_index(drop=True)


# ==========================================
# Sidebar Controls
# ==========================================
if "lang" not in st.session_state:
    st.session_state.lang = "ar"

default_dir = str(resolve_data_dir())
if "data_dir" not in st.session_state:
    st.session_state.data_dir = default_dir

lang_choice = st.sidebar.radio(
    "Language / اللغة",
    options=["ar", "en"],
    format_func=lambda x: "العربية" if x == "ar" else "English",
    index=0 if st.session_state.lang == "ar" else 1,
)
st.session_state.lang = lang_choice
t = TEXTS[st.session_state.lang]
apply_direction_styles(t["dir"])

st.sidebar.markdown("---")
data_dir_input = st.sidebar.text_input(t["data_dir_label"], value=st.session_state.data_dir)
st.session_state.data_dir = data_dir_input.strip() or "."

if st.sidebar.button(t["reload_btn"], width="stretch"):
    st.cache_data.clear()
    sync_canonical_files(Path(st.session_state.data_dir))
    st.rerun()

file_status = sync_canonical_files(Path(st.session_state.data_dir))
datasets = load_project_data(st.session_state.data_dir)

page = st.sidebar.radio(t["nav_label"], t["pages"])

# ==========================================
# Header
# ==========================================
st.title(f"🧭 {t['title']}")
st.caption(t["subtitle"])
st.info(t["modeling_note"])
with st.expander("v2 Release Notes / تحديثات النسخة الثانية"):
    st.markdown(t["v2_updates"])

# ==========================================
# Page 1: Overview & File Health
# ==========================================
if page == t["pages"][0]:
    missing_stems = [k for k, v in file_status.items() if not v["found"]]
    if not missing_stems:
        st.success(t["files_ready"])
    else:
        st.warning(f"{t['files_missing']} {', '.join(missing_stems)}")

    status_df = pd.DataFrame(
        [
            {
                "File Stem": stem,
                "Found": "✅" if info["found"] else "❌",
                "Source File": info["source"] or "-",
                "Canonical Name": info["canonical"],
            }
            for stem, info in file_status.items()
        ]
    )
    st.dataframe(status_df, width="stretch", hide_index=True)

    if datasets:
        st.subheader("Dataset Summary")
        q_df = build_quality_report(datasets)
        st.dataframe(q_df, width="stretch", hide_index=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Loaded Datasets", len(datasets))
        c2.metric("Total Rows", f"{int(q_df['Rows'].sum()):,}")
        c3.metric("Total Missing Cells", f"{int(q_df['Missing Values'].sum()):,}")
        c4.metric("Total Memory (MB)", f"{float(q_df['Memory (MB)'].sum()):.2f}")
    else:
        st.warning(t["no_data_warn"])

# ==========================================
# Page 2: Data Quality & Cleaning
# ==========================================
elif page == t["pages"][1]:
    if not datasets:
        st.warning(t["no_data_warn"])
    else:
        st.subheader(t["missing_title"])
        miss_df = build_missing_report(datasets)
        if len(miss_df) > 0:
            st.dataframe(miss_df, width="stretch", hide_index=True)
        else:
            st.info(t["no_missing"])

        st.subheader(t["scale_miss"])
        stat_cols = [
            "N",
            "Standard Error",
            "Lower CI Bound",
            "Upper CI Bound",
            "Recommend Suppress",
            "Not Relevant",
        ]
        for key in ["Knowledge", "Essential Skills"]:
            if key in datasets and "Scale ID" in datasets[key].columns:
                df_k = datasets[key]
                cols_present = [c for c in stat_cols if c in df_k.columns]
                if cols_present:
                    st.markdown(f"**{key}**")
                    scale_miss = df_k[cols_present].isna().groupby(df_k["Scale ID"]).mean().round(3)
                    st.dataframe(scale_miss, width="stretch")

        if "Coursera" in datasets:
            st.subheader(t["coursera_clean_title"])
            c_df = datasets["Coursera"]
            num_cols = [
                col
                for col in ["course_rating", "course_reviews_num", "course_students_enrolled"]
                if col in c_df.columns
            ]
            if num_cols:
                st.dataframe(c_df[num_cols].describe().round(2), width="stretch")
            m1, m2 = st.columns(2)
            m1.metric("Courses with Skills", f"{int(c_df['has_skills'].sum())} / {len(c_df)}")
            m2.metric("Courses with Summary", f"{int(c_df['has_summary'].sum())} / {len(c_df)}")

# ==========================================
# Page 3: Coursera EDA & Explorer
# ==========================================
elif page == t["pages"][2]:
    if "Coursera" not in datasets:
        st.warning(t["no_data_warn"])
    else:
        c_df = datasets["Coursera"]

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader(t["rating_dist"])
            ratings = c_df["course_rating"].dropna()
            if len(ratings) > 0:
                fig, ax = plt.subplots(figsize=(6.5, 3.6))
                sns.histplot(ratings, bins=20, kde=True, ax=ax, color="#4C72B0")
                ax.set_xlabel("course_rating")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with col_r:
            st.subheader(t["diff_cert"])
            if "course_difficulty" in c_df.columns:
                diff_counts = c_df["course_difficulty"].value_counts()
                fig, ax = plt.subplots(figsize=(6.5, 3.6))
                sns.barplot(x=diff_counts.values, y=diff_counts.index, ax=ax, color="#55A868")
                ax.set_xlabel("Courses")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        st.markdown("---")
        f1, f2, f3 = st.columns([2, 1, 1])
        query = f1.text_input(t["search_course"], value="")
        min_rat = f2.slider(t["min_rating"], min_value=0.0, max_value=5.0, value=4.0, step=0.1)
        diff_opts = [t["all"]] + sorted(c_df["course_difficulty"].dropna().unique().tolist())
        sel_diff = f3.selectbox(t["difficulty"], options=diff_opts)

        filtered = c_df.copy()
        if "course_rating" in filtered.columns:
            filtered = filtered[filtered["course_rating"].fillna(0) >= min_rat]
        if sel_diff != t["all"] and "course_difficulty" in filtered.columns:
            filtered = filtered[filtered["course_difficulty"] == sel_diff]
        if query.strip():
            q = query.strip().lower()
            mask = (
                filtered["course_title"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["course_organization"].astype(str).str.lower().str.contains(q, na=False)
                | filtered["course_skills"].apply(lambda lst: any(q in s.lower() for s in lst))
            )
            filtered = filtered[mask]

        display_cols = [
            c
            for c in [
                "course_title",
                "course_organization",
                "course_difficulty",
                "course_rating",
                "course_reviews_num",
                "course_students_enrolled",
                "skills_count",
                "course_url",
            ]
            if c in filtered.columns
        ]
        st.dataframe(filtered[display_cols].head(100), width="stretch", hide_index=True)

# ==========================================
# Page 4: Resumes & O*NET EDA
# ==========================================
elif page == t["pages"][3]:
    if not datasets:
        st.warning(t["no_data_warn"])
    else:
        r1, r2 = st.columns(2)

        with r1:
            if "Occupations" in datasets and "O*NET-SOC Code" in datasets["Occupations"].columns:
                st.subheader(t["soc_dist"])
                soc_series = map_soc_group(datasets["Occupations"]["O*NET-SOC Code"]).value_counts().head(12)
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                sns.barplot(x=soc_series.values, y=soc_series.index, ax=ax, color="#4C72B0")
                ax.set_xlabel("Occupations")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with r2:
            if "Job Zones" in datasets and "Job Zone" in datasets["Job Zones"].columns:
                st.subheader(t["job_zones_title"])
                jz_counts = datasets["Job Zones"]["Job Zone"].value_counts().sort_index()
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                sns.barplot(x=jz_counts.index.astype(str), y=jz_counts.values, ax=ax, color="#DD8452")
                ax.set_xlabel("Job Zone")
                ax.set_ylabel("Occupations")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        s1, s2 = st.columns(2)
        with s1:
            if "Software Skills" in datasets and "Workplace Example" in datasets["Software Skills"].columns:
                st.subheader(t["top_software"])
                top_sw = datasets["Software Skills"]["Workplace Example"].value_counts().head(12)
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                sns.barplot(x=top_sw.values, y=top_sw.index, ax=ax, color="#8172B2")
                ax.set_xlabel("Mentions")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with s2:
            if "Resumes Train" in datasets and "category" in datasets["Resumes Train"].columns:
                st.subheader(t["resume_cats"])
                top_cat = datasets["Resumes Train"]["category"].value_counts().head(12)
                fig, ax = plt.subplots(figsize=(6.5, 4.2))
                sns.barplot(x=top_cat.values, y=top_cat.index, ax=ax, color="#55A868")
                ax.set_xlabel("Resumes")
                st.pyplot(fig, width="stretch")
                plt.close(fig)

# ==========================================
# Page 5: Skill & Course Matcher
# ==========================================
elif page == t["pages"][4]:
    st.subheader(t["matcher_title"])
    if "Occupations" not in datasets or "Coursera" not in datasets:
        st.warning(t["no_data_warn"])
    else:
        occ_df = datasets["Occupations"]
        c_df = datasets["Coursera"]
        soft_df = datasets.get("Software Skills")

        titles = sorted(occ_df["Title"].dropna().unique().tolist())
        selected_title = st.selectbox(t["target_occ"], options=titles)

        occ_row = occ_df[occ_df["Title"] == selected_title].iloc[0]
        soc_code = str(occ_row.get("O*NET-SOC Code", ""))
        description = str(occ_row.get("Description", ""))

        st.markdown(f"**SOC Code:** `{soc_code}`")
        if description:
            st.write(description)

        req_tools = []
        if soft_df is not None and "Workplace Example" in soft_df.columns:
            mask_occ = soft_df["Title"] == selected_title
            req_tools = sorted(soft_df.loc[mask_occ, "Workplace Example"].dropna().unique().tolist())

        user_input = st.text_area(
            t["user_skills"],
            value="Python, SQL, Excel, Data Analysis, Project Management",
            height=90,
        )

        user_tokens = {
            tok.strip().lower()
            for tok in user_input.replace("\n", ",").split(",")
            if tok.strip()
        }

        matched = [tool for tool in req_tools if any(tok in tool.lower() or tool.lower() in tok for tok in user_tokens)]
        gap = [tool for tool in req_tools if tool not in matched][:20]

        g1, g2 = st.columns(2)
        with g1:
            st.markdown(f"#### {t['matched_skills']} ({len(matched)})")
            if matched:
                pills = "".join(f"<span class='pill-match'>{m}</span>" for m in matched)
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.caption("-")

        with g2:
            st.markdown(f"#### {t['gap_skills']} ({len(gap)})")
            if gap:
                pills = "".join(f"<span class='pill-gap'>{g}</span>" for g in gap)
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.caption("-")

        st.markdown("---")
        st.subheader(t["rec_courses"])

        # Rank courses by keyword overlap with target occupation + skill gap + rating
        target_keywords = {
            w.lower()
            for w in (selected_title + " " + " ".join(gap[:8]) + " " + " ".join(user_tokens)).split()
            if len(w) > 2
        }

        def score_course(row) -> float:
            title_txt = str(row.get("course_title", "")).lower()
            skills_txt = " ".join(row.get("course_skills", [])).lower()
            desc_txt = str(row.get("course_description", "")).lower()
            combined = f"{title_txt} {skills_txt} {desc_txt}"
            overlap = sum(1 for kw in target_keywords if kw in combined)
            rating = float(row.get("course_rating", 0.0) or 0.0)
            return overlap * 2.0 + rating * 0.25

        scored = c_df.copy()
        scored["match_score"] = scored.apply(score_course, axis=1)
        top_courses = scored.sort_values(
            ["match_score", "course_rating"], ascending=[False, False]
        ).head(8)

        rec_cols = [
            col
            for col in [
                "course_title",
                "course_organization",
                "course_difficulty",
                "course_rating",
                "match_score",
                "course_url",
            ]
            if col in top_courses.columns
        ]
        st.dataframe(top_courses[rec_cols], width="stretch", hide_index=True)
