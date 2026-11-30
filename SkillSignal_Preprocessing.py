import pandas as pd
import numpy as np
import re
from pathlib import Path

# 1. FILE PATHS

INPUT_FILE = Path("postings.csv")
OUTPUT_FOLDER = Path("SkillSignal_Output")

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "postings.csv not found. "
        "Place it in the same folder as this script."
    )

# 2. LOAD DATASET

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original Dataset Shape:", df.shape)

required_columns = [
    "job_id",
    "title",
    "description",
    "company_name",
    "location",
    "formatted_work_type",
    "formatted_experience_level",
    "remote_allowed",
    "listed_time",
    "min_salary",
    "max_salary",
    "med_salary",
    "normalized_salary",
    "pay_period",
    "currency"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# 3. REMOVE DUPLICATE JOB IDs

df = df.drop_duplicates(
    subset=["job_id"]
).copy()

print("Records After Removing Duplicates:", len(df))

# 4. FILTER TECHNOLOGY JOBS

tech_roles = [
    "data scientist", "data analyst", "data engineer",
    "data architect", "data science",
    "machine learning", "ml engineer",
    "artificial intelligence", "ai engineer",
    "software engineer", "software developer",
    "python developer", "java developer",
    "web developer", "full stack", "fullstack",
    "front end", "frontend", "back end", "backend",
    "cloud engineer", "cloud architect",
    "devops", "site reliability",
    "cybersecurity", "cyber security",
    "security engineer", "security analyst",
    "business intelligence", "bi developer",
    "database administrator", "database engineer",
    "sql developer", "systems engineer",
    "network engineer", "mobile developer",
    "android developer", "ios developer",
    "qa engineer", "test automation",
    "analytics engineer", "etl developer"
]

pattern = "|".join(
    re.escape(role) for role in tech_roles
)

df = df[
    df["title"].fillna("").str.contains(
        pattern,
        case=False,
        regex=True,
        na=False
    )
].copy()

print("Technology Job Records:", len(df))

# 5. CLEAN TEXT COLUMNS

text_columns = [
    "company_name",
    "title",
    "location",
    "formatted_work_type",
    "formatted_experience_level"
]

for col in text_columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .fillna("Not Specified")
    )

# 6. STANDARDIZE EXPERIENCE LEVEL

df["experience_level"] = (
    df["formatted_experience_level"]
    .replace({
        "Entry level": "Entry Level",
        "Associate": "Associate",
        "Mid-Senior level": "Mid-Senior Level",
        "Director": "Director",
        "Executive": "Executive",
        "Internship": "Internship"
    })
)

# 7. EMPLOYMENT TYPE

df["employment_type"] = df[
    "formatted_work_type"
]

# 8. SALARY PREPARATION

salary_columns = [
    "min_salary",
    "max_salary",
    "med_salary",
    "normalized_salary"
]

for col in salary_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df["currency"] = (
    df["currency"]
    .astype("string")
    .str.upper()
    .str.strip()
)

df["pay_period"] = (
    df["pay_period"]
    .astype("string")
    .str.upper()
    .str.strip()
)

# Retain original normalized salary values
# only for positive USD records.
#
# This field is not independently verified
# as reliable annual compensation.

df["salary_usd_annual"] = (
    df["normalized_salary"].where(
        (df["normalized_salary"] > 0) &
        (df["currency"] == "USD")
    )
)

# 9. REMOTE WORK STATUS

df["remote_allowed"] = pd.to_numeric(
    df["remote_allowed"],
    errors="coerce"
)

df["remote_status"] = (
    df["remote_allowed"]
    .map({
        1.0: "Remote Allowed",
        0.0: "Remote Not Allowed"
    })
    .fillna("Not Specified")
)

# Not Specified does not mean On-site.
# Hybrid is not independently identified.

# 10. CONVERT POSTING DATE

df["posting_date"] = pd.to_datetime(
    df["listed_time"],
    unit="ms",
    errors="coerce",
    utc=True
).dt.strftime("%Y-%m-%d")

# 11. EXTRACT TECHNICAL SKILLS

# Original skill patterns are retained to
# preserve compatibility with existing results.

skill_patterns = {
    "Python": r"\bpython\b",
    "SQL": r"\bsql\b",
    "Java": r"\bjava\b",
    "JavaScript": r"\bjavascript\b",
    "R": r"\bR programming\b|\bR language\b",
    "C++": r"(?<!\w)c\+\+(?!\w)",
    "C#": r"(?<!\w)c#(?!\w)",
    "Machine Learning": r"\bmachine learning\b",
    "Deep Learning": r"\bdeep learning\b",
    "TensorFlow": r"\btensorflow\b",
    "PyTorch": r"\bpytorch\b",
    "Pandas": r"\bpandas\b",
    "NumPy": r"\bnumpy\b",
    "Scikit-learn": r"\bscikit.learn\b",
    "Tableau": r"\btableau\b",
    "Power BI": r"\bpower\s?bi\b",
    "Excel": r"\bexcel\b",
    "AWS": r"\baws\b|\bamazon web services\b",
    "Azure": r"\bazure\b",
    "Google Cloud": r"\bgcp\b|\bgoogle cloud\b",
    "Docker": r"\bdocker\b",
    "Kubernetes": r"\bkubernetes\b",
    "Spark": r"\bapache spark\b|\bpyspark\b",
    "Hadoop": r"\bhadoop\b",
    "Git": r"\bgit\b",
    "Linux": r"\blinux\b",
    "React": r"\breact(?:\.js|js)?\b",
    "Node.js": r"\bnode(?:\.js|js)\b",
    "MongoDB": r"\bmongodb\b",
    "PostgreSQL": r"\bpostgresql\b",
    "MySQL": r"\bmysql\b",
    "NLP": r"\bnlp\b|\bnatural language processing\b",
    "Generative AI": r"\bgenerative ai\b|\bgenai\b",
    "LLM": r"\bllms?\b|\blarge language models?\b"
}

descriptions = df["description"].fillna("")

skills_data = []

for skill, skill_pattern in skill_patterns.items():

    matches = descriptions.str.contains(
        skill_pattern,
        case=False,
        regex=True,
        na=False
    )

    column_name = (
        "skill_" +
        re.sub(
            r"[^a-z0-9]+",
            "_",
            skill.lower()
        ).strip("_")
    )

    df[column_name] = matches.astype(int)

    matched_ids = df.loc[
        matches, "job_id"
    ]

    skills_data.extend(
        {
            "job_id": job_id,
            "skill": skill
        }
        for job_id in matched_ids
    )

skills_df = pd.DataFrame(
    skills_data,
    columns=["job_id", "skill"]
)

# Each row represents one detected skill
# mention associated with a job posting.

# 12. PREPARE SALARY DATASETS

# Original salary subset
salary_df = df[
    df["salary_usd_annual"].notna()
].copy()

# Comparable yearly USD salary subset
yearly_salary_df = df[
    (df["pay_period"] == "YEARLY") &
    (df["currency"] == "USD") &
    (df["salary_usd_annual"].notna()) &
    (df["salary_usd_annual"] > 0)
].copy()

# Simplified salary dataset for Tableau.
# Excludes long job descriptions to prevent
# multiline CSV parsing problems.

tableau_salary_columns = [
    "job_id",
    "title",
    "company_name",
    "location",
    "experience_level",
    "employment_type",
    "remote_status",
    "pay_period",
    "currency",
    "salary_usd_annual"
]

salary_tableau_df = yearly_salary_df[
    tableau_salary_columns
].copy()

# 13. DATA QUALITY REPORT

report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": df.isna().sum().values,
    "Missing_Percent": (
        df.isna().mean().values * 100
    ).round(2)
})

# 14. EXPORT CSV FILES

df.to_csv(
    OUTPUT_FOLDER / "SkillSignal_Cleaned.csv",
    index=False
)

salary_df.to_csv(
    OUTPUT_FOLDER / "SkillSignal_Salary.csv",
    index=False
)

skills_df.to_csv(
    OUTPUT_FOLDER / "SkillSignal_JobSkills.csv",
    index=False
)

report.to_csv(
    OUTPUT_FOLDER / "SkillSignal_DataQuality.csv",
    index=False
)

salary_tableau_df.to_csv(
    OUTPUT_FOLDER / "SkillSignal_Salary_Tableau.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAll CSV files exported successfully!")

# 15. FINAL DATASET SUMMARY

print("\n========== FINAL SUMMARY ==========")

print("Total Technology Jobs:", len(df))

print(
    "Jobs With Valid Salary:",
    len(salary_df)
)

print(
    "Yearly USD Salary Records:",
    len(yearly_salary_df)
)

print(
    "Jobs With Extracted Skills:",
    skills_df["job_id"].nunique()
)

print(
    "Total Skill Mentions:",
    len(skills_df)
)

print(
    "Unique Job Roles:",
    df["title"].nunique()
)

print(
    "Unique Companies:",
    df["company_name"].nunique()
)

print("\nExperience Distribution:")
print(df["experience_level"].value_counts())

print("\nRemote Distribution:")
print(df["remote_status"].value_counts())

print("\nTop 15 Skills:")
print(
    skills_df["skill"]
    .value_counts()
    .head(15)
)

print("\nSalary Statistics:")
print(
    df["salary_usd_annual"].describe()
)

print("\nTop 20 Job Titles:")
print(
    df["title"]
    .value_counts()
    .head(20)
)

print("\nSalary Pay Periods:")
print(
    df["pay_period"]
    .value_counts(dropna=False)
)

print("\nSalary Currencies:")
print(
    df["currency"]
    .value_counts(dropna=False)
)

print("\nOutput Folder:")
print(OUTPUT_FOLDER.resolve())

print("\nPreprocessing Completed!")
