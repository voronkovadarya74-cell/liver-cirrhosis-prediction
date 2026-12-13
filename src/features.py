import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

DAYS_IN_YEAR = 365
BILI_MG_TO_UMOL = 17.1
ALB_GDL_TO_GL = 10.0
MAYO_HIGH_RISK_THRESHOLD = 7.8
ALBI_BINS = [-np.inf, -2.60, -1.39, np.inf]
ALBI_LABELS = [1,2,3]
EDEMA_WEIGHT_MAP = {'N': 0.0, 'S': 0.5, 'Y': 1.0}

SELECTED_FEAT_PARAMS = {
    "use_liver_failure": False,
    "use_mayo_cont": True,
    "use_mayo_flag": False,
    "use_albi_cont": True,
    "use_albi_grade": False,
    "use_complications": True,
    "use_ratios": False,
    "drop_drug": False,
    "drop_n_days": True,
}

def create_medical_features(
    df: pd.DataFrame,
    use_liver_failure: bool = True,
    use_mayo_cont: bool = True,
    use_mayo_flag: bool = False,
    use_albi_cont: bool = True,
    use_albi_grade: bool = False,
    use_complications: bool = True,
    use_ratios: bool = True,
    drop_drug: bool = False,
    drop_n_days: bool = False,
) -> pd.DataFrame:
    """Генерирует клинические шкалы и биохимические признаки внутри пайплайна."""
    df_out = df.copy()
    edema_num = df_out['Edema'].map(EDEMA_WEIGHT_MAP).astype(float)

    #  Mayo PBC Score
    if use_mayo_cont or use_mayo_flag:
        age_years = (df_out['Age'] / DAYS_IN_YEAR).astype(int)
        mayo_val = (
            0.039 * age_years
            + 0.871 * np.log(df_out['Bilirubin'])
            + 0.859 * edema_num
            - 2.53 * np.log(df_out['Albumin'])
            + 2.38 * np.log(df_out['Prothrombin'])
        )
        if use_mayo_cont:
            df_out['Mayo_score_cont'] = mayo_val
        if use_mayo_flag:
            df_out['Mayo_high_risk_flg'] = (
                mayo_val >= MAYO_HIGH_RISK_THRESHOLD
            ).astype(int)

    # ALBI
    if use_albi_cont or use_albi_grade:
        bili_umol_l = df_out['Bilirubin'] * BILI_MG_TO_UMOL
        albumin_g_l = df_out['Albumin'] * ALB_GDL_TO_GL
        albi_val = np.log10(bili_umol_l) * 0.66 - 0.085 * albumin_g_l

        if use_albi_cont:
            df_out['Albi_score_cont'] = albi_val
        if use_albi_grade:
            df_out['Albi_grade'] = pd.cut(
                albi_val, bins=ALBI_BINS, labels=ALBI_LABELS
            ).astype(int)

    # Суммарный индекс клинических осложнений
    if use_complications:
        df_out['Complications_index'] = (
            (df_out['Ascites'] == 'Y').astype(int)
            + (df_out['Hepatomegaly'] == 'Y').astype(int)
            + (df_out['Spiders'] == 'Y').astype(int)
            + edema_num
        )

    # Биохимические отношения
    if use_ratios:
        df_out['APRI_ratio'] = df_out['SGOT'] / df_out['Platelets']
        df_out['Bili_Alb_ratio'] = df_out['Bilirubin'] / df_out['Albumin']
        df_out['Stage_x_LogBili'] = df_out['Stage'].astype(float) * np.log1p(
            df_out['Bilirubin']
        )

    # удаление Drug
    if drop_drug and 'Drug' in df_out.columns:
        df_out = df_out.drop(columns=['Drug'])

    # удаление N_Days
    if drop_n_days and 'N_Days' in df_out.columns:
        df_out = df_out.drop(columns=['N_Days'])

    return df_out


def _cast_cat_cols(values: pd.DataFrame) -> pd.DataFrame:
    """Приводит категориальные столбцы к строкам (безопасно для multiprocessing/pickle)."""
    return values.astype(str).fillna("__MISSING__")


def make_catboost_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    """Препроцессор для CatBoost из Раздела 16 ноутбука."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["category", "object"]).columns.tolist()

    ct = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", FunctionTransformer(_cast_cat_cols, feature_names_out="one-to-one"), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct
