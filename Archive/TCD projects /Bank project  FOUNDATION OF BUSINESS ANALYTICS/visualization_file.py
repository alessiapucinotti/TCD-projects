# bank_marketing_visuals.py
# -----------------------------------------------------------
# Requisiti: pandas, matplotlib, seaborn, scikit-learn >=1.3
# pip install pandas matplotlib seaborn scikit-learn
# -----------------------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, classification_report,
    precision_score, recall_score, f1_score, roc_curve, roc_auc_score
)
from scipy.stats import chi2

sns.set_theme(style="whitegrid")          # stile
sns.set_palette(["#d62728"])              # palette mono-colore (rosso matplotlib)
RED = "#d62728"  # stile unico per tutte le figure

#data loading
add_df  = pd.read_csv("bank-additional-clean.csv")
full_df = pd.read_csv("bank-full-clean.csv")    # non usato nelle figure ma disponibile

# user-friendly: converte 0/1 in "no/yes" solo per i grafici
add_df["subscribed"] = add_df["y"].map({0:"no", 1:"yes"})

# -----------------------------------------------------------
# 2. Q1 – Segmenti con il tasso di conversione più alto
# -----------------------------------------------------------
#   a) per fascia d’età
add_df["age_group"] = pd.cut(
    add_df["age"],
    bins=[17,25,35,45,55,65,100],
    labels=["18-25","26-35","36-45","46-55","56-65","66+"]
)

fig, axes = plt.subplots(1, 3, figsize=(18,5))
# Età
age_conv = add_df.groupby("age_group")["y"].mean()*100
age_conv.plot(kind="bar", ax=axes[0])
axes[0].set_title("Conversion rate by age group")
axes[0].set_ylabel("% subscribed")

# Job
job_conv = add_df.groupby("job")["y"].mean().sort_values(ascending=False)*100
sns.barplot(y=job_conv.index, x=job_conv.values, ax=axes[1])
axes[1].set_title("Conversion rate by job")
axes[1].set_xlabel("% subscribed")


# Education
edu_conv = add_df.groupby("education")["y"].mean().sort_values(ascending=False)*100
sns.barplot(y=edu_conv.index, x=edu_conv.values, ax=axes[2])
axes[2].set_title("Conversion rate by education")
axes[2].set_xlabel("% subscribed")

plt.tight_layout(); plt.show()

# -----------------------------------------------------------
# 3. Q2 – Impatto del canale di contatto
# -----------------------------------------------------------
plt.figure(figsize=(6,4))
sns.barplot(data=add_df, x="contact", y="y", estimator=lambda x: 100*np.mean(x))
plt.title("Conversion rate by contact channel")
plt.ylabel("% subscribed"); plt.xlabel("Contact channel")
plt.show()

# 4. Q3 – Tentativi ripetuti e durata della chiamata
fig, axes = plt.subplots(1, 2, figsize=(12,5))
# Numero di tentativi (variabile 'campaign')
sns.lineplot(
    data=add_df.groupby("campaign")["y"].mean().reset_index(),
    x="campaign", y="y", marker="o", ax=axes[0]
)
axes[0].set_xlabel("Contacts in current campaign")
axes[0].set_ylabel("Conversion rate")
axes[0].set_title("Effect of repeated contact attempts")

# Durata della chiamata
sns.boxplot(data=add_df, x="subscribed", y="duration", ax=axes[1])
axes[1].set_yscale("log")   # durata è molto asimmetrica
axes[1].set_xlabel("Subscribed?")
axes[1].set_ylabel("Call duration (s, log scale)")
axes[1].set_title("Call duration vs outcome")
plt.tight_layout(); plt.show()

# 5. Q4 – Già contattati vs nuovi

add_df["prev_contact"] = np.where(add_df["pdays"]==999, "new", "previously contacted")
plt.figure(figsize=(6,4))
sns.barplot(data=add_df, x="prev_contact", y="y", estimator=lambda x: 100*np.mean(x))
plt.title("Conversion rate: new vs previously contacted clients")
plt.ylabel("% subscribed"); plt.xlabel("")
plt.show()

# 6. Q5 – Fattori di campagna ottimizzabili (campagne & mesi)
fig, axes = plt.subplots(1,2, figsize=(12,5))
# Mese
month_order = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
sns.barplot(
    data=add_df, x="month", y="y",
    order=month_order,
    estimator=lambda x: 100*np.mean(x), ax=axes[0]
)
axes[0].set_title("Conversion rate by month"); axes[0].set_ylabel("% subscribed")

# Giorno della settimana
sns.barplot(
    data=add_df, x="day_of_week", y="y",
    estimator=lambda x: 100*np.mean(x), ax=axes[1]
)
axes[1].set_title("Conversion rate by day of week"); axes[1].set_ylabel("% subscribed")
plt.tight_layout(); plt.show()

# 7. Q6 – Come vari attributi influenzano la durata
plt.figure(figsize=(10,6))
sns.violinplot(data=add_df, x="education", y="duration", hue="contact", split=True, cut=0)
plt.yscale("log")
plt.title("Call duration by education & contact channel")
plt.ylabel("Duration (s, log scale)"); plt.xlabel("Education level")
plt.legend(title="Contact")
plt.tight_layout(); plt.show()


# 8. Q7 – Feature importance (quali variabili portano a subscription)

# Selezione colonne
target      = "y"
num_cols    = ["age", "duration", "campaign", "pdays", "previous"]
cat_cols    = ["job","marital","education","default","housing","loan","contact",
               "month","poutcome"]

X = full_df[num_cols + cat_cols]
y = full_df[target]

preproc = ColumnTransformer(
    transformers=[
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)

rf = RandomForestClassifier(
    n_estimators=400,
    random_state=42,
    class_weight="balanced"
)

pipe = Pipeline(steps=[("prep", preproc), ("model", rf)])
pipe.fit(X, y)

# Ricaviamo le 20 feature più importanti
feature_names = np.concatenate([
    num_cols,
    pipe.named_steps["prep"].named_transformers_["cat"]  # OneHotEncoder
        .get_feature_names_out(cat_cols)
])
importances = pipe.named_steps["model"].feature_importances_
imp_series  = pd.Series(importances, index=feature_names).sort_values(ascending=False)[:20]
# -------------------------------------------
# LOGIT — fattori che influenzano la subscription

# ------------------- LOGIT -------------------
logit_vars = ["age", "balance", "duration",
              "job", "marital", "education",
              "housing", "loan", "poutcome"]

logit_df = full_df[logit_vars + ["y"]].copy()
logit_df = pd.get_dummies(logit_df, drop_first=True, dtype=float)

X_log = sm.add_constant(logit_df.drop(columns=["y"])).astype(float)
y_log = logit_df["y"].astype(float)

logit_model = sm.Logit(y_log, X_log).fit(disp=False)
odds_ratios = np.exp(logit_model.params).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
sns.barplot(x=odds_ratios.head(15).values,
            y=odds_ratios.head(15).index,
            color=RED)
plt.title("Q1 – Odds ratios (Logit): subscription ↑")
plt.xlabel("Odds ratio"); plt.ylabel("")
plt.tight_layout(); plt.show()

# ------------------- OLS -------------------
lin_vars = ["age", "education", "housing", "loan"]

lin_df = full_df[lin_vars + ["balance"]].copy()
lin_df = pd.get_dummies(lin_df, drop_first=True, dtype=float)

y_lin = lin_df["balance"].astype(float)
X_lin = sm.add_constant(lin_df.drop(columns=["balance"]).astype(float))

ols_model = sm.OLS(y_lin, X_lin).fit()
betas = ols_model.params.sort_values(key=np.abs, ascending=False)

plt.figure(figsize=(8, 6))
sns.barplot(x=betas.head(15).values,
            y=betas.head(15).index,
            color=RED)
plt.title("Q2 – Coefficienti β (OLS): infl. su saldo medio")
plt.xlabel("β estimate"); plt.ylabel("")
plt.tight_layout(); 
plt.show()
# -----------------------------------------------------------
# 1.  PROBABILITÀ, PREDIZIONI, RESUMÉ STATISTICO
# -----------------------------------------------------------
pred_prob = logit_model.predict(X_log)
y_pred    = (pred_prob >= 0.50).astype(int)        # cut-off 0.50

print(logit_model.summary())                       # riepilogo Statsmodels
print(f"\nAIC: {logit_model.aic:.2f}")
print(f"Chi-square (Omnibus): {logit_model.llr:.4f}  –  p = {logit_model.llr_pvalue:.4f}")
print(f"Log-lik (model): {logit_model.llf:.4f}")
print(f"Log-lik (null) : {logit_model.llnull:.4f}")
print(f"McFadden R²: {1 - logit_model.llf/logit_model.llnull:.4f}")

# -----------------------------------------------------------
# 2.  PLOT: OSSERVATI vs FITTED (usa la prima variabile a scelta)
# -----------------------------------------------------------
plt.figure(figsize=(8,5))
plt.scatter(X_log["age"], y_log,  alpha=.5, color="steelblue", label="Observed")
plt.scatter(X_log["age"], pred_prob, color="red", label="Fitted prob")
plt.xlabel("Age"); plt.ylabel("Probability")
plt.title("Logistic fit – observed vs fitted")
plt.legend(); plt.tight_layout(); plt.show()

# -----------------------------------------------------------
# 3.  CONFUSION MATRIX + CLASSIFICATION REPORT
# -----------------------------------------------------------

cm = confusion_matrix(y_log, y_pred, labels=[0, 1])
cm_df = pd.DataFrame(cm,
                     index   = ["Actual No",  "Actual Yes"],
                     columns = ["Pred No",   "Pred Yes"])

fig, ax = plt.subplots(figsize=(4, 2.2))
ax.axis("off")                           # niente assi

tbl = ax.table(cellText   = cm_df.values,
               rowLabels   = cm_df.index,
               colLabels   = cm_df.columns,
               cellLoc     = "center",
               loc         = "center")

tbl.scale(1, 1.5)                        # un po’ più alto
tbl.set_fontsize(12)

plt.title(f"Confusion matrix – accuracy {accuracy_score(y_log, y_pred):.2f}")
plt.tight_layout()
plt.show()

print("\nClassification report:\n",
      classification_report(y_log, y_pred, target_names=["No","Yes"]))

# metriche singole
precision   = precision_score(y_log, y_pred)
recall      = recall_score(y_log, y_pred)
f1          = f1_score(y_log, y_pred)
print(f"Precision: {precision:.3f}  |  Recall: {recall:.3f}  |  F1: {f1:.3f}")

# -----------------------------------------------------------
# 4.  ROC CURVE + AUC
# -----------------------------------------------------------
from sklearn.metrics import roc_curve, roc_auc_score
fpr, tpr, _ = roc_curve(y_log, pred_prob)
auc = roc_auc_score(y_log, pred_prob)

plt.figure(figsize=(5,5))
plt.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
plt.plot([0,1], [0,1], "--", color="grey")
plt.xlabel("1 – Specificity"); plt.ylabel("Sensitivity")
plt.title("ROC curve"); plt.legend(loc="lower right")
plt.tight_layout(); plt.show()