#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Predição de óbito em pacientes com insuficiência cardíaca
Base: Heart Failure Clinical Records (UCI) — Ahmad et al. (2017); Chicco & Jurman (2020)

Técnicas: k-NN, Árvore de Decisão, Naive Bayes, SVM (RBF) e Random Forest
(+ baseline que sempre prevê a classe majoritária).

Perguntas:
  P1. Quão bem cada técnica prevê o óbito com dados disponíveis no atendimento?
  P2. Apenas fração de ejeção + creatinina sérica bastam? (Chicco & Jurman, 2020)
  P3. Incluir 'time' (tempo de acompanhamento) infla o desempenho? (vazamento)

Uso:   python experimento.py
O script é RETOMÁVEL: resultados de cada (conjunto, modelo) são gravados em
resultados/folds.csv; se a execução for interrompida, basta rodar de novo.
"""
import os
import time
import json
import urllib.request
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     GridSearchCV, cross_validate)
from sklearn.metrics import make_scorer, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

SEED = 42
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "heart_failure_clinical_records_dataset.csv")
RES = os.path.join(BASE, "resultados")
os.makedirs(RES, exist_ok=True)
URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/00519/"
       "heart_failure_clinical_records_dataset.csv")

# ----------------------------------------------------------------------------
# 1. Dados
# ----------------------------------------------------------------------------
if not os.path.exists(DATA):
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    print("Baixando a base da UCI ...")
    urllib.request.urlretrieve(URL, DATA)
df = pd.read_csv(DATA)
TARGET, LEAK = "DEATH_EVENT", "time"
FEATS = [c for c in df.columns if c not in (TARGET, LEAK)]
y = df[TARGET].values
SETS = {
    "todos": FEATS,                                       # 11 atributos clínicos
    "duas": ["ejection_fraction", "serum_creatinine"],     # Chicco & Jurman (2020)
    "com_time": FEATS + [LEAK],                           # com vazamento
}
print(f"{len(df)} pacientes | óbitos: {y.sum()} ({100*y.mean():.1f}%) | "
      f"valores ausentes: {int(df.isna().sum().sum())}")

# ----------------------------------------------------------------------------
# 2. Modelos e hiperparâmetros
# ----------------------------------------------------------------------------
def scaled(m):
    return Pipeline([("sc", StandardScaler()), ("m", m)])


MODELS = {
    "Baseline (maioria)": (DummyClassifier(strategy="most_frequent"), {}),
    "k-NN": (scaled(KNeighborsClassifier()),
             {"m__n_neighbors": [3, 5, 11, 21],
              "m__weights": ["uniform", "distance"]}),
    "Árvore de Decisão": (DecisionTreeClassifier(class_weight="balanced",
                                                 random_state=SEED),
                          {"max_depth": [2, 3, 4, 5, None],
                           "min_samples_leaf": [1, 5, 10]}),
    "Naive Bayes": (GaussianNB(),
                    {"var_smoothing": np.logspace(-9, -1, 5)}),
    "SVM (RBF)": (scaled(SVC(class_weight="balanced", random_state=SEED)),
                  {"m__C": [0.1, 1, 10], "m__gamma": ["scale", 0.01, 0.1]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200,
                                             class_weight="balanced",
                                             random_state=SEED),
                      {"max_depth": [3, 5, None],
                       "min_samples_leaf": [1, 3, 5]}),
}

# Validação: externa 5 folds x 3 repetições (estimativa); interna 3 folds (ajuste)
OUTER = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
INNER = StratifiedKFold(3, shuffle=True, random_state=SEED)
SCORING = {"acc": "accuracy", "sens": "recall",
           "espec": make_scorer(recall_score, pos_label=0),
           "f1": "f1", "auc": "roc_auc", "mcc": "matthews_corrcoef"}

FOLDS_CSV = os.path.join(RES, "folds.csv")
folds_all = pd.read_csv(FOLDS_CSV) if os.path.exists(FOLDS_CSV) else pd.DataFrame()


def done(s, m):
    return len(folds_all) and ((folds_all["set"] == s) & (folds_all["model"] == m)).any()


for s in SETS:
    for m, (est, grid) in MODELS.items():
        if done(s, m):
            continue
        t0 = time.time()
        search = GridSearchCV(est, grid, cv=INNER, scoring="roc_auc", n_jobs=1)
        cv = cross_validate(search, df[SETS[s]], y, cv=OUTER, scoring=SCORING,
                            n_jobs=-1)
        f = pd.DataFrame({k: cv[f"test_{k}"] for k in SCORING})
        f["fit_time"] = cv["fit_time"]
        f["fold"] = range(len(f))
        f["set"], f["model"] = s, m
        folds_all = pd.concat([folds_all, f], ignore_index=True)
        folds_all.to_csv(FOLDS_CSV, index=False)
        print(f"[{s}] {m}: AUC={f['auc'].mean():.3f} "
              f"sens={f['sens'].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)

# ----------------------------------------------------------------------------
# 3. Resumo e tabelas LaTeX
# ----------------------------------------------------------------------------
METRICS = ["acc", "sens", "espec", "f1", "auc", "mcc", "fit_time"]
g = folds_all.groupby(["set", "model"], sort=False)[METRICS]
summary = g.mean().join(g.std(), rsuffix="_sd").reset_index()
summary.to_csv(os.path.join(RES, "resumo.csv"), index=False)

ORDER = list(MODELS)
HEAD = [("acc", "Acurácia"), ("sens", "Sensib."), ("espec", "Espec."),
        ("f1", "F1"), ("auc", "AUC"), ("mcc", "MCC")]


def write_table(s):
    d = summary[summary["set"] == s].set_index("model").loc[ORDER]
    best = {k: d.drop("Baseline (maioria)")[k].max() for k, _ in HEAD}
    L = ["\\begin{tabular}{l" + "c" * len(HEAD) + "}", "\\toprule",
         "Modelo & " + " & ".join(h for _, h in HEAD) + " \\\\", "\\midrule"]
    for name, r in d.iterrows():
        cells = []
        for k, _ in HEAD:
            c = f"{r[k]:.3f} $\\pm$ {r[k + '_sd']:.3f}"
            if name != "Baseline (maioria)" and np.isclose(r[k], best[k]):
                c = f"\\textbf{{{c}}}"
            cells.append(c)
        L.append(f"{name} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(RES, f"tabela_{s}.tex"), "w", encoding="utf-8").write("\n".join(L))


for s in SETS:
    write_table(s)

# ----------------------------------------------------------------------------
# 4. Figura: AUC por modelo e conjunto de atributos
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 3.6))
names = [m for m in ORDER]
w = 0.26
lab = {"todos": "11 atributos clínicos", "duas": "Ejeção + creatinina",
       "com_time": "11 atributos + time (vazamento)"}
col = {"todos": "#4C72B0", "duas": "#55A868", "com_time": "#C44E52"}
for i, s in enumerate(SETS):
    d = summary[summary["set"] == s].set_index("model").loc[names]
    ax.bar(np.arange(len(names)) + (i - 1) * w, d["auc"], w,
           yerr=d["auc_sd"], capsize=2, label=lab[s], color=col[s])
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=20, ha="right")
ax.set_ylabel("AUC")
ax.set_ylim(0.4, 1.0)
ax.axhline(0.5, color="gray", lw=.8, ls="--")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(RES, "fig_auc_modelos.pdf"))
plt.close()

# ----------------------------------------------------------------------------
# 5. Experimentos complementares (limitações das técnicas) e interpretação
# ----------------------------------------------------------------------------
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
X = df[FEATS]
ext = {}

# (a) k-NN com e sem padronização
for nome, est in [("escala", scaled(KNeighborsClassifier(11))),
                  ("bruto", KNeighborsClassifier(11))]:
    r = cross_validate(est, X, y, cv=rskf, scoring={"auc": "roc_auc", "f1": "f1"})
    ext[f"knn_{nome}_auc"] = float(r["test_auc"].mean())
    ext[f"knn_{nome}_f1"] = float(r["test_f1"].mean())

# (b) Árvore: profundidade x desempenho (overfitting)
depths = list(range(1, 16))
tr, te = [], []
for d in depths:
    r = cross_validate(DecisionTreeClassifier(max_depth=d, class_weight="balanced",
                                              random_state=SEED),
                       X, y, cv=rskf, scoring="roc_auc", return_train_score=True)
    tr.append(r["train_score"].mean())
    te.append(r["test_score"].mean())
plt.figure(figsize=(4.6, 3.1))
plt.plot(depths, tr, "o-", ms=3, label="Treino")
plt.plot(depths, te, "s-", ms=3, label="Validação")
plt.xlabel("Profundidade máxima")
plt.ylabel("AUC")
plt.legend()
plt.grid(alpha=.3)
plt.tight_layout()
plt.savefig(os.path.join(RES, "fig_profundidade.pdf"))
plt.close()
ext["tree_train_prof15"], ext["tree_val_prof15"] = float(tr[-1]), float(te[-1])
ext["tree_best_depth"] = int(depths[int(np.argmax(te))])
ext["tree_best_val"] = float(max(te))
ext["tree_val_by_depth"] = [float(v) for v in te]
ext["tree_train_by_depth"] = [float(v) for v in tr]

# (c) Importância dos atributos (Random Forest ajustada a todos os dados; descritiva)
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                            class_weight="balanced", random_state=SEED,
                            n_jobs=-1).fit(X, y)
imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values()
imp.sort_values(ascending=False).to_csv(os.path.join(RES, "importancia_rf.csv"),
                                        header=["importancia"])
plt.figure(figsize=(4.6, 3.3))
imp.plot.barh(color="#55A868")
plt.xlabel("Importância (Gini)")
plt.tight_layout()
plt.savefig(os.path.join(RES, "fig_importancia.pdf"))
plt.close()

# (d) Árvore rasa interpretável (descritiva, ajustada a todos os dados)
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10,
                              class_weight="balanced", random_state=SEED).fit(X, y)
plt.figure(figsize=(11, 4.6))
plot_tree(tree, feature_names=FEATS, class_names=["sobrevive", "óbito"],
          filled=True, rounded=True, fontsize=8, impurity=False)
plt.tight_layout()
plt.savefig(os.path.join(RES, "fig_arvore.pdf"))
plt.close()

# (e) Descrição da base por desfecho
rows = []
for c in FEATS:
    a, b = df.loc[df[TARGET] == 0, c], df.loc[df[TARGET] == 1, c]
    rows.append({"atributo": c, "sobreviventes_media": a.mean(),
                 "sobreviventes_dp": a.std(), "obitos_media": b.mean(),
                 "obitos_dp": b.std()})
pd.DataFrame(rows).to_csv(os.path.join(RES, "descricao_base.csv"), index=False)

ext["n"], ext["obitos"] = int(len(df)), int(y.sum())
ext["pct_obitos"] = float(100 * y.mean())
json.dump(ext, open(os.path.join(RES, "extras.json"), "w"), indent=1)

print("\n=== RESUMO (média por conjunto/modelo) ===")
print(summary[["set", "model", "acc", "sens", "espec", "f1", "auc", "mcc",
               "fit_time"]].round(3).to_string(index=False))
print("\nExtras:", {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in ext.items() if "by_depth" not in k})
print("\nImportância RF:\n", imp.sort_values(ascending=False).round(3).to_string())
print(f"\nTudo salvo em {RES}")
