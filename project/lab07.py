"""Практична 7-8: власний проєкт - модель сумісності речей гардероба."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    f1_score,
    balanced_accuracy_score,
)
from common import DATA, folder, savefig, dump

SEED = 42
PRIMARY, FOCUS, TOTAL, MUTED = "#2A78D6", "#EB6834", "#52514E", "#C9CED6"
NUMERIC = [
    "formality_gap",
    "formality_mean",
    "luma_gap",
    "hue_gap",
    "temp_overlap",
    "patterned",
    "bright",
    "same_family",
    "same_material",
    "sport",
    "delicate",
    "same_set",
]
CATEGORICAL = ["pair"]
NAMES = {
    "formality_gap": "Різниця формальності",
    "formality_mean": "Середня формальність",
    "luma_gap": "Різниця яскравості кольору",
    "hue_gap": "Різниця відтінку",
    "temp_overlap": "Спільний діапазон температур",
    "patterned": "Кількість речей із візерунком",
    "bright": "Кількість яскравих речей",
    "same_family": "Однакова колірна група",
    "same_material": "Однаковий матеріал",
    "sport": "Кількість спортивних речей",
    "delicate": "Кількість делікатних речей",
    "same_set": "Речі з одного комплекту",
    "pair": "Пара категорій",
}
CATEGORY = {
    "bottom": "низ",
    "mid": "верх",
    "jacket": "піджак",
    "outer": "верхній одяг",
    "shoes": "взуття",
    "belt": "пасок",
    "watch": "годинник",
    "accessory": "аксесуар",
    "bag": "сумка",
}


def colour(tone):
    """Яскравість (0-1) і відтінок (0-360) з HEX-коду кольору."""
    rgb = np.array([int(tone[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    luma = float(rgb @ [0.299, 0.587, 0.114])
    high, low = rgb.max(), rgb.min()
    if high == low:
        return luma, 0.0, 0.0
    r, g, b = rgb
    if high == r:
        hue = (g - b) / (high - low) % 6
    elif high == g:
        hue = (b - r) / (high - low) + 2
    else:
        hue = (r - g) / (high - low) + 4
    return luma, 60 * hue, float(high - low)


def load():
    items = pd.read_csv(DATA / "wardrobe" / "items.csv", keep_default_na=False)
    pairs = pd.read_csv(DATA / "wardrobe" / "pairs.csv")
    lessons = pd.read_csv(DATA / "wardrobe" / "lessons.csv", keep_default_na=False)
    info = items.set_index("id")
    tones = info.tone.map(colour)
    info["luma"] = [t[0] for t in tones]
    info["hue"] = [t[1] for t in tones]
    info["chroma"] = [t[2] for t in tones]
    return info, pairs, lessons


def pair_features(info, a, b):
    """Симетричні ознаки пари речей: порядок a і b не впливає на результат."""
    x, y = info.loc[a], info.loc[b]
    hue = abs(x.hue - y.hue) % 360
    hue = min(hue, 360 - hue) if min(x.chroma, y.chroma) > 0.08 else 0.0
    overlap = min(x.temp_max, y.temp_max) - max(x.temp_min, y.temp_min)
    return {
        "pair": " + ".join(sorted([CATEGORY[x.category], CATEGORY[y.category]])),
        "formality_gap": abs(int(x.formality) - int(y.formality)),
        "formality_mean": (int(x.formality) + int(y.formality)) / 2,
        "luma_gap": abs(x.luma - y.luma),
        "hue_gap": hue,
        "temp_overlap": max(-20, min(40, overlap)),
        "patterned": int(x.patterned) + int(y.patterned),
        "bright": int(x.family == "bright") + int(y.family == "bright"),
        "same_family": int(x.family == y.family),
        "same_material": int(bool(x.material) and x.material == y.material),
        "sport": int(x.sport) + int(y.sport),
        "delicate": int(x.delicate) + int(y.delicate),
        "same_set": int(bool(x.set_id) and x.set_id == y.set_id),
    }


def table(info, pairs):
    rows = [pair_features(info, a, b) for a, b in zip(pairs.item_a, pairs.item_b)]
    return pd.DataFrame(rows, index=pairs.index)


def models():
    def prep(scale):
        num = StandardScaler() if scale else "passthrough"
        return ColumnTransformer(
            [
                ("num", num, NUMERIC),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CATEGORICAL),
            ]
        )

    return {
        "Константа (більшість)": make_pipeline(
            prep(False), DummyClassifier(strategy="prior")
        ),
        "Логістична регресія": make_pipeline(
            prep(True),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
        ),
        "Випадковий ліс": make_pipeline(
            prep(False),
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
            ),
        ),
        "Градієнтний бустинг": make_pipeline(
            prep(False),
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.05,
                max_iter=200,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=SEED,
            ),
        ),
    }


def scores(y, p):
    pred = (p >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "ap_bad": float(average_precision_score(1 - y, 1 - p)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def cross_validate(X, y):
    """Повторна стратифікована 5x5 CV; окремо зберігаю out-of-fold ймовірності."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    result, oof = {}, {}
    for name, model in models().items():
        folds = []
        first = np.zeros(len(y))
        for k, (train, test) in enumerate(cv.split(X, y)):
            model.fit(X.iloc[train], y[train])
            p = model.predict_proba(X.iloc[test])[:, 1]
            folds.append(scores(y[test], p))
            if k < 5:
                first[test] = p
        frame = pd.DataFrame(folds)
        result[name] = {
            "mean": frame.mean().to_dict(),
            "std": frame.std(ddof=1).to_dict(),
        }
        oof[name] = first
    return result, oof


def new_items(info, pairs, X, y, repeats=10):
    """Перевірка на нових речах: 20% речей повністю приховано від навчання."""
    rng = np.random.default_rng(SEED)
    ids = np.array(sorted(set(pairs.item_a) | set(pairs.item_b)))
    out = {name: [] for name in models()}
    sizes = []
    for _ in range(repeats):
        hidden = set(rng.choice(ids, size=round(0.2 * len(ids)), replace=False))
        touched = pairs.item_a.isin(hidden) | pairs.item_b.isin(hidden)
        train, test = np.where(~touched)[0], np.where(touched)[0]
        if len(set(y[test])) < 2:
            continue
        sizes.append((len(train), len(test)))
        for name, model in models().items():
            model.fit(X.iloc[train], y[train])
            out[name].append(scores(y[test], model.predict_proba(X.iloc[test])[:, 1]))
    return {
        "repeats": len(sizes),
        "train_mean": float(np.mean([s[0] for s in sizes])),
        "test_mean": float(np.mean([s[1] for s in sizes])),
        "models": {
            name: {
                "mean": pd.DataFrame(v).mean().to_dict(),
                "std": pd.DataFrame(v).std(ddof=1).to_dict(),
            }
            for name, v in out.items()
        },
    }


def look_check(info, pairs, X, y, lessons, name):
    """Оцінка цілих луків: для кожного лука модель не бачить пар цього лука."""
    rated = lessons[lessons["mark"].isin(["up", "down"])].reset_index(drop=True)
    rows = []
    for _, lesson in rated.iterrows():
        ids = sorted({int(v) for v in str(lesson["items"]).split(",") if v and int(v) in info.index})
        inside = pairs.item_a.isin(ids) & pairs.item_b.isin(ids)
        model = models()[name]
        model.fit(X[~inside.to_numpy()], y[~inside.to_numpy()])
        combos = pd.DataFrame(
            [(a, b) for i, a in enumerate(ids) for b in ids[i + 1 :]],
            columns=["item_a", "item_b"],
        )
        p = model.predict_proba(table(info, combos))[:, 1]
        rows.append(
            {
                "lesson": int(lesson["lesson_id"]),
                "mark": lesson["mark"],
                "items": len(ids),
                "mean": float(p.mean()),
                "min": float(p.min()),
            }
        )
    frame = pd.DataFrame(rows)
    target = (frame["mark"] == "up").astype(int)
    return {
        "looks": int(len(frame)),
        "up": int(target.sum()),
        "down": int((1 - target).sum()),
        "auc_mean": float(roc_auc_score(target, frame["mean"])),
        "auc_min": float(roc_auc_score(target, frame["min"])),
        "up_mean": float(frame.loc[target == 1, "mean"].mean()),
        "down_mean": float(frame.loc[target == 0, "mean"].mean()),
        "rows": frame.to_dict("records"),
    }


def plot_data(out, X, y):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1, 2.2]})
    counts = [int((y == 1).sum()), int((y == 0).sum())]
    ax[0].bar(["Пасують", "Не пасують"], counts, color=[PRIMARY, FOCUS], width=0.6)
    for i, v in enumerate(counts):
        ax[0].text(i, v + 4, str(v), ha="center")
    ax[0].set_title("Пари за оцінкою, шт.", fontsize=11, fontweight="bold")
    ax[0].grid(False)
    ax[0].set_yticks([])
    ax[0].spines["left"].set_visible(False)
    top = (
        pd.DataFrame({"pair": X["pair"], "bad": 1 - y})
        .groupby("pair")
        .agg(n=("bad", "size"), bad=("bad", "mean"))
        .query("n >= 12")
        .sort_values("bad")
    )
    ax[1].barh(top.index, top["bad"] * 100, color=PRIMARY)
    ax[1].axvline((1 - y.mean()) * 100, color=TOTAL, linestyle="--", linewidth=1)
    ax[1].text((1 - y.mean()) * 100 + 0.8, -0.6, "у середньому", color=TOTAL, fontsize=9)
    ax[1].set_title("Частка пар «не пасують», %", fontsize=11, fontweight="bold")
    ax[1].grid(axis="y", visible=False)
    return savefig(out, "data_overview")


def plot_roc(out, y, oof):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    palette = {
        "Константа (більшість)": MUTED,
        "Логістична регресія": TOTAL,
        "Випадковий ліс": PRIMARY,
        "Градієнтний бустинг": FOCUS,
    }
    for name, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=palette[name], linewidth=2, label=name)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
    ax.set(xlabel="Частка хибно позитивних", ylabel="Частка істинно позитивних", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    return savefig(out, "roc_cv")


def plot_compare(out, cv, fresh):
    names = list(cv)
    a = [cv[n]["mean"]["roc_auc"] for n in names]
    b = [fresh["models"][n]["mean"]["roc_auc"] for n in names]
    ea = [cv[n]["std"]["roc_auc"] for n in names]
    eb = [fresh["models"][n]["std"]["roc_auc"] for n in names]
    order = np.argsort(a)
    pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.barh(pos + 0.2, np.array(a)[order], 0.38, xerr=np.array(ea)[order], color=PRIMARY, label="5x5 CV", capsize=3)
    ax.barh(pos - 0.2, np.array(b)[order], 0.38, xerr=np.array(eb)[order], color=FOCUS, label="Нові речі", capsize=3)
    ax.set_yticks(pos, [names[i] for i in order])
    ax.axvline(0.5, color=TOTAL, linewidth=1, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_title("ROC-AUC, середнє ± стандартне відхилення", fontsize=11, fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    return savefig(out, "model_comparison")


def plot_importance(out, imp):
    s = pd.Series(imp).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(s) + 1.2))
    ax.barh([NAMES[k] for k in s.index], s.values, color=[FOCUS if v == s.max() else PRIMARY for v in s.values])
    ax.axvline(0, color=TOTAL, linewidth=0.8)
    ax.set_title("Падіння ROC-AUC після перемішування ознаки", fontsize=11, fontweight="bold")
    ax.grid(axis="y", visible=False)
    return savefig(out, "importance")


def plot_looks(out, looks):
    frame = pd.DataFrame(looks["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    rng = np.random.default_rng(SEED)
    jitter = rng.uniform(-0.12, 0.12, len(frame))
    for ax, column, title, auc in [
        (axes[0], "mean", "Середня сумісність пар", looks["auc_mean"]),
        (axes[1], "min", "Найслабша пара", looks["auc_min"]),
    ]:
        for i, (mark, color) in enumerate([("down", FOCUS), ("up", PRIMARY)]):
            rows = frame["mark"] == mark
            v = frame.loc[rows, column]
            ax.scatter(v, i + jitter[rows.to_numpy()], color=color, s=40, alpha=0.85)
            ax.plot([v.mean()] * 2, [i - 0.25, i + 0.25], color=TOTAL, linewidth=2)
        ax.set_title(f"{title} (AUC {auc:.2f})".replace(".", ","), fontsize=11, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Прогнозована ймовірність «пасують»")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([0, 1], ["Не сподобався", "Сподобався"])
    axes[0].set_ylim(-0.6, 1.6)
    return savefig(out, "looks")


def run():
    out = folder(7)
    info, pairs, lessons = load()
    labelled = pairs[pairs.score != 0].reset_index(drop=True)
    X = table(info, labelled)
    y = (labelled.score > 0).to_numpy(int)
    cv, oof = cross_validate(X, y)
    fresh = new_items(info, labelled, X, y)
    candidates = [n for n in cv if n != "Константа (більшість)"]
    best = max(candidates, key=lambda n: cv[n]["mean"]["roc_auc"])
    train, test = next(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    model = models()[best].fit(X.iloc[train], y[train])
    perm = permutation_importance(
        model, X.iloc[test], y[test], scoring="roc_auc", n_repeats=30, random_state=SEED
    )
    importance = dict(zip(X.columns, perm.importances_mean.round(4)))
    looks = look_check(info, labelled, X, y, lessons, best)
    final = models()[best].fit(X, y)
    probe = X.copy()
    curve = {}
    for gap in range(0, 6):
        probe["formality_gap"] = gap
        curve[gap] = float(final.predict_proba(probe)[:, 1].mean())
    figures = [
        plot_data(out, X, y),
        plot_roc(out, y, oof),
        plot_compare(out, cv, fresh),
        plot_importance(out, importance),
        plot_looks(out, looks),
    ]
    data = {
        "split": {
            "Речі гардероба": int(len(info)),
            "Оцінені пари": int(len(pairs)),
            "Пари з ненульовою оцінкою": int(len(labelled)),
            "Оцінені луки (up/down)": int(looks["looks"]),
        },
        "classes": {"good": int(y.sum()), "bad": int((1 - y).sum())},
        "categories": {CATEGORY[k]: int(v) for k, v in info.category.value_counts().items()},
        "features": len(NUMERIC) + len(CATEGORICAL),
        "cv": cv,
        "new_items": fresh,
        "best": best,
        "importance": importance,
        "looks": looks,
        "formality_curve": curve,
        "figures": figures,
        "seed": SEED,
    }
    dump(out, data)
    return data


if __name__ == "__main__":
    r = run()
    print(r["best"], {k: round(v["mean"]["roc_auc"], 3) for k, v in r["cv"].items()})
