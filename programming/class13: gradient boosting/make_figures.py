"""Generate explanatory figures for the boosting lesson."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from sklearn.datasets import load_diabetes, make_moons
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, CatBoostRegressor


# Keep diagrams beside the notebook so its relative image links continue to work.
OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(name):
    # High enough resolution for the notebook without oversized image files.
    plt.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close()


def box(ax, x, y, label, color, width=1.5, height=.55):
    # One reusable block for the flow diagrams below.
    patch = FancyBboxPatch((x, y), width, height,
                           boxstyle="round,pad=0.08", linewidth=1.4,
                           edgecolor=color, facecolor=color + "22")
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center")


def arrow(ax, x1, y1, x2, y2, color="#475569"):
    # Draw an arrow between steps without relying on hand-made image assets.
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.5, color=color))


# Figure 1 contrasts independent training/averaging with sequential fitting.
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax in axes:
    ax.set_xlim(0, 7.7)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
ax = axes[0]
ax.set_title("Случайный лес: деревья обучаются параллельно")
box(ax, .1, 1.35, "train", "#0f766e")
for x, y, text in [(2.25, 2.45, "дерево 1"), (2.25, 1.35, "дерево 2"),
                   (2.25, .25, "дерево 3")]:
    box(ax, x, y, text, "#2563eb")
    arrow(ax, 1.75, 1.63, x, y + .27)
    arrow(ax, x + 1.55, y + .27, 5.2, 1.63)
box(ax, 5.25, 1.35, "среднее", "#7c3aed")
ax = axes[1]
ax.set_title("Бустинг: каждое дерево видит текущую ошибку")
box(ax, .1, 1.35, "старт F₀", "#0f766e")
for x, label in [(2.0, "дерево 1"), (3.85, "дерево 2"), (5.7, "дерево 3")]:
    box(ax, x, 1.35, label, "#ea580c")
arrow(ax, 1.7, 1.63, 2.0, 1.63)
arrow(ax, 3.6, 1.63, 3.85, 1.63)
arrow(ax, 5.45, 1.63, 5.7, 1.63)
ax.text(4.0, .55, "каждый следующий шаг использует текущий прогноз",
        ha="center", color="#9a3412", fontsize=9)
fig.tight_layout()
save("01_forest_vs_boosting_flow.png")


# Figures 2 and 8 use repeated training samples from a known true function.
# Knowing f(x) lets us calculate bias and variance instead of guessing them.
rng = np.random.default_rng(42)
grid = np.linspace(-3, 3, 250)
true = np.sin(1.7 * grid) + .25 * grid
noise_sd = .38
trials = {"Одно дерево": [], "Лес": [], "Бустинг": []}
first_x = first_y = None
for rep in range(32):
    # Every repetition draws a new train set from the same data-generating process.
    x = rng.uniform(-3, 3, 38)
    y = np.sin(1.7 * x) + .25 * x + rng.normal(0, noise_sd, len(x))
    if rep == 0:
        first_x, first_y = x, y
    models = {
        "Одно дерево": DecisionTreeRegressor(max_depth=6, random_state=rep),
        "Лес": RandomForestRegressor(n_estimators=80, max_depth=6, random_state=rep, n_jobs=1),
        "Бустинг": CatBoostRegressor(iterations=130, depth=3, learning_rate=.055,
                                    verbose=False, random_seed=rep, allow_writing_files=False,
                                    thread_count=1),
    }
    for name, model in models.items():
        # Predictions on a common grid make variation between runs comparable.
        model.fit(x.reshape(-1, 1), y)
        trials[name].append(model.predict(grid.reshape(-1, 1)))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
ax = axes[0]
ax.scatter(first_x, first_y, s=18, color="#64748b", alpha=.65, label="шумные train")
ax.plot(grid, true, color="black", linewidth=2.2, label="истинная зависимость")
colors = {"Одно дерево": "#94a3b8", "Лес": "#2563eb", "Бустинг": "#ea580c"}
for name in trials:
    ax.plot(grid, trials[name][0], color=colors[name], linewidth=1.8, label=name)
ax.set_title("Один обучающий набор: как выглядят прогнозы")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
names = list(trials)
bias2 = []
variance = []
for name in names:
    # Squared bias compares the mean prediction over trials with the true f(x).
    # Variance measures how much the predictions change between train sets.
    preds = np.asarray(trials[name])
    bias2.append(np.mean((preds.mean(axis=0) - true) ** 2))
    variance.append(np.mean(preds.var(axis=0)))
positions = np.arange(len(names))
ax.bar(positions, bias2, label="bias²", color="#ea580c")
ax.bar(positions, variance, bottom=bias2, label="variance", color="#2563eb")
ax.bar(positions, noise_sd ** 2, bottom=np.array(bias2) + np.array(variance),
       label="noise (одинаков)", color="#94a3b8")
ax.set_xticks(positions, names)
ax.set_ylabel("средняя квадратичная ошибка")
ax.set_title("Разложение ошибки в этой симуляции")
ax.legend(fontsize=8)
fig.tight_layout()
save("02_bias_variance_noise.png")

# Use the SAME 35 datasets at every tree depth; otherwise the depth comparison
# would mix effects of model complexity with random differences in input data.
rng_depth = np.random.default_rng(2026)
depths = np.arange(1, 11)
depth_bias = []
depth_variance = []
depth_datasets = []
for _ in range(35):
    x_rep = rng_depth.uniform(-3, 3, 38)
    y_rep = np.sin(1.7 * x_rep) + .25 * x_rep + rng_depth.normal(0, noise_sd, len(x_rep))
    depth_datasets.append((x_rep, y_rep))
for depth in depths:
    predictions = []
    for rep, (x_rep, y_rep) in enumerate(depth_datasets):
        tree = DecisionTreeRegressor(max_depth=int(depth), random_state=rep)
        tree.fit(x_rep.reshape(-1, 1), y_rep)
        predictions.append(tree.predict(grid.reshape(-1, 1)))
    predictions = np.asarray(predictions)
    depth_bias.append(np.mean((predictions.mean(axis=0) - true) ** 2))
    depth_variance.append(np.mean(predictions.var(axis=0)))
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(depths, depth_bias, "o-", label="bias²", color="#ea580c")
ax.plot(depths, depth_variance, "o-", label="variance", color="#2563eb")
ax.plot(depths, np.array(depth_bias) + np.array(depth_variance) + noise_sd ** 2,
        "o-", label="ожидаемая MSE = bias² + variance + noise", color="#111827")
ax.axhline(noise_sd ** 2, linestyle="--", color="#64748b", label="noise")
ax.set_xlabel("максимальная глубина одного дерева")
ax.set_ylabel("средняя квадратичная ошибка")
ax.set_title("Сложность дерева: bias уменьшается, variance может расти")
ax.set_xticks(depths)
ax.legend(fontsize=8)
fig.tight_layout()
save("08_complexity_tradeoff.png")


# Figure 3 visualizes the first three additive corrections of a tiny model.
x = np.array([0., .6, 1.1, 1.5, 2., 2.5, 3., 3.6, 4.1, 4.7])
y = np.array([1.2, 1.4, 1.1, 1.6, 3.2, 3.0, 3.4, 5.1, 5.3, 5.0])
xx = np.linspace(-.15, 4.9, 300)
eta = .45
current = np.full(len(x), y.mean())
current_grid = np.full(len(xx), y.mean())
states = [(current_grid.copy(), None, None)]
for _ in range(3):
    # A shallow tree approximates the current residuals. The learning rate
    # adds only part of that correction to the running prediction.
    residual = y - current
    tree = DecisionTreeRegressor(max_depth=1, random_state=42)
    tree.fit(x.reshape(-1, 1), residual)
    current += eta * tree.predict(x.reshape(-1, 1))
    current_grid += eta * tree.predict(xx.reshape(-1, 1))
    states.append((current_grid.copy(), residual.copy(), tree.predict(xx.reshape(-1, 1))))
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
for m, ax in enumerate(axes.flat):
    ax.scatter(x, y, color="black", s=26, label="ответы y")
    ax.plot(xx, states[m][0], color="#ea580c", linewidth=2.5, label="текущий F")
    ax.set_title(f"После {m} деревьев")
    ax.set_ylim(0, 6)
    ax.grid(alpha=.2)
    if m == 0:
        ax.text(.15, 5.45, "F₀ = среднее y", fontsize=11)
    else:
        ax.text(.15, 5.45, f"F₍{m}₎ = F₍{m-1}₎ + {eta} · h₍{m}₎", fontsize=10)
axes[0, 0].legend()
for ax in axes[1]:
    ax.set_xlabel("x")
for ax in axes[:, 0]:
    ax.set_ylabel("прогноз / ответ")
fig.suptitle("Одна и та же задача: как сумма деревьев исправляет ошибку", fontsize=14)
fig.tight_layout()
save("03_boosting_steps.png")


# Figure 4 shows that the negative gradient points downhill for both losses.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
f = np.linspace(-4, 4, 400)
ax = axes[0]
ax.plot(f, .5 * (2 - f) ** 2, color="#2563eb", linewidth=2)
ax.scatter([0], [2], color="#ea580c", zorder=5)
ax.annotate("шаг к меньшей ошибке", xy=(1.1, .405), xytext=(-3.5, 3.7),
            arrowprops={"arrowstyle": "->", "color": "#ea580c"}, color="#ea580c")
ax.set_title("Регрессия: L = ½(y − F)², y = 2")
ax.set_xlabel("текущий прогноз F")
ax.set_ylabel("потеря L")
ax.set_ylim(0, 5)
ax = axes[1]
p = 1 / (1 + np.exp(-f))
loss = np.logaddexp(0, -f)  # log loss for y = 1
ax.plot(f, loss, color="#7c3aed", linewidth=2)
ax.scatter([0], [np.log(2)], color="#ea580c", zorder=5)
ax.annotate("увеличить логит и p", xy=(1.2, np.logaddexp(0, -1.2)),
            xytext=(-3.2, 1.7), arrowprops={"arrowstyle": "->", "color": "#ea580c"},
            color="#ea580c")
ax.set_title("Классификация: log loss, y = 1")
ax.set_xlabel("текущий логит F (p = σ(F))")
ax.set_ylabel("потеря L")
fig.tight_layout()
save("04_loss_gradients.png")


# Figure 5 makes group and time leakage visible before any code example.
fig, axes = plt.subplots(3, 1, figsize=(12, 6.7))
schemes = [
    ("Обычный KFold", [["T", "T", "V", "T", "T", "T"], ["T", "T", "T", "V", "T", "T"]]),
    ("GroupKFold: одинаковая группа не делится", [["A", "A", "B", "B", "C", "C"],
                                                    ["V", "V", "T", "T", "T", "T"]]),
    ("Временная проверка: прошлое → будущее", [["T", "T", "T", "V", "·", "·"],
                                               ["T", "T", "T", "T", "V", "·"]]),
]
palette = {"T": "#2563eb", "V": "#ea580c", "·": "#e2e8f0",
           "A": "#0f766e", "B": "#7c3aed", "C": "#d97706"}
for ax, (title, rows) in zip(axes, schemes):
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, len(rows) + .2)
    ax.set_title(title, loc="left")
    ax.axis("off")
    for r, row in enumerate(rows):
        for i, label in enumerate(row):
            ax.add_patch(FancyBboxPatch((i + .08, len(rows) - r - .82), .78, .62,
                                        boxstyle="round,pad=.02", facecolor=palette[label],
                                        edgecolor="white"))
            ax.text(i + .47, len(rows) - r - .51, label, color="white" if label != "·" else "#64748b",
                    ha="center", va="center", fontsize=11)
fig.text(.5, .01, "T = обучение, V = проверка; A/B/C = ID группы, цвет показывает принадлежность",
         ha="center", fontsize=10)
fig.tight_layout(rect=(0, .04, 1, 1))
save("05_validation_schemes.png")

# Figure 9 compares an ordered statistic with a leaky full-category mean.
fig, ax = plt.subplots(figsize=(10.5, 3.5))
ax.axis("off")
rows = [
    ["1", "A", "1", "0.50", "0.67"],
    ["2", "A", "0", "0.75", "0.67"],
    ["3", "A", "1", "0.50", "0.67"],
    ["4", "B", "0", "0.50", "0.00"],
]
table = ax.table(
    cellText=rows,
    colLabels=["Порядок", "Категория", "Ответ y", "Ordered CTR", "Среднее по всем строкам"],
    cellLoc="center", loc="center", colWidths=[.12, .15, .12, .22, .29]
)
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.0)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor("#cbd5e1")
    if r == 0:
        cell.set_facecolor("#e2e8f0")
        cell.set_text_props(weight="bold")
    elif c == 3:
        cell.set_facecolor("#dcfce7")
    elif c == 4:
        cell.set_facecolor("#fee2e2")
ax.set_title("Категория A: ordered статистика видит только предыдущие ответы",
             fontsize=13, pad=18)
fig.text(.5, .04, "Prior = 0.5, сила сглаживания = 1. Красный столбец для train включает собственный y строки.",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0, .06, 1, .95))
save("09_ordered_categories.png")

# Figure 10 compares the feature-processing paths of CatBoost and a forest.
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.set_xlim(0, 10.3)
ax.set_ylim(0, 4)
ax.axis("off")
ax.text(.4, 3.55, "Вариант CatBoost", fontsize=13, weight="bold", color="#9a3412")
box(ax, .4, 2.45, "число + категория + текст", "#2563eb", width=2.25, height=.7)
box(ax, 3.65, 2.45, "Pool\n(указываем типы колонок)", "#475569", width=3.0, height=.7)
box(ax, 7.75, 2.45, "CatBoost", "#ea580c", width=2.0, height=.7)
arrow(ax, 2.75, 2.8, 3.55, 2.8)
arrow(ax, 6.75, 2.8, 7.65, 2.8)
ax.text(.4, 1.75, "Вариант случайного леса", fontsize=13, weight="bold", color="#0f766e")
box(ax, .4, .65, "число + категория + текст", "#2563eb", width=2.25, height=.7)
box(ax, 3.65, .65, "ColumnTransformer\n(медиана, OneHot, TF-IDF)", "#475569",
    width=3.0, height=.7)
box(ax, 7.75, .65, "лес", "#0f766e", width=2.0, height=.7)
arrow(ax, 2.75, 1.0, 3.55, 1.0)
arrow(ax, 6.75, 1.0, 7.65, 1.0)
fig.tight_layout()
save("10_feature_paths.png")

# Figure 11 illustrates AUC as correctly ranked positive/negative pairs.
fig, ax = plt.subplots(figsize=(8, 3.7))
scores = np.array([.9, .8, .4, .1])
labels = np.array([1, 0, 1, 0])
names = ["объект 1, y=1", "объект 2, y=0", "объект 3, y=1", "объект 4, y=0"]
colors_auc = ["#ea580c" if label == 1 else "#2563eb" for label in labels]
ax.barh(np.arange(4), scores, color=colors_auc)
ax.set_yticks(np.arange(4), names)
ax.invert_yaxis()
ax.set_xlim(0, 1.05)
ax.set_xlabel("оценка вероятности класса 1")
ax.set_title("ROC AUC = 3/4: три из четырёх пар классов упорядочены верно")
for i, score in enumerate(scores):
    ax.text(score + .02, i, f"{score:.1f}", va="center")
fig.tight_layout()
save("11_auc_ranking.png")


# Figure 6 uses a real CatBoost run to show why the validation minimum,
# not the ever-decreasing training error, selects the stopping point.
data = load_diabetes(as_frame=True)
X_train, X_valid, y_train, y_valid = train_test_split(
    data.data, data.target, test_size=.3, random_state=42
)
model = CatBoostRegressor(iterations=500, learning_rate=.08, depth=7,
                          loss_function="RMSE", eval_metric="RMSE", random_seed=42,
                          verbose=False, allow_writing_files=False, thread_count=1)
model.fit(X_train, y_train, eval_set=(X_valid, y_valid), early_stopping_rounds=100)
history = model.get_evals_result()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(history["learn"]["RMSE"], label="train RMSE", color="#2563eb")
ax.plot(history["validation"]["RMSE"], label="validation RMSE", color="#ea580c")
ax.axvline(model.best_iteration_, linestyle="--", color="#111827",
           label=f"лучшая итерация {model.best_iteration_}")
ax.set_xlabel("число добавленных деревьев")
ax.set_ylabel("RMSE")
ax.set_title("Early stopping: проверяем ошибку после каждого шага")
ax.legend()
fig.tight_layout()
save("06_early_stopping.png")


# Figure 7 visualizes decision regions; it is deliberately labelled as a
# train-set picture, not an estimate of out-of-sample quality.
X, y = make_moons(n_samples=360, noise=.25, random_state=42)
forest = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=42)
boost = CatBoostClassifier(iterations=250, depth=4, learning_rate=.05, random_seed=42,
                           verbose=False, allow_writing_files=False, thread_count=1)
forest.fit(X, y)
boost.fit(X, y)
gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 160), np.linspace(-1.3, 1.8, 160))
points = np.column_stack([gx.ravel(), gy.ravel()])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
for ax, name, fitted in zip(axes, ["Случайный лес", "CatBoost"], [forest, boost]):
    z = fitted.predict_proba(points)[:, 1].reshape(gx.shape)
    ax.contourf(gx, gy, z, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=.65)
    ax.contour(gx, gy, z, levels=[.5], colors="black", linewidths=1)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", s=13, edgecolor="white", linewidth=.2)
    ax.set_title(name)
    ax.set_xlabel("признак x₁")
axes[0].set_ylabel("признак x₂")
fig.suptitle("Разные способы объединить деревья: границы и вероятности на train", fontsize=13)
fig.tight_layout()
save("07_decision_boundaries.png")

print("Generated", len(list(OUT.glob("*.png"))), "figures in", OUT)
