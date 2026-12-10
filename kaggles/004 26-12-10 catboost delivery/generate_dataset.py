"""Reproducible organizer-only data for the CatBoost regression competition."""

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
# Fixed seed: rerunning the script gives exactly the same competition files.
RNG = np.random.default_rng(20261210)
N = 5600

# Each order has a day, several categories and numerical properties known
# before dispatch. Later days will form the hidden test set.
day = RNG.integers(0, 120, N)
zone = RNG.choice(["центр", "север", "юг", "пригород", "промзона"], N,
                  p=[.27, .18, .19, .23, .13])
courier = RNG.choice(["велосипед", "авто", "фургон"], N, p=[.2, .55, .25])
weather = RNG.choice(["ясно", "дождь", "снег", "ветер"], N, p=[.44, .29, .16, .11])
distance = RNG.gamma(2.4, 3.2, N) + .5
weight = RNG.gamma(1.7, 2.5, N) + .1
stops = RNG.integers(1, 8, N)
hour = RNG.integers(7, 22, N)
traffic = np.clip(RNG.normal(.52, .18, N) + .17 * ((hour >= 17) & (hour <= 20)), .05, 1.0)
note_type = RNG.choice(5, N, p=[.30, .20, .17, .18, .15])
# Notes are short free text. Their words affect delivery time, so participants
# have a reason to compare CatBoost with and without text_features.
notes = np.array([
    "обычная доставка без ограничений", "нужен пропуск на территорию",
    "хрупкий груз аккуратная разгрузка", "быстрая передача у входа",
    "ожидание разгрузки на складе",
], dtype=object)[note_type]
notes = np.where(RNG.random(N) < .09, "", notes)

# The following effect tables are organizer-only hidden rules.
# None of these target-derived effects is exported as a feature.
zone_effect = pd.Series(zone).map({"центр": 9, "север": 3, "юг": 1,
                                  "пригород": 7, "промзона": 13}).to_numpy()
courier_effect = pd.Series(courier).map({"велосипед": 4, "авто": 0,
                                        "фургон": 7}).to_numpy()
weather_effect = pd.Series(weather).map({"ясно": 0, "дождь": 8,
                                        "снег": 17, "ветер": 4}).to_numpy()
note_effect = np.array([0, 15, 8, -5, 20])[note_type]
note_effect = np.where(notes == "", 0, note_effect)
# The target combines smooth numeric effects, category effects, interactions,
# time variation and irreducible noise. One simple split cannot recover it.
target = (18 + 3.0 * distance + 2.6 * stops + 8.5 * traffic
          + .65 * weight + zone_effect + courier_effect + weather_effect
          + note_effect + 15 * ((weather == "снег") & (courier == "велосипед"))
          + 10 * ((zone == "промзона") & (hour >= 17))
          + 3 * np.sin(day / 9) + .11 * day
          + RNG.normal(0, 9.5, N))
target = np.clip(target, 8, None).round(2)

data = pd.DataFrame({
    # IDs are randomized independently of the target and are only for submission.
    "order_id": [f"ORD-{i:06d}" for i in RNG.permutation(np.arange(100000, 100000 + N))],
    "day_index": day, "zone": zone, "courier_type": courier, "weather": weather,
    "distance_km": distance.round(2), "weight_kg": weight.round(2),
    "stops": stops, "dispatch_hour": hour, "traffic_index": traffic.round(3),
    "customer_note": notes, "delivery_minutes": target,
})
for col, rate in [("weight_kg", .08), ("traffic_index", .06)]:
    # Numeric missing values give students a real preprocessing decision.
    data.loc[RNG.random(N) < rate, col] = np.nan

# The split imitates deployment: validation should use recent days, because
# the hidden test contains only days later than all training orders.
train = data.loc[data.day_index < 86].sample(frac=1, random_state=42).reset_index(drop=True)
test = data.loc[data.day_index >= 86].sample(frac=1, random_state=43).reset_index(drop=True)
# Kaggle evaluates separate public/private subsets of the hidden answers.
usage = RNG.choice(["Public", "Private"], len(test))
answers = test[["order_id", "delivery_minutes"]].copy()
answers["Usage"] = usage
train.to_csv(OUT / "train.csv", index=False)
# Students see test features but never the target or the organizer answer file.
test.drop(columns="delivery_minutes").to_csv(OUT / "test.csv", index=False)
answers.to_csv(OUT / "private_test_answers.csv", index=False)
pd.DataFrame({"order_id": test.order_id, "delivery_minutes": train.delivery_minutes.median()}).to_csv(
    OUT / "sample_submission.csv", index=False
)
print("Regression:", train.shape, test.shape, "target mean", round(train.delivery_minutes.mean(), 2))
