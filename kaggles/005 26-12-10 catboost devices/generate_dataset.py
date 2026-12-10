"""Reproducible organizer-only data for the CatBoost classification competition."""

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
# Fixed seed keeps the train/test split and hidden answers reproducible.
RNG = np.random.default_rng(20261211)
N_DEVICES = 760
ROWS_PER_DEVICE = 8
N = N_DEVICES * ROWS_PER_DEVICE
# Each device contributes several weekly observations. Splitting individual
# rows would leak device-specific information across train and validation.
device = np.repeat(RNG.permutation(np.arange(200000, 200000 + N_DEVICES)), ROWS_PER_DEVICE)
model_by_device = RNG.choice(["AX-1", "AX-2", "BX-7", "CX-3"], N_DEVICES,
                             p=[.33, .29, .23, .15])
site_by_device = RNG.choice(["цех", "склад", "улица", "лаборатория"], N_DEVICES)
model = np.repeat(model_by_device, ROWS_PER_DEVICE)
site = np.repeat(site_by_device, ROWS_PER_DEVICE)
age_by_device = RNG.uniform(.2, 8.5, N_DEVICES)
age = np.repeat(age_by_device, ROWS_PER_DEVICE)
# A hidden persistent risk level makes observations from one device related.
# It is deliberately not included as a public feature.
latent_by_device = RNG.normal(0, .7, N_DEVICES)
latent = np.repeat(latent_by_device, ROWS_PER_DEVICE)
week = np.tile(np.arange(1, ROWS_PER_DEVICE + 1), N_DEVICES)
load = RNG.uniform(.15, .95, N)
vibration = np.clip(RNG.normal(2.4 + 2.3 * load + .25 * age, .7), .1, None)
temperature = RNG.normal(42 + 16 * load + 1.4 * age + 1.2 * (site == "улица"), 4.5)
pressure = RNG.normal(70 - 7 * load - 1.3 * age, 4.5)
errors = RNG.poisson(.4 + 1.6 * load + .11 * age)
# Free-form service notes contain signal beyond the numerical sensors.
note_type = RNG.choice(5, N, p=[.35, .18, .17, .16, .14])
notes = np.array([
    "плановый осмотр без замечаний", "слышен сильный шум подшипника",
    "периодически падает давление", "заменён фильтр после проверки",
    "замечена нестабильная вибрация",
], dtype=object)[note_type]
notes = np.where(RNG.random(N) < .07, "", notes)
note_effect = np.array([0, .9, .8, -.55, 1.05])[note_type]
note_effect = np.where(notes == "", 0, note_effect)
model_effect = pd.Series(model).map({"AX-1": 0, "AX-2": .2,
                                    "BX-7": .55, "CX-3": -.2}).to_numpy()
# The hidden probability depends on sensor values, interactions, categories,
# text and a device-specific effect; the sampled label also contains noise.
logit = (-4.2 + .31 * age + 1.15 * load + .34 * (vibration - 4.0)
         + .045 * (temperature - 55) + .08 * (68 - pressure)
         + .14 * errors + model_effect + note_effect + latent
         + .7 * ((vibration > 5.3) & (temperature > 60))
         + RNG.normal(0, .35, N))
probability = 1 / (1 + np.exp(-logit))
target = RNG.binomial(1, probability)

data = pd.DataFrame({
    # record_id is independently randomized and used only to join submissions.
    "record_id": [f"REC-{i:06d}" for i in RNG.permutation(np.arange(100000, 100000 + N))],
    "device_id": [f"DEV-{x}" for x in device], "week": week,
    "model": model, "site": site, "age_years": age.round(2),
    "load_factor": load.round(3), "vibration": vibration.round(2),
    "temperature_c": temperature.round(2), "pressure_kpa": pressure.round(2),
    "error_count": errors, "service_note": notes, "failure_next_week": target,
})
for col, rate in [("pressure_kpa", .08), ("vibration", .05)]:
    # CatBoost can handle these numeric missing values directly.
    data.loc[RNG.random(N) < rate, col] = np.nan

# Select whole devices for test. No test device appears in train, making
# GroupKFold a better local approximation than random row-wise splitting.
test_devices = set(RNG.choice(np.unique(device), size=190, replace=False))
is_test = np.array([x in test_devices for x in device])
train = data.loc[~is_test].sample(frac=1, random_state=42).reset_index(drop=True)
test = data.loc[is_test].sample(frac=1, random_state=43).reset_index(drop=True)
answers = test[["record_id", "failure_next_week"]].copy()
# Usage is for Kaggle's public/private scoring and stays organizer-only.
answers["Usage"] = RNG.choice(["Public", "Private"], len(test))
train.to_csv(OUT / "train.csv", index=False)
# Public test has no answer. Never upload private_test_answers.csv as data.
test.drop(columns="failure_next_week").to_csv(OUT / "test.csv", index=False)
answers.to_csv(OUT / "private_test_answers.csv", index=False)
pd.DataFrame({"record_id": test.record_id,
              "failure_next_week": train.failure_next_week.mean()}).to_csv(
    OUT / "sample_submission.csv", index=False
)
print("Classification:", train.shape, test.shape, "positive share", round(train.failure_next_week.mean(), 3))
