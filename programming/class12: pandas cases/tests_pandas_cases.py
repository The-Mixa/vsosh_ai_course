"""Эталонные ответы и проверки к десяти практическим задачам Pandas."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).parent / "data"
__all__ = ["test_task_N"]


@lru_cache(maxsize=20)
def _read(case, file, dates=()):
    return pd.read_csv(DATA / case / file, parse_dates=list(dates))


def _clinic():
    patients = pd.read_csv(DATA / "clinic/patients.csv")
    doctors = _read("clinic", "doctors.csv")
    appointments = _read("clinic", "appointments.csv", ("scheduled_at", "booked_at"))
    events = _read("clinic", "appointment_events.csv", ("event_at",))
    events = events.loc[events["event_at"].lt("2026-04-01")].sort_values(
        ["event_at", "event_id"])
    records = []
    for row in appointments.itertuples(index=False):
        hist = events.loc[events["appointment_id"].eq(row.appointment_id)]
        def first(event):
            vals = hist.loc[hist["event"].eq(event), "event_at"]
            return vals.min() if not vals.empty else pd.NaT
        terminal = hist.loc[hist["event"].isin(["completed", "no_show", "cancelled"])]
        state = terminal.iloc[-1]["event"] if not terminal.empty else "open"
        start = first("started")
        completed = first("completed")
        wait = (start - row.scheduled_at).total_seconds() / 60 if pd.notna(start) else np.nan
        duration = (completed - start).total_seconds() / 60 if pd.notna(start) and pd.notna(completed) else np.nan
        records.append((row.appointment_id, row.patient_id, row.doctor_id,
                        row.scheduled_at, state, wait, duration))
    ap = pd.DataFrame(records, columns=["appointment_id", "patient_id", "doctor_id",
                                       "scheduled_at", "state", "start_delay_min", "visit_min"])
    ap = ap.merge(doctors, on="doctor_id").merge(patients, on="patient_id")
    age = ap["scheduled_at"].dt.year - ap["birth_year"]
    ap["age_band"] = pd.cut(age, [-np.inf, 17, 39, 59, np.inf],
                            labels=["under_18", "18_39", "40_59", "60_plus"]).astype(str)
    result = ap[["appointment_id", "patient_id", "doctor_id", "clinic_id", "state",
                 "start_delay_min", "visit_min", "age_band"]].sort_values(
                     "appointment_id").reset_index(drop=True)
    doctor = ap.groupby(["doctor_id", "clinic_id", "specialty"], as_index=False).agg(
        appointments=("appointment_id", "size"),
        completed=("state", lambda x: int(x.eq("completed").sum())),
        no_show=("state", lambda x: int(x.eq("no_show").sum())),
        cancel_rate=("state", lambda x: x.eq("cancelled").mean()),
        median_delay_min=("start_delay_min", "median"))
    doctor = doctor.sort_values("doctor_id").reset_index(drop=True)
    ap["month"] = ap["scheduled_at"].dt.to_period("M").astype(str)
    clinic_month = ap.groupby(["clinic_id", "month"], as_index=False).agg(
        appointments=("appointment_id", "size"), completed=("state", lambda x: int(x.eq("completed").sum())),
        no_show=("state", lambda x: int(x.eq("no_show").sum())))
    clinic_month["completion_rate"] = clinic_month["completed"] / clinic_month["appointments"]
    clinic_month = clinic_month.sort_values(["clinic_id", "month"]).reset_index(drop=True)
    patient = ap.groupby(["patient_id", "district"], as_index=False).agg(
        appointments=("appointment_id", "size"),
        no_shows=("state", lambda x: int(x.eq("no_show").sum())))
    patient["no_show_rate"] = patient["no_shows"] / patient["appointments"]
    patient = patient.loc[(patient["appointments"].ge(3)) & patient["no_shows"].ge(2),
                          ["patient_id", "district", "appointments", "no_shows", "no_show_rate"]]
    patient = patient.sort_values(["no_show_rate", "no_shows", "patient_id"],
                                  ascending=[False, False, True]).reset_index(drop=True)
    return {"appointments": result, "doctor_kpi": doctor,
            "clinic_month": clinic_month, "patient_follow_up": patient}


def _delivery():
    orders = _read("delivery", "orders.csv", ("placed_at",))
    parcels = _read("delivery", "parcels.csv", ("promised_at",))
    scans = _read("delivery", "scans.csv", ("scanned_at",))
    depots = _read("delivery", "depots.csv")
    scans = scans.loc[scans["scanned_at"].lt("2026-04-01")].sort_values(["scanned_at", "scan_id"])
    latest = scans.groupby("parcel_id", as_index=False).tail(1).set_index("parcel_id")
    first_delivered = scans.loc[scans["status"].eq("delivered")].groupby("parcel_id")["scanned_at"].min()
    p = parcels.merge(orders, on="order_id").merge(
        depots[["depot_id", "city"]].rename(columns={"depot_id": "origin_depot", "city": "origin_city"}),
        on="origin_depot").merge(
        depots[["depot_id", "city"]].rename(columns={"depot_id": "dest_depot", "city": "dest_city"}),
        on="dest_depot")
    p["final_status"] = p["parcel_id"].map(latest["status"]).fillna("label_created")
    p["delivered_at"] = p["parcel_id"].map(first_delivered)
    p["delivery_hours"] = (p["delivered_at"] - p["placed_at"]).dt.total_seconds() / 3600
    p["on_time"] = np.where(p["delivered_at"].notna(),
                             p["delivered_at"].le(p["promised_at"]).astype(float), np.nan)
    result = p[["parcel_id", "order_id", "customer_id", "courier_id", "origin_city",
                "dest_city", "final_status", "delivered_at", "delivery_hours", "on_time"]].sort_values(
                    "parcel_id").reset_index(drop=True)
    carrier = p.groupby("courier_id", as_index=False).agg(
        parcels=("parcel_id", "size"), delivered=("delivered_at", "count"),
        median_delivery_hours=("delivery_hours", "median"),
        exception_rate=("final_status", lambda x: x.eq("exception").mean()))
    ontime = p.loc[p["delivered_at"].notna()].groupby("courier_id")["on_time"].mean()
    carrier["on_time_rate"] = carrier["courier_id"].map(ontime)
    carrier = carrier[["courier_id", "parcels", "delivered", "on_time_rate",
                       "median_delivery_hours", "exception_rate"]].sort_values("courier_id").reset_index(drop=True)
    p["month"] = p["placed_at"].dt.to_period("M").astype(str)
    lane = p.groupby(["month", "origin_city", "dest_city"], as_index=False).agg(
        parcels=("parcel_id", "size"), delivered=("delivered_at", "count"),
        mean_delivery_hours=("delivery_hours", "mean"))
    lane["on_time_rate"] = p.groupby(["month", "origin_city", "dest_city"])["on_time"].mean().to_numpy()
    lane = lane.sort_values(["month", "origin_city", "dest_city"]).reset_index(drop=True)
    exception = scans.loc[scans["status"].eq("exception")].groupby("parcel_id").agg(
        exception_count=("scan_id", "size"), first_exception_at=("scanned_at", "min")).reset_index()
    exception = exception.merge(p[["parcel_id", "final_status"]], on="parcel_id")
    exception = exception.sort_values(["exception_count", "parcel_id"],
                                      ascending=[False, True]).reset_index(drop=True)
    return {"parcels": result, "courier_kpi": carrier, "lane_month": lane,
            "exceptions": exception}


def _university():
    students = _read("university", "students.csv")
    courses = _read("university", "courses.csv")
    enrollments = _read("university", "enrollments.csv")
    assessments = _read("university", "assessments.csv")
    attendance = _read("university", "attendance.csv")
    assessments["weighted"] = assessments["score"] * assessments["weight"]
    score = assessments.groupby("enrollment_id").agg(
        weighted=("weighted", "sum"), weight=("score", lambda s: assessments.loc[s.index].loc[s.notna(), "weight"].sum()))
    score["final_score"] = score["weighted"] / score["weight"]
    attend = attendance.groupby("enrollment_id")["present"].mean().rename("attendance_rate")
    e = enrollments.merge(score[["final_score"]], on="enrollment_id", how="left").merge(
        attend, on="enrollment_id", how="left").merge(courses, on="course_id").merge(
            students, on="student_id")
    e["passed"] = e["final_score"].ge(60) & e["attendance_rate"].ge(.65)
    transcript = e[["enrollment_id", "student_id", "course_id", "final_score",
                    "attendance_rate", "passed"]].sort_values("enrollment_id").reset_index(drop=True)
    course = e.groupby(["course_id", "course_name"], as_index=False).agg(
        enrollments=("enrollment_id", "size"), mean_score=("final_score", "mean"),
        pass_rate=("passed", "mean"), mean_attendance_rate=("attendance_rate", "mean"))
    course = course.sort_values("course_id").reset_index(drop=True)
    student = e.groupby(["student_id", "program"], as_index=False).agg(
        enrollments=("enrollment_id", "size"), passed_courses=("passed", "sum"),
        mean_score=("final_score", "mean"), mean_attendance_rate=("attendance_rate", "mean"))
    student = student.sort_values("student_id").reset_index(drop=True)
    risk = e.loc[e["final_score"].lt(60) | e["attendance_rate"].lt(.65) | e["final_score"].isna(),
                 ["student_id", "enrollment_id", "course_id", "final_score", "attendance_rate"]]
    risk = risk.sort_values(["final_score", "attendance_rate", "enrollment_id"],
                            na_position="first").reset_index(drop=True)
    instructor = e.groupby("instructor_id", as_index=False).agg(
        courses=("course_id", "nunique"), enrollments=("enrollment_id", "size"),
        mean_score=("final_score", "mean"), pass_rate=("passed", "mean"))
    instructor = instructor.sort_values("instructor_id").reset_index(drop=True)
    return {"transcript": transcript, "course_summary": course,
            "student_summary": student, "at_risk": risk, "instructor_summary": instructor}


def _subscriptions():
    customers = _read("subscriptions", "customers.csv")
    plans = _read("subscriptions", "plans.csv")
    subscriptions = _read("subscriptions", "subscriptions.csv", ("started_at",))
    events = _read("subscriptions", "subscription_events.csv", ("event_at",))
    invoices = _read("subscriptions", "invoices.csv", ("issued_at",))
    payments = _read("subscriptions", "payments.csv", ("paid_at",))
    cutoff = pd.Timestamp("2026-04-01")
    events = events.loc[events["event_at"].lt(cutoff)].sort_values(["event_at", "event_id"])
    state = events.groupby("subscription_id").tail(1).set_index("subscription_id")["event"]
    subs = subscriptions.merge(plans, on="plan_id")
    subs["state"] = subs["subscription_id"].map(state).map(
        {"cancelled": "cancelled", "reactivated": "active"}).fillna("active")
    successful = payments.loc[(payments["result"].eq("success")) & payments["paid_at"].lt(cutoff)].copy()
    successful["net_amount"] = np.where(successful["kind"].eq("refund"),
                                        -successful["amount"], successful["amount"])
    paid = successful.groupby("invoice_id")["net_amount"].sum()
    ledger = invoices.merge(subs[["subscription_id", "customer_id", "plan_id"]], on="subscription_id")
    ledger = ledger.merge(plans[["plan_id", "plan_name"]], on="plan_id")
    ledger["collected"] = ledger["invoice_id"].map(paid).fillna(0)
    ledger["balance"] = ledger["amount_due"] - ledger["collected"]
    ledger["state"] = np.select([ledger["balance"].le(0), ledger["collected"].gt(0)],
                                ["paid", "partial"], default="unpaid")
    invoice_out = ledger[["invoice_id", "customer_id", "subscription_id", "plan_name",
                          "issued_at", "amount_due", "collected", "balance", "state"]].sort_values(
                              "invoice_id").reset_index(drop=True)
    accounts = customers[["customer_id", "segment", "region"]].copy()
    active = subs.loc[subs["state"].eq("active")].groupby("customer_id").agg(
        active_subscriptions=("subscription_id", "size"), mrr=("monthly_price", "sum"))
    accounts = accounts.merge(active, on="customer_id", how="left")
    accounts[["active_subscriptions", "mrr"]] = accounts[["active_subscriptions", "mrr"]].fillna(0)
    outstanding = ledger.groupby("customer_id")["balance"].sum()
    accounts["outstanding_balance"] = accounts["customer_id"].map(outstanding).fillna(0)
    accounts = accounts.sort_values("customer_id").reset_index(drop=True)
    ledger["month"] = ledger["issued_at"].dt.to_period("M").astype(str)
    plan_month = ledger.groupby(["month", "plan_name"], as_index=False).agg(
        invoices=("invoice_id", "size"), billed=("amount_due", "sum"),
        collected=("collected", "sum"), outstanding=("balance", "sum"),
        customers=("customer_id", "nunique"))
    plan_month = plan_month.sort_values(["month", "plan_name"]).reset_index(drop=True)
    subs["cohort"] = subs["started_at"].dt.to_period("M").astype(str)
    cohort = subs.groupby("cohort", as_index=False).agg(
        subscriptions=("subscription_id", "size"), active=("state", lambda x: int(x.eq("active").sum())))
    cohort["cancelled"] = cohort["subscriptions"] - cohort["active"]
    cohort["retention_rate"] = cohort["active"] / cohort["subscriptions"]
    cohort = cohort.sort_values("cohort").reset_index(drop=True)
    return {"invoice_ledger": invoice_out, "customer_accounts": accounts,
            "plan_month": plan_month, "cohort_retention": cohort}


def _bikes():
    trips = _read("bikes", "trips.csv", ("started_at", "ended_at"))
    stations = _read("bikes", "stations.csv")
    maintenance = _read("bikes", "maintenance.csv", ("started_at", "ended_at"))
    weather = _read("bikes", "weather_daily.csv", ("weather_at",))
    trips["duration_min"] = (trips["ended_at"] - trips["started_at"]).dt.total_seconds() / 60
    trips["date"] = trips["started_at"].dt.normalize()
    trips = trips.merge(stations[["station_id", "district"]].rename(
        columns={"station_id": "start_station", "district": "start_district"}), on="start_station")
    trips = trips.merge(stations[["station_id", "district"]].rename(
        columns={"station_id": "end_station", "district": "end_district"}), on="end_station")
    trips = trips.merge(weather.rename(columns={"weather_at": "date"}), on="date")
    overlap = []
    for trip in trips.itertuples(index=False):
        m = maintenance.loc[maintenance["bike_id"].eq(trip.bike_id)]
        overlap.append(bool(((m["started_at"] < trip.ended_at) & (m["ended_at"] > trip.started_at)).any()))
    trips["maintenance_overlap"] = overlap
    trip_out = trips[["trip_id", "bike_id", "start_station", "end_station", "started_at",
                      "duration_min", "start_district", "end_district", "rain_mm",
                      "temperature_c", "maintenance_overlap"]].sort_values("trip_id").reset_index(drop=True)
    out_count = trips.groupby("start_station").size().rename("departures")
    in_count = trips.groupby("end_station").size().rename("arrivals")
    avg = trips.groupby("start_station")["duration_min"].mean().rename("mean_trip_min")
    station = stations.rename(columns={"station_id": "start_station"}).set_index("start_station")
    station["departures"] = out_count
    station["arrivals"] = station.index.map(in_count).fillna(0).astype(int)
    station["net_flow"] = station["arrivals"] - station["departures"]
    station["mean_trip_min"] = station.index.map(avg)
    station = station.reset_index()[["start_station", "district", "capacity", "departures",
                                     "arrivals", "net_flow", "mean_trip_min"]].sort_values(
                                         "start_station").reset_index(drop=True)
    trips["month"] = trips["started_at"].dt.to_period("M").astype(str)
    district = trips.groupby(["month", "start_district"], as_index=False).agg(
        trips=("trip_id", "size"), mean_duration_min=("duration_min", "mean"),
        rainy_trip_share=("rain_mm", lambda s: s.ge(5).mean()))
    district = district.sort_values(["month", "start_district"]).reset_index(drop=True)
    bike = trips.groupby("bike_id", as_index=False).agg(
        trips=("trip_id", "size"), ride_minutes=("duration_min", "sum"),
        maintenance_overlap_trips=("maintenance_overlap", "sum"))
    maintenance["maintenance_hours"] = (maintenance["ended_at"] - maintenance["started_at"]).dt.total_seconds() / 3600
    hours = maintenance.groupby("bike_id")["maintenance_hours"].sum()
    bike["maintenance_hours"] = bike["bike_id"].map(hours).fillna(0)
    bike = bike.sort_values("bike_id").reset_index(drop=True)
    return {"trip_detail": trip_out, "station_summary": station,
            "district_month": district, "bike_utilization": bike}


_BUILDERS = {1: _clinic, 2: _delivery, 3: _university, 4: _subscriptions, 5: _bikes}

from tests_more_cases import MORE_BUILDERS
_BUILDERS.update(MORE_BUILDERS)

from tests_string_cases import STRING_BUILDERS


def _with_string_task(base_builder, key, string_builder):
    def build():
        expected = base_builder()
        expected[key] = string_builder()
        return expected
    return build


_BUILDERS = {
    number: _with_string_task(builder, *STRING_BUILDERS[number])
    for number, builder in _BUILDERS.items()
}


def _compare(actual, expected, path):
    if not isinstance(actual, dict):
        return f"передайте dict с таблицами ответов; неверный тип в {path}"
    missing = [key for key in expected if key not in actual]
    extra = [key for key in actual if key not in expected]
    if missing or extra:
        return f"{path}: не хватает таблиц {missing}; лишние ключи {extra}"
    for name, reference in expected.items():
        value = actual[name]
        if not isinstance(value, pd.DataFrame):
            return f"{name}: ожидается DataFrame"
        try:
            pd.testing.assert_frame_equal(value, reference, check_dtype=False, check_names=False,
                check_index_type=False, check_column_type=False, check_exact=False,
                check_like=False, rtol=1e-8, atol=1e-7)
        except AssertionError as error:
            line = str(error).splitlines()[0] if str(error).splitlines() else "таблицы отличаются"
            return f"{name}: {line}"
    return None


def test_task_N(number, ans):
    """Проверить все таблицы задачи 1–10. ans — словарь {имя: DataFrame}."""
    if number not in _BUILDERS:
        raise ValueError("Номер задачи должен быть от 1 до 10")
    expected = _BUILDERS[number]()
    error = _compare(ans, expected, f"Задача {number}")
    if error:
        print(f"❌ {error}")
        return False
    print(f"✅ Задача {number}: проверены все {len(expected)} таблицы.")
    return True
