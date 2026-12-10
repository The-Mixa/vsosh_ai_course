"""Эталонные таблицы для дополнительных практических кейсов 6–10."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).parent / "data"
CUTOFF = pd.Timestamp("2026-04-01")


def read(case, name, dates=()):
    return pd.read_csv(DATA / case / f"{name}.csv", parse_dates=list(dates))


def clinic_journey():
    patients = read("clinic", "patients")
    doctors = read("clinic", "doctors")
    ap = read("clinic", "appointments", ["scheduled_at", "booked_at"])
    events = read("clinic", "appointment_events", ["event_at"])
    terminal = events.loc[events.event_at.lt(CUTOFF) & events.event.isin(
        ["completed", "no_show", "cancelled"])]
    terminal = terminal.sort_values(["event_at", "event_id"]).groupby(
        "appointment_id").tail(1).set_index("appointment_id")["event"]
    ap["state"] = ap.appointment_id.map(terminal).fillna("open")
    ap = ap.merge(doctors, on="doctor_id").merge(patients, on="patient_id")
    ap = ap.sort_values(["patient_id", "scheduled_at", "appointment_id"]).reset_index(drop=True)
    by_patient = ap.groupby("patient_id", sort=False)
    ap["previous_appointment_at"] = by_patient.scheduled_at.shift()
    ap["previous_doctor_id"] = by_patient.doctor_id.shift()
    ap["previous_state"] = by_patient.state.shift()
    ap["days_since_previous"] = (
        ap.scheduled_at - ap.previous_appointment_at).dt.total_seconds() / 86400
    ap["visit_number"] = by_patient.cumcount() + 1
    ap["changed_doctor"] = ap.previous_doctor_id.notna() & ap.doctor_id.ne(ap.previous_doctor_id)
    ap["returned_30d"] = ap.previous_state.eq("completed") & ap.days_since_previous.le(30)
    path = ap[["appointment_id", "patient_id", "scheduled_at", "state",
               "previous_appointment_at", "days_since_previous", "visit_number",
               "changed_doctor"]].copy()
    summary = ap.groupby(["patient_id", "district"], as_index=False).agg(
        appointments=("appointment_id", "size"),
        completed=("state", lambda x: x.eq("completed").sum()),
        no_shows=("state", lambda x: x.eq("no_show").sum()),
        distinct_doctors=("doctor_id", "nunique"),
        mean_days_between_visits=("days_since_previous", "mean"),
        returns_30d=("returned_30d", "sum"))
    summary = summary.sort_values("patient_id").reset_index(drop=True)
    transfers = ap.loc[ap.changed_doctor].groupby(
        ["previous_doctor_id", "doctor_id"], as_index=False).agg(
            patients=("patient_id", "nunique"), transitions=("appointment_id", "size"))
    transfers = transfers.rename(columns={"previous_doctor_id": "from_doctor_id",
                                          "doctor_id": "to_doctor_id"})
    transfers["from_doctor_id"] = transfers.from_doctor_id.astype(int)
    transfers = transfers.sort_values(["transitions", "from_doctor_id", "to_doctor_id"],
                                      ascending=[False, True, True]).reset_index(drop=True)
    ap["week"] = (ap.scheduled_at - pd.to_timedelta(ap.scheduled_at.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    ap["booking_lead_days"] = (ap.scheduled_at - ap.booked_at).dt.total_seconds() / 86400
    weekly = ap.groupby(["clinic_id", "week"], as_index=False).agg(
        appointments=("appointment_id", "size"),
        completed=("state", lambda x: x.eq("completed").sum()),
        mean_booking_lead_days=("booking_lead_days", "mean"))
    weekly["completion_rate"] = weekly.completed / weekly.appointments
    weekly = weekly[["clinic_id", "week", "appointments", "completed",
                     "completion_rate", "mean_booking_lead_days"]].sort_values(
                         ["clinic_id", "week"]).reset_index(drop=True)
    return {"patient_path": path, "patient_summary": summary,
            "doctor_transfers": transfers, "clinic_week": weekly}


def delivery_control():
    orders = read("delivery", "orders", ["placed_at"])
    parcels = read("delivery", "parcels", ["promised_at"])
    scans = read("delivery", "scans", ["scanned_at"])
    depots = read("delivery", "depots")
    scans = scans.loc[scans.scanned_at.lt(CUTOFF)].sort_values(["scanned_at", "scan_id"])
    last_status = scans.groupby("parcel_id").tail(1).set_index("parcel_id").status
    delivered = scans.loc[scans.status.eq("delivered")].groupby("parcel_id").scanned_at.min()
    exceptions = scans.loc[scans.status.eq("exception")].groupby("parcel_id").scanned_at.min()
    p = parcels.merge(orders, on="order_id")
    p["delivered_at"] = p.parcel_id.map(delivered)
    p["late"] = p.delivered_at.gt(p.promised_at)
    p["had_exception"] = p.parcel_id.isin(exceptions.index)
    o = p.groupby(["order_id", "customer_id", "placed_at"], as_index=False).agg(
        parcels=("parcel_id", "size"), delivered_parcels=("delivered_at", "count"),
        exception_parcels=("had_exception", "sum"), late_parcels=("late", "sum"),
        completed_at=("delivered_at", "max"))
    o["all_delivered"] = o.parcels.eq(o.delivered_parcels)
    o.loc[~o.all_delivered, "completed_at"] = pd.NaT
    o["hours_to_complete"] = (o.completed_at - o.placed_at).dt.total_seconds() / 3600
    order_out = o[["order_id", "customer_id", "parcels", "delivered_parcels",
                   "exception_parcels", "late_parcels", "all_delivered", "completed_at",
                   "hours_to_complete"]].sort_values("order_id").reset_index(drop=True)
    customer = o.groupby("customer_id", as_index=False).agg(
        orders=("order_id", "size"), completed_orders=("all_delivered", "sum"),
        parcels=("parcels", "sum"), late_parcels=("late_parcels", "sum"))
    customer["completion_rate"] = customer.completed_orders / customer.orders
    customer = customer.sort_values("customer_id").reset_index(drop=True)
    recovery_rows = []
    for parcel_id, first in exceptions.items():
        later = scans.loc[scans.parcel_id.eq(parcel_id) & scans.scanned_at.gt(first)
                          & scans.status.isin(["in_transit", "delivered"]), "scanned_at"]
        recovered_at = later.min() if len(later) else pd.NaT
        recovery_rows.append((parcel_id, first, recovered_at, pd.notna(recovered_at),
                              (recovered_at - first).total_seconds() / 3600 if pd.notna(recovered_at) else np.nan,
                              last_status.loc[parcel_id]))
    recovery = pd.DataFrame(recovery_rows, columns=["parcel_id", "first_exception_at",
                            "recovered_at", "recovered", "recovery_hours", "final_status"])
    recovery = recovery.sort_values("parcel_id").reset_index(drop=True)
    origin = p.groupby("origin_depot").size()
    dest = p.groupby("dest_depot").size()
    incoming_delivered = p.loc[p.delivered_at.notna()].groupby("dest_depot").size()
    depot = depots[["depot_id", "city"]].copy()
    depot["outgoing_parcels"] = depot.depot_id.map(origin).fillna(0).astype(int)
    depot["incoming_parcels"] = depot.depot_id.map(dest).fillna(0).astype(int)
    depot["delivered_incoming"] = depot.depot_id.map(incoming_delivered).fillna(0).astype(int)
    depot["net_flow"] = depot.incoming_parcels - depot.outgoing_parcels
    depot = depot.sort_values("depot_id").reset_index(drop=True)
    return {"order_completion": order_out, "customer_delivery": customer,
            "exception_recovery": recovery, "depot_flow": depot}


def university_leaderboard():
    students = read("university", "students")
    courses = read("university", "courses")
    enrollments = read("university", "enrollments")
    assessments = read("university", "assessments")
    attendance = read("university", "attendance")
    valid = assessments.loc[assessments.score.notna()].copy()
    valid["weighted"] = valid.score * valid.weight
    scores = valid.groupby("enrollment_id").agg(weighted=("weighted", "sum"),
                                                  total_weight=("weight", "sum"))
    scores["final_score"] = scores.weighted / scores.total_weight
    attend = attendance.groupby("enrollment_id").present.mean()
    e = enrollments.merge(courses, on="course_id").merge(students, on="student_id")
    e["final_score"] = e.enrollment_id.map(scores.final_score)
    e["attendance_rate"] = e.enrollment_id.map(attend)
    e["passed"] = e.final_score.ge(60) & e.attendance_rate.ge(.65)
    e = e.sort_values(["course_id", "final_score", "enrollment_id"],
                      ascending=[True, False, True], na_position="last").reset_index(drop=True)
    e["course_rank"] = e.groupby("course_id").cumcount() + 1
    ranked = e[["course_id", "enrollment_id", "student_id", "final_score",
                "attendance_rate", "course_rank"]].copy()
    e["earned_credits"] = np.where(e.passed, e.credits, 0)
    e["weighted_score"] = e.final_score * e.credits
    load = e.groupby(["student_id", "program"], as_index=False).agg(
        credits_attempted=("credits", "sum"), credits_earned=("earned_credits", "sum"),
        scored_credits=("credits", lambda x: x[e.loc[x.index, "final_score"].notna()].sum()),
        weighted_score=("weighted_score", "sum"), pass_rate=("passed", "mean"))
    load["credit_weighted_score"] = load.weighted_score / load.scored_credits.replace(0, np.nan)
    load = load[["student_id", "program", "credits_attempted", "credits_earned",
                 "credit_weighted_score", "pass_rate"]].sort_values("student_id").reset_index(drop=True)
    pivot = assessments.pivot(index="enrollment_id", columns="assessment_type", values="score")
    progress = enrollments[["enrollment_id"]].merge(pivot.reset_index(), on="enrollment_id", how="left")
    progress["project_minus_quiz"] = progress.project - progress.quiz
    progress["improved"] = progress.project_minus_quiz.gt(0)
    progress = progress.rename(columns={"quiz": "quiz_score", "midterm": "midterm_score",
                                        "project": "project_score"})
    progress = progress[["enrollment_id", "quiz_score", "midterm_score", "project_score",
                         "project_minus_quiz", "improved"]].sort_values("enrollment_id").reset_index(drop=True)
    top = e.loc[e.course_rank.le(3), ["course_id", "course_name", "course_rank",
                                      "enrollment_id", "student_id", "final_score"]].reset_index(drop=True)
    return {"ranked_enrollments": ranked, "student_load": load,
            "assessment_progress": progress, "course_top3": top}


def subscription_collections():
    customers = read("subscriptions", "customers")
    plans = read("subscriptions", "plans")
    subs = read("subscriptions", "subscriptions", ["started_at"])
    events = read("subscriptions", "subscription_events", ["event_at"])
    invoices = read("subscriptions", "invoices", ["issued_at"])
    payments = read("subscriptions", "payments", ["paid_at"])
    events = events.loc[events.event_at.lt(CUTOFF)].sort_values(["event_at", "event_id"])
    last = events.groupby("subscription_id").tail(1).set_index("subscription_id").event
    subs["active"] = ~subs.subscription_id.map(last).eq("cancelled")
    active = subs.loc[subs.active].merge(plans, on="plan_id").groupby("customer_id").agg(
        active_subscriptions=("subscription_id", "size"), mrr=("monthly_price", "sum"))
    paid = payments.loc[payments.paid_at.lt(CUTOFF) & payments.result.eq("success")].copy()
    paid["net_amount"] = np.where(paid.kind.eq("refund"), -paid.amount, paid.amount)
    payment_agg = paid.groupby("invoice_id").agg(
        first_success_at=("paid_at", "min"), successful_payments=("kind", lambda x: x.eq("payment").sum()),
        refunds=("kind", lambda x: x.eq("refund").sum()), net_paid=("net_amount", "sum"))
    ledger = invoices.merge(subs[["subscription_id", "customer_id", "plan_id"]], on="subscription_id")
    ledger = ledger.merge(plans[["plan_id", "plan_name"]], on="plan_id")
    ledger = ledger.merge(payment_agg, on="invoice_id", how="left")
    ledger[["successful_payments", "refunds", "net_paid"]] = ledger[[
        "successful_payments", "refunds", "net_paid"]].fillna(0)
    ledger["balance"] = ledger.amount_due - ledger.net_paid
    ledger["days_open"] = (CUTOFF - ledger.issued_at).dt.days
    ledger["aging_bucket"] = np.select(
        [ledger.balance.le(0), ledger.days_open.le(30), ledger.days_open.le(60)],
        ["paid", "0_30", "31_60"], default="61_plus")
    aging = ledger[["invoice_id", "customer_id", "plan_name", "issued_at", "amount_due",
                    "net_paid", "balance", "days_open", "aging_bucket"]].rename(
                        columns={"amount_due": "billed", "net_paid": "collected"})
    aging = aging.sort_values("invoice_id").reset_index(drop=True)
    customer = ledger.loc[ledger.balance.gt(0)].groupby("customer_id").agg(
        outstanding=("balance", "sum"), overdue_invoices=("invoice_id", "size"),
        oldest_unpaid_at=("issued_at", "min"))
    queue = customers.merge(customer, on="customer_id", how="inner").merge(active,
                            on="customer_id", how="left")
    queue[["active_subscriptions", "mrr"]] = queue[["active_subscriptions", "mrr"]].fillna(0)
    queue = queue[["customer_id", "segment", "region", "outstanding", "overdue_invoices",
                   "oldest_unpaid_at", "active_subscriptions", "mrr"]].sort_values(
                       ["outstanding", "oldest_unpaid_at", "customer_id"],
                       ascending=[False, True, True]).reset_index(drop=True)
    plan = ledger.groupby("plan_name", as_index=False).agg(
        billed=("amount_due", "sum"), collected=("net_paid", "sum"),
        outstanding=("balance", "sum"), paid_invoices=("balance", lambda x: x.le(0).sum()))
    plan["collection_rate"] = plan.collected / plan.billed
    plan = plan.sort_values("plan_name").reset_index(drop=True)
    timing = ledger[["invoice_id", "first_success_at", "successful_payments", "refunds",
                     "net_paid"]].copy()
    timing["days_to_first_payment"] = (timing.first_success_at - ledger.issued_at).dt.total_seconds() / 86400
    timing = timing[["invoice_id", "first_success_at", "days_to_first_payment",
                     "successful_payments", "refunds", "net_paid"]].sort_values(
                         "invoice_id").reset_index(drop=True)
    return {"invoice_aging": aging, "collection_queue": queue,
            "plan_collection": plan, "payment_timing": timing}


def bike_balance():
    trips = read("bikes", "trips", ["started_at", "ended_at"])
    stations = read("bikes", "stations")
    weather = read("bikes", "weather_daily", ["weather_at"])
    trips["date"] = trips.started_at.dt.normalize()
    trips["duration_min"] = (trips.ended_at - trips.started_at).dt.total_seconds() / 60
    days = weather[["weather_at", "rain_mm"]].rename(columns={"weather_at": "date"})
    grid = stations[["station_id", "district"]].merge(days, how="cross")
    departures = trips.groupby(["start_station", "date"]).size()
    arrivals = trips.groupby(["end_station", "date"]).size()
    grid["departures"] = pd.MultiIndex.from_frame(grid[["station_id", "date"]]).map(departures).fillna(0).astype(int)
    grid["arrivals"] = pd.MultiIndex.from_frame(grid[["station_id", "date"]]).map(arrivals).fillna(0).astype(int)
    grid["net_flow"] = grid.arrivals - grid.departures
    grid = grid.sort_values(["station_id", "date"]).reset_index(drop=True)
    grid["cumulative_net"] = grid.groupby("station_id").net_flow.cumsum()
    station_day = grid[["station_id", "date", "district", "rain_mm", "departures",
                        "arrivals", "net_flow", "cumulative_net"]].copy()
    district_day = grid.groupby(["district", "date"], as_index=False).agg(
        departures=("departures", "sum"), arrivals=("arrivals", "sum"),
        net_flow=("net_flow", "sum"))
    district_day = district_day.sort_values(["district", "date"]).reset_index(drop=True)
    route = trips.groupby(["start_station", "end_station"], as_index=False).agg(
        trips=("trip_id", "size"), mean_duration_min=("duration_min", "mean"))
    route = route.sort_values(["start_station", "trips", "end_station"],
                              ascending=[True, False, True]).reset_index(drop=True)
    route["rank"] = route.groupby("start_station").cumcount() + 1
    route = route.loc[route["rank"].le(3), ["start_station", "end_station", "trips",
                                                "mean_duration_min", "rank"]].reset_index(drop=True)
    bike = trips.groupby("bike_id", as_index=False).agg(
        trips=("trip_id", "size"), members=("rider_type", lambda x: x.eq("member").sum()),
        casual=("rider_type", lambda x: x.eq("casual").sum()),
        mean_duration_min=("duration_min", "mean"))
    bike["member_share"] = bike.members / bike.trips
    bike = bike[["bike_id", "trips", "members", "casual", "member_share",
                 "mean_duration_min"]].sort_values("bike_id").reset_index(drop=True)
    return {"station_day": station_day, "district_day": district_day,
            "route_top3": route, "bike_riders": bike}


MORE_BUILDERS = {
    6: clinic_journey,
    7: delivery_control,
    8: university_leaderboard,
    9: subscription_collections,
    10: bike_balance,
}
