"""Проверочные таблицы для упражнений со строковым аксессором Series.str."""

from pathlib import Path

import pandas as pd


DATA = Path(__file__).parent / "data"
CUTOFF = pd.Timestamp("2026-04-01")


def read(case, name, dates=()):
    return pd.read_csv(DATA / case / f"{name}.csv", parse_dates=list(dates))


def specialty_index():
    doctors = read("clinic", "doctors")
    result = doctors.loc[doctors.specialty.str.contains("ology", case=False)].copy()
    result["specialty_label"] = result.specialty.str.title()
    result["clinic_number"] = result.clinic_id.str.extract(r"C(\d+)")[0].astype(int)
    return result[["doctor_id", "specialty_label", "clinic_number"]].sort_values(
        "doctor_id").reset_index(drop=True)


def depot_labels():
    depots = read("delivery", "depots")
    result = depots[["depot_id", "city"]].copy()
    result["city_code"] = depots.city.str[:3].str.upper()
    result["is_north"] = depots.region.str.contains("North", case=False)
    return result.sort_values("depot_id").reset_index(drop=True)


def course_codes():
    courses = read("university", "courses")
    result = courses[["course_id", "course_name"]].copy()
    result["course_number"] = courses.course_name.str.split().str[1].astype(int)
    result["course_slug"] = courses.course_name.str.replace(" ", "-", regex=False).str.lower()
    return result.sort_values("course_id").reset_index(drop=True)


def segment_regions():
    customers = read("subscriptions", "customers")
    customers["segment_label"] = customers.segment.str.replace("_", " ", regex=False).str.title()
    customers["region_code"] = customers.region.str[:3].str.upper()
    result = customers.groupby(["segment_label", "region_code"], as_index=False).agg(
        customers=("customer_id", "size"))
    return result.sort_values(["segment_label", "region_code"]).reset_index(drop=True)


def repair_queue():
    maintenance = read("bikes", "maintenance", ["started_at", "ended_at"])
    result = maintenance.loc[maintenance.issue.str.contains(r"brakes|tire", case=False)].copy()
    result["issue_label"] = result.issue.str.capitalize()
    result["duration_hours"] = (result.ended_at - result.started_at).dt.total_seconds() / 3600
    return result[["maintenance_id", "bike_id", "issue_label", "duration_hours"]].sort_values(
        "maintenance_id").reset_index(drop=True)


def district_patients():
    patients = read("clinic", "patients")
    selected = patients.loc[patients.district.str.startswith(("N", "S"))].copy()
    selected["district_code"] = selected.district.str[:1].str.upper()
    result = selected.groupby(["district", "district_code"], as_index=False).agg(
        patients=("patient_id", "size"), mean_birth_year=("birth_year", "mean"))
    return result.sort_values("district").reset_index(drop=True)


def route_codes():
    parcels = read("delivery", "parcels")
    depots = read("delivery", "depots")
    scans = read("delivery", "scans", ["scanned_at"])
    delivered = scans.loc[scans.scanned_at.lt(CUTOFF) & scans.status.eq("delivered"),
                          "parcel_id"].unique()
    origin = depots[["depot_id", "city"]].rename(columns={"depot_id": "origin_depot", "city": "origin_city"})
    dest = depots[["depot_id", "city"]].rename(columns={"depot_id": "dest_depot", "city": "dest_city"})
    p = parcels.merge(origin, on="origin_depot").merge(dest, on="dest_depot")
    p["route_code"] = p.origin_city.str[:3].str.upper() + "-" + p.dest_city.str[:3].str.upper()
    p["delivered"] = p.parcel_id.isin(delivered)
    result = p.groupby("route_code", as_index=False).agg(
        parcels=("parcel_id", "size"), delivered=("delivered", "sum"))
    return result.sort_values(["parcels", "route_code"], ascending=[False, True]).reset_index(drop=True)


def tech_programs():
    students = read("university", "students")
    selected = students.loc[students.program.str.fullmatch(r"AI|CS")].copy()
    selected["first_year"] = selected.year.eq(1)
    result = selected.groupby("program", as_index=False).agg(
        students=("student_id", "size"), first_year_students=("first_year", "sum"))
    return result.sort_values("program").reset_index(drop=True)


def segment_slugs():
    customers = read("subscriptions", "customers")
    customers["segment_slug"] = customers.segment.str.replace("_", "-", regex=False).str.lower()
    customers["region_slug"] = customers.region.str.lower()
    result = customers.groupby(["segment_slug", "region_slug"], as_index=False).agg(
        customers=("customer_id", "size"))
    return result.sort_values(["segment_slug", "region_slug"]).reset_index(drop=True)


def station_codes():
    stations = read("bikes", "stations")
    result = stations[["station_id", "district", "capacity"]].copy()
    result["station_code"] = stations.district.str[:3].str.upper() + "-" + stations.station_id.astype(str).str.zfill(2)
    return result[["station_id", "district", "station_code", "capacity"]].sort_values(
        "station_id").reset_index(drop=True)


STRING_BUILDERS = {
    1: ("specialty_index", specialty_index),
    2: ("depot_labels", depot_labels),
    3: ("course_codes", course_codes),
    4: ("segment_regions", segment_regions),
    5: ("repair_queue", repair_queue),
    6: ("district_patients", district_patients),
    7: ("route_codes", route_codes),
    8: ("tech_programs", tech_programs),
    9: ("segment_slugs", segment_slugs),
    10: ("station_codes", station_codes),
}
