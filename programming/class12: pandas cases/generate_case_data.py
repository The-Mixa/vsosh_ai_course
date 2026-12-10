"""Создаёт воспроизводимые CSV для комплексного урока Pandas."""

from datetime import datetime, timedelta
from pathlib import Path
import random

import pandas as pd


ROOT = Path(__file__).parent / "data"
ROOT.mkdir(parents=True, exist_ok=True)
R = random.Random(20261206)


def save(case, filename, records):
    folder = ROOT / case
    folder.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(folder / filename, index=False)


# 1. Клиника: записи, пациенты, врачи, события приёма.
patients = [dict(patient_id=i, birth_year=R.randint(1945, 2012),
                 district=R.choice(["North", "South", "East", "West"]))
            for i in range(1, 101)]
doctors = [dict(doctor_id=i, specialty=R.choice(["cardiology", "neurology", "therapy", "pediatrics"]),
                clinic_id=f"C{R.randint(1, 5):02d}") for i in range(1, 21)]
appointments, appointment_events = [], []
event_id = appointment_id = 1
for _ in range(520):
    scheduled = datetime(2026, 1, 1) + timedelta(days=R.randrange(89),
                                                 minutes=R.randrange(0, 600))
    appointment_id += 1
    appointments.append(dict(appointment_id=appointment_id, patient_id=R.randint(1, 100),
                             doctor_id=R.randint(1, 20), scheduled_at=scheduled,
                             booked_at=scheduled - timedelta(days=R.randint(1, 45))))
    kind = R.choices(["completed", "no_show", "cancelled", "open"], [64, 13, 12, 11])[0]
    if kind == "completed":
        arrived = scheduled + timedelta(minutes=R.randint(-20, 35))
        started = arrived + timedelta(minutes=R.randint(0, 50))
        finished = started + timedelta(minutes=R.randint(10, 70))
        for event, when in [("arrived", arrived), ("started", started), ("completed", finished)]:
            appointment_events.append(dict(event_id=event_id, appointment_id=appointment_id,
                                           event_at=when, event=event)); event_id += 1
    elif kind == "no_show":
        appointment_events.append(dict(event_id=event_id, appointment_id=appointment_id,
                                       event_at=scheduled + timedelta(minutes=20), event="no_show")); event_id += 1
    elif kind == "cancelled":
        appointment_events.append(dict(event_id=event_id, appointment_id=appointment_id,
                                       event_at=scheduled - timedelta(hours=R.randint(1, 72)), event="cancelled")); event_id += 1
    if appointment_id % 37 == 0:
        appointment_events.append(dict(event_id=event_id, appointment_id=appointment_id,
                                       event_at="2026-04-10 09:00:00", event="completed")); event_id += 1
R.shuffle(appointments); R.shuffle(appointment_events)
save("clinic", "patients.csv", patients)
save("clinic", "doctors.csv", doctors)
save("clinic", "appointments.csv", appointments)
save("clinic", "appointment_events.csv", appointment_events)


# 2. Доставка: заказы, отправления, сканы, пункты логистики.
depots = [dict(depot_id=f"H{i:02d}", city=city, region=region)
          for i, (city, region) in enumerate([
              ("Moscow", "Central"), ("Tver", "Central"), ("Kazan", "Volga"),
              ("Samara", "Volga"), ("Perm", "Ural"), ("Ekaterinburg", "Ural"),
              ("Novgorod", "North"), ("Pskov", "North")], 1)]
orders, parcels, scans = [], [], []
scan_id = parcel_id = 0
for order_id in range(1, 361):
    placed = datetime(2026, 2, 1) + timedelta(days=R.randrange(58), hours=R.randrange(0, 24))
    orders.append(dict(order_id=order_id, customer_id=R.randint(1, 130),
                       placed_at=placed, channel=R.choice(["web", "app", "store"])))
    for _ in range(R.choices([1, 2, 3], [72, 24, 4])[0]):
        parcel_id += 1
        origin, dest = R.sample(depots, 2)
        courier = f"K{R.randint(1, 12):02d}"
        promised = placed + timedelta(days=R.randint(1, 7))
        parcels.append(dict(parcel_id=parcel_id, order_id=order_id, courier_id=courier,
                            origin_depot=origin["depot_id"], dest_depot=dest["depot_id"],
                            promised_at=promised))
        status = R.choices(["delivered", "in_transit", "exception"], [73, 20, 7])[0]
        scans.append(dict(scan_id=scan_id, parcel_id=parcel_id, depot_id=origin["depot_id"],
                          scanned_at=placed + timedelta(hours=2), status="label_created")); scan_id += 1
        scans.append(dict(scan_id=scan_id, parcel_id=parcel_id, depot_id=origin["depot_id"],
                          scanned_at=placed + timedelta(hours=5), status="picked_up")); scan_id += 1
        if status == "delivered":
            delivered_at = promised + timedelta(hours=R.randint(-36, 48))
            scans.append(dict(scan_id=scan_id, parcel_id=parcel_id, depot_id=dest["depot_id"],
                              scanned_at=delivered_at, status="delivered")); scan_id += 1
        elif status == "in_transit":
            scans.append(dict(scan_id=scan_id, parcel_id=parcel_id, depot_id=dest["depot_id"],
                              scanned_at=placed + timedelta(days=R.randint(1, 5)), status="in_transit")); scan_id += 1
        else:
            when = placed + timedelta(days=R.randint(1, 4))
            scans.append(dict(scan_id=scan_id, parcel_id=parcel_id, depot_id=dest["depot_id"],
                              scanned_at=when, status="exception")); scan_id += 1
            if parcel_id % 3 == 0:
                scans.append(dict(scan_id=scan_id, parcel_id=parcel_id, depot_id=dest["depot_id"],
                                  scanned_at=when + timedelta(hours=4), status="in_transit")); scan_id += 1
R.shuffle(orders); R.shuffle(parcels); R.shuffle(scans)
save("delivery", "orders.csv", orders); save("delivery", "parcels.csv", parcels)
save("delivery", "scans.csv", scans); save("delivery", "depots.csv", depots)


# 3. Университет: студенты, курсы, зачисления, работы, посещения.
students = [dict(student_id=i, program=R.choice(["AI", "CS", "Math", "Physics"]),
                 year=R.choice([1, 2, 3, 4])) for i in range(1, 151)]
courses = [dict(course_id=i, course_name=f"Course {i:02d}", instructor_id=R.randint(1, 24),
                credits=R.choice([2, 3, 4, 5])) for i in range(1, 31)]
enrollments, assessments, attendance = [], [], []
enrollment_id = assessment_id = attendance_id = 0
for student in students:
    for course_id in R.sample(range(1, 31), R.randint(2, 5)):
        enrollment_id += 1
        enrollments.append(dict(enrollment_id=enrollment_id, student_id=student["student_id"],
                                course_id=course_id, term="2026-fall"))
        baseline = R.randint(35, 98)
        for assessment_type, weight in [("quiz", .2), ("midterm", .3), ("project", .5)]:
            assessment_id += 1
            score = max(0, min(100, baseline + R.randint(-25, 20)))
            if assessment_id % 53 == 0:
                score = None
            assessments.append(dict(assessment_id=assessment_id, enrollment_id=enrollment_id,
                                   assessment_type=assessment_type, score=score, weight=weight))
        for session in range(1, 11):
            attendance_id += 1
            attendance.append(dict(attendance_id=attendance_id, enrollment_id=enrollment_id,
                                   session=session, present=int(R.random() < R.uniform(.48, .99))))
R.shuffle(enrollments); R.shuffle(assessments); R.shuffle(attendance)
save("university", "students.csv", students); save("university", "courses.csv", courses)
save("university", "enrollments.csv", enrollments)
save("university", "assessments.csv", assessments); save("university", "attendance.csv", attendance)


# 4. Подписки: клиенты, тарифы, жизненный цикл, счета и платежи/возвраты.
customers = [dict(customer_id=i, segment=R.choice(["personal", "small_biz", "enterprise"]),
                  region=R.choice(["Central", "North", "South", "East"])) for i in range(1, 181)]
plans = [dict(plan_id=i, plan_name=name, monthly_price=price)
         for i, name, price in [(1, "Basic", 490), (2, "Plus", 990), (3, "Team", 2490), (4, "Pro", 4990)]]
subscriptions, sub_events, invoices, payments = [], [], [], []
subscription_id = invoice_id = payment_id = 0
for customer in customers:
    for _ in range(R.choices([1, 2], [88, 12])[0]):
        subscription_id += 1
        started = datetime(2025, 12, 1) + timedelta(days=R.randrange(90))
        plan_id = R.randint(1, 4)
        subscriptions.append(dict(subscription_id=subscription_id, customer_id=customer["customer_id"],
                                  plan_id=plan_id, started_at=started))
        lifecycle = R.choices(["active", "cancelled", "reactivated"], [67, 22, 11])[0]
        if lifecycle != "active":
            at = started + timedelta(days=R.randint(1, 89))
            sub_events.append(dict(event_id=len(sub_events)+1, subscription_id=subscription_id,
                                   event_at=at, event=lifecycle))
        for month_start in [datetime(2026, 1, 1), datetime(2026, 2, 1), datetime(2026, 3, 1)]:
            if month_start >= started.replace(day=1):
                invoice_id += 1
                due = plans[plan_id-1]["monthly_price"]
                invoices.append(dict(invoice_id=invoice_id, subscription_id=subscription_id,
                                     issued_at=month_start, amount_due=due))
                pay_fraction = R.choices([0, .5, 1], [15, 20, 65])[0]
                if pay_fraction:
                    payment_id += 1
                    payments.append(dict(payment_id=payment_id, invoice_id=invoice_id,
                                         paid_at=month_start + timedelta(days=R.randint(0, 20)),
                                         amount=round(due * pay_fraction, 2), kind="payment",
                                         result="success"))
                if pay_fraction == 1 and invoice_id % 9 == 0:
                    payment_id += 1
                    payments.append(dict(payment_id=payment_id, invoice_id=invoice_id,
                                         paid_at=month_start + timedelta(days=25),
                                         amount=round(due * .1, 2), kind="refund", result="success"))
                if pay_fraction == 0 and invoice_id % 4 == 0:
                    payment_id += 1
                    payments.append(dict(payment_id=payment_id, invoice_id=invoice_id,
                                         paid_at=month_start + timedelta(days=8),
                                         amount=due, kind="payment", result="failed"))
R.shuffle(subscriptions); R.shuffle(sub_events); R.shuffle(invoices); R.shuffle(payments)
save("subscriptions", "customers.csv", customers); save("subscriptions", "plans.csv", plans)
save("subscriptions", "subscriptions.csv", subscriptions)
save("subscriptions", "subscription_events.csv", sub_events)
save("subscriptions", "invoices.csv", invoices); save("subscriptions", "payments.csv", payments)


# 5. Велопрокат: поездки, станции, ремонты и погода по часам.
stations = [dict(station_id=i, district=R.choice(["Center", "Riverside", "Campus", "Park"]),
                 capacity=R.randint(12, 35)) for i in range(1, 25)]
trips, maintenance, weather = [], [], []
trip_id = 0
for day in range(1, 61):
    date = datetime(2026, 4, 1) + timedelta(days=day-1)
    weather.append(dict(weather_at=date, rain_mm=round(max(0, R.gauss(2.5, 3.5)), 1),
                        temperature_c=round(R.uniform(2, 24), 1),
                        wind_kmh=round(R.uniform(0, 35), 1)))
for _ in range(900):
    trip_id += 1
    start = datetime(2026, 4, 1) + timedelta(days=R.randrange(60), hours=R.randrange(6, 23),
                                           minutes=R.randrange(0, 60))
    duration = R.choices([R.randint(5, 50), R.randint(51, 160), R.randint(161, 250)], [72, 24, 4])[0]
    trips.append(dict(trip_id=trip_id, bike_id=f"B{R.randint(1, 140):03d}",
                      start_station=R.randint(1, 24), end_station=R.randint(1, 24),
                      started_at=start, ended_at=start + timedelta(minutes=duration),
                      rider_type=R.choice(["member", "casual"])))
for bike_num in range(1, 141):
    if bike_num % 3 == 0:
        for _ in range(R.randint(1, 3)):
            start = datetime(2026, 4, 1) + timedelta(days=R.randrange(60), hours=R.randrange(6, 20))
            maintenance.append(dict(maintenance_id=len(maintenance)+1, bike_id=f"B{bike_num:03d}",
                                   started_at=start, ended_at=start+timedelta(hours=R.randint(2, 36)),
                                   issue=R.choice(["brakes", "tire", "battery", "inspection"])))
R.shuffle(trips); R.shuffle(maintenance); R.shuffle(weather)
save("bikes", "trips.csv", trips); save("bikes", "stations.csv", stations)
save("bikes", "maintenance.csv", maintenance); save("bikes", "weather_daily.csv", weather)

print(f"Сгенерировано 5 датасетов в {ROOT}")
