
import csv

from pathlib import Path

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet


ROOT = Path(__file__).resolve().parents[1]

HR_DIR = ROOT / "sampledocs" / "demo_hr"

PROCUREMENT_DIR = ROOT / "sampledocs" / "demo_procurement"


def create_pdf(path, title, sections):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    styles = getSampleStyleSheet()

    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(
            "Synthetic company document — demonstration only.",
            styles["Normal"]
        ),
        Spacer(1, 20)
    ]

    for heading, content in sections:

        story.append(
            Paragraph(
                heading,
                styles["Heading2"]
            )
        )

        story.append(
            Paragraph(
                content,
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 12))

    document = SimpleDocTemplate(str(path))

    document.build(story)

    print("Created:", path)


def generate_hr_documents():

    create_pdf(
        HR_DIR / "leave_policy.pdf",
        "HR Leave Policy",
        [
            (
                "Annual Leave",
                "Full-time employees receive 20 days "
                "of paid annual leave per calendar year."
            ),
            (
                "Sick Leave",
                "Employees receive 12 days of paid sick "
                "leave per calendar year. A medical "
                "certificate is required for absences "
                "exceeding three consecutive working days."
            ),
            (
                "Leave Carry Forward",
                "A maximum of five unused annual leave "
                "days may be carried into the next year."
            ),
            (
                "Leave Approval",
                "Annual leave requests must be submitted "
                "at least seven calendar days in advance "
                "and approved by the reporting manager."
            ),
            (
                "Probation Leave",
                "Employees on probation may take paid "
                "sick leave but cannot take paid annual "
                "leave until probation is completed."
            )
        ]
    )

    create_pdf(
        HR_DIR / "employment_policy.pdf",
        "Employment Policy",
        [
            (
                "Probation",
                "All new full-time employees must complete "
                "a six-month probation period."
            ),
            (
                "Probation Extension",
                "The reporting manager may recommend a "
                "probation extension of up to three months."
            ),
            (
                "Working Hours",
                "Standard working hours are 9 AM to 6 PM, "
                "Monday through Friday, including a "
                "one-hour lunch break."
            ),
            (
                "Notice Period",
                "Confirmed employees must provide "
                "60 calendar days of notice. Employees "
                "on probation must provide 15 calendar "
                "days of notice."
            ),
            (
                "Remote Work",
                "Confirmed employees may work remotely "
                "up to two days per week with manager approval."
            )
        ]
    )

    create_pdf(
        HR_DIR / "benefits_policy.pdf",
        "Employee Benefits Policy",
        [
            (
                "Health Insurance",
                "Full-time employees receive health insurance "
                "coverage of INR 500000 per year from "
                "their first day of employment."
            ),
            (
                "Learning Allowance",
                "Confirmed employees receive an annual "
                "learning allowance of INR 15000."
            ),
            (
                "Meal Allowance",
                "Employees working from the office receive "
                "a meal allowance of INR 150 per working day."
            ),
            (
                "Performance Reviews",
                "Performance reviews take place twice "
                "a year, in June and December."
            ),
            (
                "Travel Reimbursement",
                "Approved business travel expenses must "
                "be submitted within 30 calendar days "
                "of completing the trip."
            )
        ]
    )


def generate_procurement_documents():

    PROCUREMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    catalogue = PROCUREMENT_DIR / "catalogue.csv"

    with catalogue.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "product_id",
            "product_name",
            "unit_price",
            "currency",
            "supplier_id",
            "stock"
        ])

        writer.writerows([
            ["P001", "Oil Filter", 450, "INR", "S001", 120],
            ["P002", "Fuel Pump", 1200, "INR", "S001", 45],
            ["P003", "Pressure Valve", 800, "INR", "S002", 80],
            ["P004", "Hydraulic Hose", 650, "INR", "S002", 60],
            ["P005", "Air Filter", 350, "INR", "S001", 150],
            ["P006", "Temperature Sensor", 950, "INR", "S003", 30],
            ["P007", "Bearing Assembly", 1800, "INR", "S003", 25],
            ["P008", "Drive Belt", 550, "INR", "S002", 100]
        ])

    print("Created:", catalogue)

    create_pdf(
        PROCUREMENT_DIR / "supplier_alpha.pdf",
        "Alpha Industrial Supplies",
        [
            (
                "Supplier Identification",
                "Supplier ID: S001. Alpha Industrial "
                "Supplies provides filters and fuel pumps."
            ),
            (
                "Delivery",
                "Standard delivery takes five working days."
            ),
            (
                "Payment Terms",
                "Payment is due within 30 calendar days "
                "of the invoice date."
            ),
            (
                "Warranty",
                "All products include a 12-month warranty."
            )
        ]
    )

    create_pdf(
        PROCUREMENT_DIR / "supplier_beta.pdf",
        "Beta Engineering Components",
        [
            (
                "Supplier Identification",
                "Supplier ID: S002. Beta Engineering "
                "Components provides valves, hoses and belts."
            ),
            (
                "Delivery",
                "Standard delivery takes seven working days."
            ),
            (
                "Payment Terms",
                "Payment is due within 45 calendar days "
                "of the invoice date."
            ),
            (
                "Warranty",
                "All products include an 18-month warranty."
            )
        ]
    )

    create_pdf(
        PROCUREMENT_DIR / "supplier_gamma.pdf",
        "Gamma Precision Systems",
        [
            (
                "Supplier Identification",
                "Supplier ID: S003. Gamma Precision Systems "
                "provides sensors and bearing assemblies."
            ),
            (
                "Delivery",
                "Standard delivery takes ten working days."
            ),
            (
                "Payment Terms",
                "Payment is due within 15 calendar days "
                "of the invoice date."
            ),
            (
                "Warranty",
                "All products include a 24-month warranty."
            )
        ]
    )

    create_pdf(
        PROCUREMENT_DIR / "purchase_policy.pdf",
        "Procurement Policy",
        [
            (
                "Approval Threshold",
                "Purchase orders exceeding INR 50000 "
                "require procurement manager approval."
            ),
            (
                "Shipping",
                "Shipping is free for orders valued at "
                "INR 10000 or more. Orders below INR 10000 "
                "incur an INR 500 shipping charge."
            ),
            (
                "Returns",
                "Damaged products must be reported within "
                "seven calendar days of delivery."
            ),
            (
                "Quotation Validity",
                "Purchase quotations remain valid for "
                "30 calendar days."
            ),
            (
                "Pricing",
                "Catalogue prices exclude taxes and shipping. "
                "No tax rate is specified in this policy."
            )
        ]
    )


if __name__ == "__main__":

    generate_hr_documents()

    generate_procurement_documents()

    print("\nAll demonstration documents generated.")
