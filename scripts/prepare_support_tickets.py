import csv
import re
from collections import Counter
from pathlib import Path


SOURCE_CSV = Path("data/raw/customer_support_tickets.csv")
OUTPUT_CSV = Path("data/processed/support_tickets_classification.csv")
SOURCE_URL = (
    "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets"
)
SOURCE_LICENSE = "CC-BY-NC-4.0"


def normalize_text(value: str) -> str:
    text = (value or "").replace("\\r", " ").replace("\\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found: {SOURCE_CSV}. Download it from {SOURCE_URL}"
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    category_counts: Counter[str] = Counter()
    written = 0

    with SOURCE_CSV.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"subject", "body", "queue", "language"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=["ticket", "category", "priority", "ticket_type"],
            )
            writer.writeheader()

            for row in reader:
                if (row["language"] or "").strip().lower() != "en":
                    continue

                category = normalize_text(row["queue"])
                subject = normalize_text(row["subject"])
                body = normalize_text(row["body"])
                ticket = normalize_text(f"{subject}. {body}")

                if not category or not ticket or ticket in seen:
                    continue

                seen.add(ticket)
                category_counts[category] += 1
                written += 1
                writer.writerow(
                    {
                        "ticket": ticket,
                        "category": category,
                        "priority": normalize_text(row["priority"]),
                        "ticket_type": normalize_text(row["type"]),
                    }
                )

    print(f"source={SOURCE_URL}")
    print(f"license={SOURCE_LICENSE}")
    print(f"output={OUTPUT_CSV}")
    print(f"rows={written}")
    for category, count in category_counts.most_common():
        print(f"{category}: {count}")


if __name__ == "__main__":
    main()
