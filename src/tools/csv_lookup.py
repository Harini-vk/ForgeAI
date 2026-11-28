
import csv
from pathlib import Path


MAX_RESULTS = 20


def lookup_csv(
    document_dir: str,
    filename: str,
    column: str,
    value: str
) -> dict:

    root = Path(document_dir).resolve()

    if not root.is_dir():
        raise ValueError("Document directory does not exist.")

    file_path = (root / filename).resolve()

    # Prevent access outside the knowledge base.
    if not file_path.is_relative_to(root):
        raise ValueError("Access outside knowledge base is forbidden.")

    if file_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    if not file_path.is_file():
        raise ValueError("CSV file does not exist.")

    if not column.strip() or not value.strip():
        raise ValueError("Column and value cannot be empty.")

    matches = []
    total_matches = 0

    with file_path.open(
        mode="r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("CSV has no column headers.")

        if column not in reader.fieldnames:
            raise ValueError(
                f"Unknown column: {column}. "
                f"Available columns: {reader.fieldnames}"
            )

        for row_number, row in enumerate(reader, start=1):

            cell_value = row.get(column) or ""

            if cell_value.strip().casefold() == value.strip().casefold():

                total_matches += 1

                if len(matches) < MAX_RESULTS:

                    matches.append({
                        "row": row_number,
                        "data": row
                    })

    return {
        "source": file_path.relative_to(root).as_posix(),
        "column": column,
        "value": value,
        "total_matches": total_matches,
        "truncated": total_matches > MAX_RESULTS,
        "matches": matches
    }
