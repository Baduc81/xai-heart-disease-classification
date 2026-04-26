from pathlib import Path
import shutil

import kagglehub


def main() -> None:
	"""Download the dataset and save it under backend/data/raw_data."""
	raw_data_dir = Path(__file__).resolve().parent / "raw_data"
	raw_data_dir.mkdir(parents=True, exist_ok=True)

	# Download latest version
	dataset_path = Path(kagglehub.dataset_download("aiaiaidavid/cardio-data-dv13032020"))

	csv_candidates = list(dataset_path.rglob("*.csv"))
	if not csv_candidates:
		raise FileNotFoundError(f"No CSV file found in downloaded dataset: {dataset_path}")

	source_csv = csv_candidates[0]
	target_csv = raw_data_dir / "cardiovascular_diseases.csv"
	shutil.copy2(source_csv, target_csv)

	print(f"Dataset downloaded from: {dataset_path}")
	print(f"CSV copied to: {target_csv}")


if __name__ == "__main__":
	main()