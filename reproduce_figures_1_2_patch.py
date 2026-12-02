"""Patch reproduce_figures_1_2.py for German Credit one-hot gender columns."""

from pathlib import Path

path = Path("reproduce_figures_1_2.py")
source = path.read_text(encoding="utf-8")
source = source.replace(
    '        candidates += [c for c in frame.columns if "personal" in c.lower() and "sex" in c.lower()]',
    '        one_hot = [c for c in frame.columns if c.lower().startswith("personal-status-sex_")]\n'
    '        if one_hot:\n'
    '            return "__german_personal_status_sex_one_hot__"',
)
source = source.replace('DATASETS = ["german", "adult"]', 'DATASETS = ["german"]')
source = source.replace(
    '\ndef female_mask(values: pd.Series, dataset: str, female_value: str | None) -> np.ndarray:',
    '\ndef get_female_mask(frame: pd.DataFrame, column: str, dataset: str, female_value: str | None) -> np.ndarray:\n'
    '    if column == "__german_personal_status_sex_one_hot__":\n'
    '        cols = [c for c in frame.columns if c.lower() in {"personal-status-sex_2", "personal-status-sex_5"}]\n'
    '        if not cols:\n'
    '            raise ValueError("German one-hot sex columns 2 and 5 were not found")\n'
    '        return frame[cols].astype(float).gt(0.5).any(axis=1).to_numpy()\n'
    '    return female_mask(frame[column], dataset, female_value)\n'
    '\ndef female_mask(values: pd.Series, dataset: str, female_value: str | None) -> np.ndarray:',
)
source = source.replace('female = female_mask(frame[column], dataset, val_arg)',
                        'female = get_female_mask(frame, column, dataset, val_arg)')
path.write_text(source, encoding="utf-8")
print(f"Patched {path.resolve()}")
