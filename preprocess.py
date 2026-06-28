from pathlib import Path

import pandas as pd


DATA_PATH = Path("Тестовое Анкеты.xlsx")

Q1 = "Почему именно вы должны стать студентом в Школе программирования? (Свободный ответ)"
Q2 = "Как вы будете применять полученные знания и навыки? (Свободный ответ)"
Q3 = (
    "Расскажите про ситуацию (рабочую), где вы справились/взялись за задачу "
    "сверх своих обязанностей. Почему? (Свободный ответ)"
)

TEXT_COLUMNS = [Q1, Q2, Q3]
SCORE_COLUMNS = ["баллы", "баллы.1", "баллы "]
TOTAL_SCORE_COLUMN = "итог "
ALL_SCORE_COLUMNS = SCORE_COLUMNS + [TOTAL_SCORE_COLUMN]


def load_data(path=DATA_PATH):
    # Читаем данные
    return pd.read_excel(path)


def split_train_test(data):
    # Делим данные на train и val по id
    train_mask = data["id"].astype(str).str.contains("train", na=False)
    train = data.loc[train_mask].copy()
    test = data.loc[~train_mask].copy()

    # В val изначально нет разметки
    test = test.drop(ALL_SCORE_COLUMNS, axis=1, errors="ignore")
    return train, test


def clean_train_data(train):
    # убирает строку с пропуском
    required_columns = ["id"] + TEXT_COLUMNS + ALL_SCORE_COLUMNS
    required_columns = [col for col in required_columns if col in train.columns]
    return train.dropna(subset=required_columns).copy()


def get_text_columns(train_clear):
    # Колонки с ответами
    return [col for col in TEXT_COLUMNS if col in train_clear.columns]


def get_score_columns(train_clear):
    # Колонки с оценками
    return [col for col in ALL_SCORE_COLUMNS if col in train_clear.columns]


def get_full_duplicates(train_clear, text_columns=None):
    # Полные дубликаты по трем ответам
    text_columns = text_columns or get_text_columns(train_clear)
    return train_clear.duplicated(subset=text_columns, keep=False)


def prepare_data(path=DATA_PATH):
    # полная подготовка данных
    data = load_data(path)
    train, test = split_train_test(data)
    train_clear = clean_train_data(train)
    text_columns = get_text_columns(train_clear)
    score_columns = get_score_columns(train_clear)

    return {
        "df": data,
        "df_train": train,
        "df_test": test,
        "df_train_clear": train_clear,
        "columns_to_check": text_columns,
        "columns_with_score": score_columns,
        "full_dups": get_full_duplicates(train_clear, text_columns),
    }


def plot_score_distributions(train_clear, score_columns=None):
    # График распределения оценок
    import matplotlib.pyplot as plt

    score_columns = score_columns or get_score_columns(train_clear)
    titles = ALL_SCORE_COLUMNS

    fig, axes = plt.subplots(1, len(score_columns), figsize=(18, 8))
    if len(score_columns) == 1:
        axes = [axes]

    for ax, col, title in zip(axes, score_columns, titles):
        train_clear[col].round(2).value_counts().sort_index().plot(
            kind="bar",
            ax=ax,
            color="steelblue",
        )
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Балл")
        ax.set_ylabel("Кол-во")

    plt.tight_layout()
    return fig, axes


def print_score_summary(train_clear, score_columns=None):
    # Статистика по оценкам
    score_columns = score_columns or get_score_columns(train_clear)

    for col in score_columns:
        print(f"\n{col[:50]}")
        print(train_clear[col].value_counts().sort_index())
        print(
            f"Среднее: {train_clear[col].mean():.2f}, "
            f"Медиана: {train_clear[col].median():.2f}"
        )


if __name__ == "__main__":
    data = prepare_data()
    print(data["df_train_clear"].shape)


