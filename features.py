import numpy as np
import pandas as pd
import pymorphy3
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, root_mean_squared_error

from preprocess import Q1, Q2, Q3, SCORE_COLUMNS

col_s1, col_s2, col_s3 = SCORE_COLUMNS


def lemmatize_sentence(sentence):
    morph = pymorphy3.MorphAnalyzer()
    words = sentence.split()

    lemmatized_words = []
    for word in words:
        clean_word = word.strip('.,!?;:()"\'')
        if clean_word:
            parsed = morph.parse(clean_word)[0]
            lemmatized_words.append(parsed.normal_form)
        else:
            lemmatized_words.append(word)

    return ' '.join(lemmatized_words)


def format_input(question:str, answer:str):
    answer = answer.strip() if answer.strip() else '-'
    question = question.strip()
    return f"[ВОПРОС] {question} [ОТВЕТ] {answer}"
 

def make_flat_df(df, use_lemmatize=True):
    rows = []
    for _, row in df.iterrows():
        texts = [
            (str(row[Q1]).strip(), row[col_s1]),
            (str(row[Q2]).strip(), row[col_s2]),
            (str(row[Q3]).strip(), row[col_s3]),
        ]
        questions = [Q1, Q2, Q3]
        for q, (t, score) in zip(questions, texts):
            t_processed = lemmatize_sentence(t) if use_lemmatize and t != '-' else t
            rows.append({
                'text': format_input(q, t_processed), #f"[ВОПРОС] {q} [ОТВЕТ] {t_processed}",
                'score': score,
            })
    return pd.DataFrame(rows).reset_index(drop=True)


def calc_qwk(y_true, y_pred, max_score=9):
    # QWK: шаг 0.5 балла → целые индексы для cohen_kappa
    y_true_r = np.round(np.array(y_true) * 2).astype(int)
    y_pred_r = np.round(np.clip(y_pred, 0, max_score) * 2).astype(int)
    return cohen_kappa_score(y_true_r, y_pred_r, weights='quadratic')


def evaluate(y_true, y_pred, y_true_single=None, y_pred_single=None, threshold=6.0, max_score=9):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics = {
        'mae_total': mean_absolute_error(y_true, y_pred),
        'rmse_total': root_mean_squared_error(y_true, y_pred),
        'acc': ((y_true >= threshold) == (y_pred >= threshold)).mean(),
        'qwk': calc_qwk(y_true, y_pred, max_score=max_score),
    }

    if y_true_single is not None and y_pred_single is not None:
        metrics['mae_single'] = mean_absolute_error(y_true_single, y_pred_single)

    return metrics


def print_metrics(metrics, title=None):
    if title:
        print(title)
    if 'mae_single' in metrics:
        print(f"MAE для каждого ответа: {metrics['mae_single']:.4f}")
    print(f"MAE итог: {metrics['mae_total']:.4f}")
    print(f"RMSE итог: {metrics['rmse_total']:.4f}")
    print(f"Точность отбора: {metrics['acc']:.1%}")
    print(f"QWK: {metrics['qwk']:.4f}")
